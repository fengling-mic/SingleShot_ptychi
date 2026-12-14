#%%
# Pty-Chi (LSQML) reconstruction of the 12-ID-C Siemens star scan.
#
# fracPy -> Pty-Chi parameter map:
#   exampleData.ptychogram         -> data_options.data                (n, N, N) intensities
#   exampleData.encoder / dxo      -> probe_position_{y,x}_px
#   exampleData.wavelength         -> data_options.wavelength_m
#   exampleData.dxo / dxp          -> object_options.pixel_size_m
#   propagatorType 'Fraunhofer'    -> free_space_propagation_distance_m = inf
#   reconstruction.npsm            -> probe axis 1 (incoherent modes)
#   params.orthogonalizationSwitch -> probe_options.orthogonalize_incoherent_modes
#   params.momentumAcceleration    -> reconstructor_options.momentum_acceleration_gain
#   params.positionCorrectionSwitch-> probe_position_options.optimizable

from utils import use_inline_backend
use_inline_backend()             # Plot Viewer-compatible backend, in its own cell


import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"  # This makes GPU N appear as GPU 0 to CuPy

import logging
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

from utils import (center_crop_or_pad, show_ptychogram, make_probe, hermite_secondary_modes,
                   fourier_resample, object_position_origin)

import ptychi.api as api
from ptychi.api.options.base import OptimizationPlan
from ptychi.api.task import PtychographyTask
from ptychi.utils import (
    add_additional_opr_probe_modes_to_probe,
    generate_initial_opr_mode_weights,
    get_default_complex_dtype,
    get_suggested_object_size,
    rescale_probe,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


#%% ---------------------------------------------------------------- paths

scan = "S4703"
scan_initialGuess = "S4703"  # scan used to generate the initial guess (positions + probe)
# On the beamline (Linux) the shares are /mnt/micdata2 and /mnt/micdata3;
# here on Windows the same shares are \\micdata\data2 and \\micdata\data3.
data_root = Path("/mnt/micdata2/12IDC/2026_Data/2026_3/04_ptycho")
# data_root = Path(r"\\micdata\data2\12IDC\2026_Data\2026_3\01_piezo_test")

dp_file = data_root / "preproc" / scan / "data_roi0_Ndp1024_dp.hdf5"
para_file = data_root / "preproc" / scan / "data_roi0_Ndp1024_para.hdf5"

# Previous Pty-Chi recon used as the source of positions and of the probe guess
# (same file the fracPy script read). Set to None to start from the para file
# positions and a synthesized probe instead.
# init_recon_file = (
#     data_root / "ptychi_recons" / scan_initialGuess
#     / "Ndp1024_LSQML_c20_m0.25_gaussian_p8_opr1_pc0" / "recon_Niter500.h5"
# )

init_recon_file = None

out_dir = Path("/mnt/micdata2/12IDC/2026_Data/2026_3/04_ptycho") / "ptychi_recons"
# out_dir = Path(r"\\micdata\data3\fengling\2026_03_results") / "ptychi_recons"
recon_dir_suffix = ""            # appended to the folder name, e.g. "_v2" or "_pos"

#%% ---------------------------------------------------------------- read the parameters from the file
with h5py.File(para_file, "r") as f:
    print(f"keys in {para_file.name}: {list(f.keys())}")
    ppx = np.asarray(f["ppX"][()], dtype=np.float64).squeeze()
    ppy = np.asarray(f["ppY"][()], dtype=np.float64).squeeze()
    energy_kev = np.asarray(f["energy"][()], dtype=np.float32).squeeze()
    detector_distance_m = np.asarray(f["detector_distance"][()], dtype=np.float32).squeeze()
    exposure_time_ms = np.asarray(f["exposure_time_s"][()], dtype=np.float32).squeeze()


#%% ---------------------------------------------------------------- geometry & knobs

n_dp = 512                          # detector crop
energy_kev = 13.5
wavelength_m = 1.24e-9 / energy_kev # trasfer from keV to meters         
det_pixel_m = 172e-6                # fracPy exampleData.dxd
det_dist_m = detector_distance_m    # fracPy exampleData.zo
far_field = True                    # fracPy propagatorType 'Fraunhofer'

# fracPy fixed dxo = dxp = 1.76e-8; that is exactly the far-field sampling below.
pixel_size_m = wavelength_m * det_dist_m / (n_dp * det_pixel_m)

n_probe_modes = 8                # fracPy reconstruction.npsm, mix-state modes
n_opr_modes = 1                  # variable probe (OPR); 1 disables it. 4 = the init_recon_file's
                                 # (main + 3 eigenmodes, a median 57% of its per-position power)
probe_diameter_m = 3.95e-6       # only used when no probe comes from init_recon_file, works as entrance pupil
probe_init_type = "disk"         # "disk" or "gaussian" (only used when no probe comes from init_recon_file)

# Speckle in the synthesized initial probe, set to resemble the probe in the
# init_recon_file recon above. Measured from probe[0, 0] of that file (OPR mode
# 0 is the real one -- modes 1-3 have ~1e-4 weight against 0.995 for mode 0):
#
#   intensity contrast 0.990   fully developed speckle
#   amplitude spread   0.520   Rayleigh, so the amplitude is speckled too,
#                              not just the phase
#   wrapped phase rms  1.81    = pi/sqrt(3), i.e. uniform
#   field grain        82.5 nm autocorrelation FWHM
#   beam size          3.95 um fitted soft disk
#
# probe_speckle_grain_m is the grain you actually see: the FWHM of the field
# autocorrelation. Here the diffuser modulates amplitude and does not wrap, so
# that is just the smoothing kernel's own correlation length -- unlike the
# phase-only case, where 2*pi wrapping makes the wavefront far finer than the
# screen behind it. make_probe solves for the kernel and prints both.
probe_speckle = 1.0               # fully developed: Rayleigh amplitude, uniform phase
probe_speckle_grain_m = 82.5e-9   # delivered grain (autocorrelation FWHM)
probe_speckle_phase_only = False  # the reference speckles amplitude, not just phase
probe_speckle_seed = 0            # change for a different realization

# Rotation of the incoherent-mode basis. The reference's modes 1 and 2 are
# two-lobe modes split along the diagonals (dipole axes -55.7 and +38.1 deg) and
# mode 3 is four-part on the axes (quadrupole at -1.2 deg); 0.0 would put the
# dipoles on the axes and the quadrupole on the diagonals instead.
#
# Those are SVD eigenmodes of the converged beam, not Hermite functions, so no
# single angle fits all three. Sweeping against the reference, the mean axis
# error is 4.3 deg at 36, 3.7 at 38, 4.0 at 40, 6.7 at 45 -- 38 is the best
# compromise, trading ~5 deg on the quadrupole for ~7 on the dipoles.
probe_mode_rotation_deg = 0

object_padding_px = 100          # extra object buffer around the scan bounding box

num_epochs = 5000
save_freq_iterations = 1000       # write a recon_Niter*.h5 snapshot every N epochs
batch_size = 20                 # the number of scan positions
batching_mode = api.BatchingModes.COMPACT
noise_model = api.NoiseModels.GAUSSIAN  # fracPy params.noiseModel
momentum_gain = 0.25              # fracPy params.momentumAcceleration

object_start = 0                 # epoch at which the object starts updating
probe_start = 100                  # epoch at which the probe starts updating
opr_start = 4000                   # None disables OPR weight optimization
position_start = None              # None disables position correction (fracPy pcPIE)
orthogonalization_stride = 5     # fracPy params.orthogonalizationFrequency
position_update_limit_px = 20.0
optimize_intensity_variation = False   # per-position beam intensity ("ic")

# fracPy flip switches
flip_dp_x = False
flip_dp_y = False
flip_positions_x = False
flip_positions_y = False
swap_position_axes = False       # True if stored positions are (x, y) not (y, x)

device = api.Devices.GPU if torch.cuda.is_available() else api.Devices.CPU
dtype = api.Dtypes.FLOAT32
random_seed = 123

print(f"pixel size = {pixel_size_m * 1e9:.3f} nm, FOV = {n_dp * pixel_size_m * 1e6:.2f} um")


#%% ---------------------------------------------------------------- load diffraction patterns

with h5py.File(dp_file, "r") as f:
    print(f"keys in {dp_file.name}: {list(f.keys())}")
    patterns = f["dp"][()]
print(f"raw ptychogram: {patterns.shape}")

patterns = center_crop_or_pad(patterns, n_dp)
if flip_dp_x:
    patterns = patterns[..., :, ::-1]
if flip_dp_y:
    patterns = patterns[..., ::-1, :]
patterns = np.ascontiguousarray(patterns, dtype=np.float32)
np.clip(patterns, 0, None, out=patterns)

print(f"ptychogram: {patterns.shape}, total counts {patterns.sum():.3e}")

# Detector mask. Two classes of pixel carry no measurement and must be kept out of
# the likelihood instead of being fit as data:
#
#   dead  -- the Pilatus module gaps, a hard zero in every frame (21% of the array,
#            including ~4300 px inside r=128 where 98% of the counts land). Left
#            unmasked these assert "no scattered intensity here", which is false.
#   stuck -- pixels reporting the identical count in all frames, so no Poisson
#            variation: a detector defect, not photons. In S0019 this is
#            (921, 532) and (921, 533) at 5021 counts/frame each -- 4.5x the
#            brightest genuine pixel in a frame, sitting at r=409 where the beam
#            has no real signal. The probe grows a spurious high-angle lobe
#            trying to explain them.
frame_sum = patterns.sum(axis=0)
dead_pixels = frame_sum == 0
stuck_pixels = (patterns.std(axis=0) == 0) & (frame_sum > 0)
valid_pixel_mask = ~(dead_pixels | stuck_pixels)
print(
    f"detector mask: {dead_pixels.sum()} dead + {stuck_pixels.sum()} stuck "
    f"-> {100 * valid_pixel_mask.mean():.2f}% valid, "
    f"{100 * frame_sum[valid_pixel_mask].sum() / frame_sum.sum():.3f}% of counts kept"
)

# show_ptychogram(patterns, interactive=True)

#%% ---------------------------------------------------------------- positions + prior probe/object

prior = {}
if init_recon_file is not None:
    with h5py.File(init_recon_file, "r") as f:
        print(f"keys in {init_recon_file.name}: {list(f.keys())}")
        prior["object"] = np.asarray(f["object"][()]).view(np.complex64)
        prior["probe"] = np.asarray(f["probe"][()]).view(np.complex64)
        # prior["positions_px"] = np.asarray(f["positions_px"][()], dtype=np.float64)
        prior["opr_weights"] = np.asarray(f["opr_mode_weights"][()], dtype=np.float32)
        prior["pixel_size_m"] = float(f["obj_pixel_size_m"][()])

    # The prior lives on its own grid: same FOV (lambda z / dx_det), but n_prior pixels across,
    # so its pixels are prior_scale times ours (an Ndp512 recon on this Ndp1024 grid: 2x).
    # Positions, probe and object are all in those pixels and all get rescaled below.
    n_prior = prior["probe"].shape[-1]
    prior_scale = prior["pixel_size_m"] / pixel_size_m
    assert np.isclose(prior_scale, n_dp / n_prior, rtol=1e-3), (
        f"prior pixel {prior['pixel_size_m'] * 1e9:.3f} nm at Ndp{n_prior} does not cover the same "
        f"FOV as {pixel_size_m * 1e9:.3f} nm at Ndp{n_dp}"
    )
    print(f"prior grid Ndp{n_prior}, {prior['pixel_size_m'] * 1e9:.3f} nm -> "
          f"Ndp{n_dp}, {pixel_size_m * 1e9:.3f} nm (x{prior_scale:.4f})")

if "positions_px" in prior:
    # The prior's positions are already in Pty-Chi's frame (origin = object buffer centre)
    # and registered to the prior object: rescale them, but never re-centre or flip them, or
    # they slide off that object. The (s - 1) / 2 term: fourier_resample below keeps sample 0
    # fixed, so new probe pixel s*i holds old pixel i, while Pty-Chi puts the probe centre at
    # (N - 1) / 2 on either grid.
    s = prior_scale
    positions_px = prior["positions_px"] * s + (s - 1) / 2
else:
    with h5py.File(para_file, "r") as f:
        print(f"keys in {para_file.name}: {list(f.keys())}")
        ppx = np.asarray(f["ppX"][()], dtype=np.float64).squeeze()
        ppy = np.asarray(f["ppY"][()], dtype=np.float64).squeeze()
    positions_px = np.stack((ppy, ppx), axis=-1) / pixel_size_m

    if swap_position_axes:
        positions_px = positions_px[:, ::-1].copy()
    if flip_positions_y:
        positions_px[:, 0] = -positions_px[:, 0]
    if flip_positions_x:
        positions_px[:, 1] = -positions_px[:, 1]

    # Pty-Chi maps position (0, 0) to the center of the object buffer
    # (object_options.determine_position_origin_coords_by), so keep the scan centered.
    positions_px = positions_px - positions_px.mean(axis=0, keepdims=True)

assert len(positions_px) == len(patterns), (
    f"{len(patterns)} patterns vs {len(positions_px)} positions"
)
_span_um = np.ptp(positions_px, axis=0) * pixel_size_m * 1e6
print(
    f"{len(positions_px)} positions: "
    f"y [{positions_px[:, 0].min():.1f}, {positions_px[:, 0].max():.1f}] px, "
    f"x [{positions_px[:, 1].min():.1f}, {positions_px[:, 1].max():.1f}] px, "
    f"scan {_span_um[0]:.2f} x {_span_um[1]:.2f} um"
)

plt.figure(figsize=(2, 2))
plt.plot(positions_px[:, 1], positions_px[:, 0], ".-", lw=0.3, ms=2)
plt.gca().set_aspect("equal")
plt.title("scan positions [px]")
plt.show()


#%% ---------------------------------------------------------------- initial probe

if "probe" in prior:
    # Same FOV on a different grid: resample the probe's spectrum, don't crop/pad the probe.
    # center_crop_or_pad would put the Ndp512 pixel values on the 1024 grid, i.e. a beam half
    # its real size. All incoherent and OPR modes are kept.
    probe = fourier_resample(prior["probe"], n_dp)
    # Pty-Chi wants exactly (n_opr, n_modes, h, w); fold any extra leading axes
    # (e.g. a wavelength axis) into the OPR axis.
    probe = probe.reshape((-1,) + probe.shape[-3:])
    # fourier_resample keeps pointwise values, and Pty-Chi's FourierPropagator is unnormalized,
    # so the probe needs (n_prior / n_dp)^2 for an identical far field at every detector pixel
    # both grids share. Only on the main OPR mode, though: Pty-Chi keeps the eigenmodes at unit
    # RMS per pixel (normalize_eigenmodes, at every task.run, without touching the weights),
    # so their share goes into the eigenmode weights below.
    prior_probe_scale = (n_prior / n_dp) ** 2
    probe[:1] *= prior_probe_scale
    probe = torch.as_tensor(np.ascontiguousarray(probe), dtype=get_default_complex_dtype())
    print(f"probe from {init_recon_file.name}: {tuple(probe.shape)}")
else:
    probe_init = make_probe(
        n_dp, probe_init_type, diameter=probe_diameter_m, pixel_size_m=pixel_size_m,
        speckle=probe_speckle, speckle_grain_m=probe_speckle_grain_m,
        speckle_phase_only=probe_speckle_phase_only, seed=probe_speckle_seed,
        verbose=True,
    )

    # make_probe builds a filled disc, so its far field is a filled blob peaking at
    # r=12 with 10.3% of the power inside r<20. The real beam is a zone-plate annulus
    # peaking at r=36 with 0.24% in the central stop's shadow -- 43x less. Left alone
    # the reconstruction has to dig all that out of the stop region first.
    #
    # Fix it with Gerchberg-Saxton against the measured illumination: a low percentile
    # across positions keeps what every frame has in common (the beam) and suppresses
    # the position-dependent object scatter. Alternate imposing that amplitude in the
    # far field with make_probe's own real-space envelope, so the probe stays the one
    # you built -- only its far-field amplitude is corrected, from your own data.
    # Measured result: peak radius 12 -> 36 and 0.1028 -> 0.0024 inside r<20, both
    # matching the data exactly. Scale is irrelevant here, rescale_probe follows.
    #
    # Note this fixes the far-field AMPLITUDE only. The far-field PHASE stays
    # arbitrary -- GS converges to some field consistent with both amplitudes, not to
    # your beam's actual speckle phase, which only a reconstruction recovers.
    gs_iterations = 200
    _ff_amp = np.sqrt(np.fft.ifftshift(np.percentile(patterns, 10, axis=0)))
    _measured = np.fft.ifftshift(valid_pixel_mask)   # no measurement at dead pixels
    _p = np.asarray(probe_init, dtype=np.complex64)
    _flat = _p.reshape(-1, n_dp, n_dp)
    for _i in range(_flat.shape[0]):
        _mode = _flat[_i]
        _envelope = np.abs(_mode) > 0.01 * np.abs(_mode).max()
        for _ in range(gs_iterations):
            _far = np.fft.fft2(_mode)
            _far = np.where(_measured, _ff_amp * np.exp(1j * np.angle(_far)), _far)
            _mode = np.fft.ifft2(_far) * _envelope
        _flat[_i] = _mode
    probe_init = _flat.reshape(_p.shape)

    probe = torch.as_tensor(probe_init,dtype=get_default_complex_dtype(),)
    print(f"synthesized {probe_init_type} probe, diameter {probe_diameter_m * 1e6:.2f} um, "
          f"far field matched to the data in {gs_iterations} GS iterations")

# Incoherent modes: keep what we have, fill the rest with Hermite modes.
if probe.shape[1] > n_probe_modes:
    probe = probe[:, :n_probe_modes]
elif probe.shape[1] < n_probe_modes:
    padded = torch.zeros(
        (probe.shape[0], n_probe_modes, *probe.shape[-2:]), dtype=get_default_complex_dtype()
    )
    padded[:, : probe.shape[1]] = probe
    # secondary_mode_energy is the energy of EACH secondary mode, not the total:
    # mode 0 gets 1 - (n_probe_modes - 1) * s. At 5 modes, 0.0575 puts 77% in
    # mode 0 and 5.75% in each of the other four, matching the reference recon's
    # 77.6% mode-0 share. hermite_secondary_modes is Pty-Chi's
    # orthogonalize_initial_probe with the modes walked in square order, so the
    # ladder is dipole, dipole, quadrupole like the reference, and with the
    # basis rotated onto the diagonals.
    probe = hermite_secondary_modes(
        padded, secondary_mode_energy=0.05, rotation_deg=probe_mode_rotation_deg
    )

# OPR modes.
if probe.shape[0] > n_opr_modes:
    probe = probe[:n_opr_modes]
elif probe.shape[0] < n_opr_modes:
    probe = add_additional_opr_probe_modes_to_probe(probe, n_opr_modes - probe.shape[0])


fig, axes = plt.subplots(1, probe.shape[1], figsize=(3 * probe.shape[1], 3))
for i, ax in enumerate(np.atleast_1d(axes)):
    ax.imshow(np.abs(probe[0, i].numpy()), cmap="inferno")
    ax.set_title(f"mode {i}")
    ax.set_xticks([]), ax.set_yticks([])
plt.show()

# A prior probe is already at the right scale (see above; checked against the data on valid
# pixels to ~1%). rescale_probe would redo it from OPR mode 0 alone, ignoring the eigenmodes.
if "probe" not in prior:
    probe = torch.as_tensor(rescale_probe(probe, patterns), dtype=get_default_complex_dtype())
opr_weights = generate_initial_opr_mode_weights(len(positions_px), probe.shape[0], probe=probe)
if "opr_weights" in prior:
    # The prior's per-position weights go with its OPR modes: column 0 is its intensity
    # correction, 1.. the eigenmode weights, which carry the grid change's probe scale.
    # OPR modes beyond the prior's keep the fresh init.
    n_keep = min(probe.shape[0], prior["opr_weights"].shape[1])
    opr_weights[:, :n_keep] = torch.as_tensor(prior["opr_weights"][:, :n_keep])
    opr_weights[:, 1:n_keep] *= prior_probe_scale
print(f"probe: {tuple(probe.shape)} (n_opr, n_modes, h, w)")

#%% ---------------------------------------------------------------- initial object

# PRL-style per-position ESW estimate: Williams et al., "Fresnel Coherent Diffractive
# Imaging," Phys. Rev. Lett. 97, 025506 (2006), Eq. (3). At each position, iterate
#
#     rho_{k+1} = F^-1[ M( F[rho_k] + Psi_inc ) - Psi_inc ]
#
# where rho = T.psi_inc is the object-induced perturbation of the exit wave (rho_0 = 0,
# i.e. "no object yet"), Psi_inc = F[psi_inc] is the known illumination's own far field
# (precomputed once), and M enforces the measured modulus at valid detector pixels,
# leaving the current estimate alone at dead/stuck pixels (same `valid_pixel_mask`
# convention used for the probe's own GS fit above). Unlike a single Wiener division,
# this iterates the actual modulus constraint against the measured data at every
# position, so it isn't limited to a weak-object approximation.
#
# CAVEAT: this omits the paper's real-space support constraint (pi_s in their Eq. 1/3).
# Their support -- the isolated gold sample surrounded by vacuum -- is what gave plain ER
# its resistance to the twin image and its clean, ~30-iteration convergence. The Siemens
# star fills the field of view with no equivalent vacuum region, so there's nothing
# physically correct to threshold to zero, and this was deliberately run without one on
# request. What's left is the known-illumination modulus trick alone -- still legitimate,
# since the paper credits the curved/structured illumination itself (not the support)
# with making the solution unique -- but expect noisier, slower, less certain convergence
# per position than the paper reports, and no protection against stagnation or the twin
# image.
#
# Positions are processed independently (no overlap redundancy shared during the ER
# iterations themselves), then combined afterward with the same |P|^2-weighted stitch
# `seed_object` used in the non-ESW script. Runs batched in Torch on GPU since
# n_iterations x n_positions x 2 FFTs of size n_dp^2 is too slow as a per-position NumPy
# loop.
def esw_object_prl(
    patterns, probe_2d, positions_px, object_shape, valid_pixel_mask,
    n_iterations=500, batch_size=32, verbose=True,
):
    """Per-position ESW estimate via known-illumination ER (no support constraint)."""
    torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.as_tensor(np.asarray(probe_2d, dtype=np.complex64), device=torch_device)
    n = P.shape[-1]
    Psi_inc = torch.fft.fft2(P)  # illumination's own far field, precomputed once
    keep = torch.as_tensor(np.fft.ifftshift(valid_pixel_mask), device=torch_device)

    p_conj = torch.conj(P)
    p_sq = P.abs() ** 2
    eps = 1e-3 * p_sq.max()
    cy, cx = object_shape[0] // 2, object_shape[1] // 2

    num = torch.zeros(object_shape, dtype=torch.complex64, device=torch_device)
    den = torch.zeros(object_shape, dtype=torch.float32, device=torch_device)

    n_pos = len(positions_px)
    err_num, err_den = 0.0, 0.0
    for start in range(0, n_pos, batch_size):
        sl = slice(start, start + batch_size)
        batch_patterns = np.fft.ifftshift(patterns[sl], axes=(-2, -1)).astype(np.float32)
        target_amp = torch.sqrt(
            torch.clamp(torch.as_tensor(batch_patterns, device=torch_device), min=0)
        )
        b = target_amp.shape[0]
        rho = torch.zeros((b, n, n), dtype=torch.complex64, device=torch_device)

        for _ in range(n_iterations):
            far = torch.fft.fft2(rho) + Psi_inc  # (i) propagate, (ii) add illumination
            amp = far.abs()
            corrected = torch.where(
                amp > 1e-12, target_amp * far / amp, target_amp.to(far.dtype)
            )
            far = torch.where(keep, corrected, far)  # (iii) modulus at valid pixels only
            rho = torch.fft.ifft2(far - Psi_inc)      # (iv) subtract illum., (v) backpropagate

        # Track a chi^2-like relative modulus error (paper's Eq. 2) for convergence sanity.
        far_final = (torch.fft.fft2(rho) + Psi_inc).abs()
        err_num += (((far_final - target_amp) ** 2) * keep).sum().item()
        err_den += ((target_amp ** 2) * keep).sum().item()

        pos_batch = positions_px[sl]
        for i in range(b):
            pos_y, pos_x = pos_batch[i]
            r0 = int(round(cy + pos_y - n / 2))
            c0 = int(round(cx + pos_x - n / 2))
            num[r0 : r0 + n, c0 : c0 + n] += rho[i] * p_conj
            den[r0 : r0 + n, c0 : c0 + n] += p_sq

    if verbose:
        print(f"ESW/PRL seed: relative modulus chi^2 after {n_iterations} iters "
              f"= {err_num / err_den:.4e}")

    est = num / (den + eps)
    lit = den > 0.01 * den.max()
    est = est / torch.median(est[lit].abs())
    est = torch.where(lit, est, torch.ones_like(est))
    return est.cpu().numpy().astype(np.complex64)


object_shape = get_suggested_object_size(positions_px, probe.shape[-2:], extra=object_padding_px)
# obj = torch.ones((1, *object_shape), dtype=get_default_complex_dtype())  # (n_slices, h, w)
# obj = torch.full((1, *object_shape), 1j, dtype=get_default_complex_dtype())

if "object" in prior:
    # Pty-Chi puts position (0, 0) at round(N/2) - 0.5 of each buffer axis
    # (determine_position_origin_coords_by = SUPPORT, utils.object_position_origin). Resample
    # the prior onto this grid about those origins -- new pixel j sits at
    # i = o_old + (j - o_new) / s in the prior -- so it stays registered to the rescaled
    # positions. Never crop the prior; grow the buffer if this scan needs more room, with unit
    # transmission outside it. At s = 1 this is the plain centred pad (odd sizes included).
    s = prior_scale
    prior_obj = prior["object"].reshape((-1,) + prior["object"].shape[-2:])[0]
    object_shape = tuple(
        max(m, int(np.ceil(n * s))) for m, n in zip(object_shape, prior_obj.shape)
    )
    o_old = object_position_origin(prior_obj.shape)
    o_new = object_position_origin(object_shape)
    coords = np.stack(np.meshgrid(
        o_old[0] + (np.arange(object_shape[0]) - o_new[0]) / s,
        o_old[1] + (np.arange(object_shape[1]) - o_new[1]) / s,
        indexing="ij",
    ))
    prior_obj = (map_coordinates(prior_obj.real, coords, order=3, cval=1.0)
                 + 1j * map_coordinates(prior_obj.imag, coords, order=3, cval=0.0))
    obj = torch.as_tensor(prior_obj[None], dtype=get_default_complex_dtype())  # (n_slices, h, w)
    print(f"object from {init_recon_file.name}: {tuple(obj.shape)}")
else:
    obj = torch.as_tensor(
        esw_object_prl(patterns, probe[0, 0].numpy(), positions_px, object_shape,
                       valid_pixel_mask)[None],
        dtype=get_default_complex_dtype(),
    )  # (n_slices, h, w)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(np.abs(obj[0].numpy()), cmap="gray")
axes[0].set_title("initial object magnitude")
axes[1].imshow(np.angle(obj[0].numpy()), cmap="gray")
axes[1].set_title("initial object phase")
_origin = object_position_origin(obj.shape)
for ax in axes:
    ax.plot(positions_px[:, 1] + _origin[1], positions_px[:, 0] + _origin[0], "r.", ms=1)
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()

#%% ---------------------------------------------------------------- options

options = api.LSQMLOptions()

# --- data / geometry ---
options.data_options.wavelength_m = wavelength_m
options.data_options.free_space_propagation_distance_m = np.inf if far_field else det_dist_m
# Measured patterns have DC at the center; the far-field forward model does not
# shift after the FFT, so the data must be pre-shifted. Near-field involves no
# Fraunhofer FFT, so it must not be shifted.
options.data_options.fft_shift = far_field
# Same detector layout as `patterns`; Pty-Chi fft-shifts the mask alongside the
# data under the same fft_shift flag (io_handles.PtychographyDataset).
options.data_options.valid_pixel_mask = valid_pixel_mask
options.data_options.save_data_on_device = False   # True is faster if it fits in VRAM

# --- reconstructor ---
options.reconstructor_options.num_epochs = num_epochs
options.reconstructor_options.batch_size = batch_size
options.reconstructor_options.batching_mode = batching_mode
options.reconstructor_options.noise_model = noise_model
options.reconstructor_options.momentum_acceleration_gain = momentum_gain
options.reconstructor_options.default_device = device
options.reconstructor_options.default_dtype = dtype
options.reconstructor_options.random_seed = random_seed
# Epoch 0 rescales the probe to the data's total counts, but sums over ALL pixels, ignoring
# valid_pixel_mask: the module gaps (and, at Ndp1024, the 63% of the array past the detector
# edge) read 0 while the model doesn't, so it scales the probe down (x0.81 on the Ndp512
# prior, which is already right to ~1%). Skip it for a prior probe.
options.reconstructor_options.rescale_probe_intensity_in_first_epoch = "probe" not in prior

# --- object ---
options.object_options.optimizable = True
options.object_options.optimizer = api.Optimizers.SGD
options.object_options.step_size = 1.0
options.object_options.optimization_plan = OptimizationPlan(start=object_start)
options.object_options.pixel_size_m = pixel_size_m
options.object_options.build_preconditioner_with_all_modes = True
options.object_options.determine_position_origin_coords_by = (
    api.ObjectPosOriginCoordsMethods.SUPPORT
)

# object constrain in the Fourier space
options.object_options.fourier_support_constraint.enabled = False
options.object_options.fourier_support_constraint.optimization_plan = (
    OptimizationPlan(start=200, stride=1)
)
# Absolute cutoff in FFT bins of the object buffer. Takes priority over the ratio
# below; set it to None to fall back to the ratio. Note the object buffer is sized
# per scan, so a fixed bin radius drifts in physical frequency between scans.
options.object_options.fourier_support_constraint.radius_px = 50
# Used only when radius_px is None: ko / kp in cycles/m against the probe cutoff.
options.object_options.fourier_support_constraint.radius_ratio_to_probe = 0.5

# --- probe ---
options.probe_options.optimizable = True
options.probe_options.optimizer = api.Optimizers.SGD
options.probe_options.step_size = 0.5
options.probe_options.optimization_plan = OptimizationPlan(start=probe_start)
options.probe_options.orthogonalize_incoherent_modes.enabled = n_probe_modes > 1
options.probe_options.orthogonalize_incoherent_modes.optimization_plan = OptimizationPlan(
    stride=orthogonalization_stride
)
options.probe_options.orthogonalize_incoherent_modes.method = api.OrthogonalizationMethods.SVD
options.probe_options.orthogonalize_opr_modes.enabled = n_opr_modes > 1
options.probe_options.power_constraint.enabled = True      # fracPy probePowerCorrectionSwitch
options.probe_options.center_constraint.enabled = True     # fracPy comStabilizationSwitch

# probe constrain in the real space
options.probe_options.support_constraint.enabled = False
options.probe_options.support_constraint.fixed_probe_support = (api.ProbeSupportMethods.ELLIPSE)
options.probe_options.support_constraint.threshold = 1e-3
options.probe_options.support_constraint.fixed_probe_support_params = [
    n_dp / 2, n_dp / 2,       # center row, center column
    probe_diameter_m / pixel_size_m / 2,
    probe_diameter_m / pixel_size_m / 2,  # radius in pixels
]

# probe constrain in the Fourier space
options.probe_options.fourier_support_constraint.enabled = True
options.probe_options.fourier_support_constraint.optimization_plan = (
    OptimizationPlan(start=probe_start, stride=1)
)
options.probe_options.fourier_support_constraint.radius_px = 200

# --- probe positions (fracPy pcPIE) ---
if position_start is None:
    options.probe_position_options.optimizable = False
else:
    options.probe_position_options.optimizable = True
    options.probe_position_options.optimizer = api.Optimizers.SGD
    options.probe_position_options.step_size = 0.3
    options.probe_position_options.optimization_plan = OptimizationPlan(start=position_start)
    options.probe_position_options.constrain_position_mean = True
    options.probe_position_options.correction_options.correction_type = (
        api.PositionCorrectionTypes.GRADIENT
    )
    options.probe_position_options.correction_options.differentiation_method = (
        api.ImageGradientMethods.FOURIER_DIFFERENTIATION
    )
    options.probe_position_options.correction_options.update_magnitude_limit = (
        position_update_limit_px
    )
    options.probe_position_options.correction_options.clip_update_magnitude_by_mad = True
    options.probe_position_options.momentum_acceleration_gain = 0.5

# --- OPR mode weights (variable probe) ---
if n_opr_modes > 1 and opr_start is not None:
    options.opr_mode_weight_options.optimizable = True
    options.opr_mode_weight_options.optimize_eigenmode_weights = True
    options.opr_mode_weight_options.optimize_intensity_variation = optimize_intensity_variation
    options.opr_mode_weight_options.optimization_plan = OptimizationPlan(start=opr_start)
    options.opr_mode_weight_options.update_relaxation = 0.1
else:
    options.opr_mode_weight_options.optimizable = False

print(
    f"schedule: object {object_start}-, probe {probe_start}-, OPR {opr_start}-, positions {position_start}-, "
    f"{num_epochs} epochs on {device}"
)


#%% ---------------------------------------------------------------- build task

task = PtychographyTask(
    options,
    diffraction_data=patterns,
    object_data=obj,
    probe_data=probe,
    probe_position_y_px=positions_px[:, 0],
    probe_position_x_px=positions_px[:, 1],
    opr_mode_weights_data=opr_weights,
)


#%% ---------------------------------------------------------------- run & save output in the PEAR/beamline layout
from utils import make_recon_dir_name, save_initial_conditions, save_reconstruction

# Re-derived here because use_simulated_data rewrites n_dp and batch_size after the
# cell that first set it; for a real scan this is the same path.
recon_dir = out_dir / scan / make_recon_dir_name(recon_dir_suffix)
save_initial_conditions(recon_dir)

# Like the beamline batch script, run in chunks of save_freq_iterations and drop a
# recon_Niter*.h5 snapshot after each one. State persists between task.run() calls,
# so this is identical to one long run — and the intermediate files let you pick up
# a reconstruction that was stopped early.
epochs_done = 0
while epochs_done < num_epochs:
    chunk = min(save_freq_iterations, num_epochs - epochs_done)
    task.run(chunk)
    epochs_done += chunk
    save_reconstruction(task, recon_dir, epochs_done)


#%% ---------------------------------------------------------------- inspect

recon_obj = task.get_data_to_cpu("object", as_numpy=True)[0]
recon_probe = task.get_data_to_cpu("probe", as_numpy=True)[0]
recon_pos = task.get_data_to_cpu("probe_positions", as_numpy=True)
loss_table = task.reconstructor.loss_tracker.table

fig, axes = plt.subplots(1, 3, figsize=(15, 7))
# axes[0].imshow(np.angle(recon_obj[380:480, 480:580]), cmap="gray")
axes[0].imshow(np.angle(recon_obj), cmap="gray")
axes[0].set_title("object phase")
axes[1].imshow(np.abs(recon_obj), cmap="gray")
axes[1].set_title("object magnitude")
axes[2].imshow(np.abs(recon_probe[0]), cmap="inferno")
axes[2].set_title("probe mode 0")
for ax in axes:
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.show()

plt.figure(figsize=(5, 3))
plt.semilogy(loss_table["epoch"], loss_table["loss"])
plt.xlabel("epoch"), plt.ylabel("loss")
plt.tight_layout()
plt.show()

if position_start is not None:
    plt.figure(figsize=(4, 4))
    plt.plot(positions_px[:, 1], positions_px[:, 0], ".", ms=3, label="initial")
    plt.plot(recon_pos[:, 1], recon_pos[:, 0], ".", ms=3, label="corrected")
    plt.gca().set_aspect("equal")
    plt.legend()
    plt.title("position correction")
    plt.show()

# probe_init_det = np.fft.fftshift(np.fft.fft2(probe_init[0,0,:,:]))
# plt.imshow(np.abs(probe_init_det))
# recon_probe_det = np.fft.fftshift(np.fft.fft2(recon_probe[0,:,:]))
# plt.imshow(np.abs(recon_probe_det))

# init_recon_file = (
#     data_root / "ptychi_recons" / scan_initialGuess
#     / "Ndp1024_LSQML_c20_m0.5_gaussian_p10_cp_mm_opr3_ic_pc1_f_ul2" / "recon_Niter400.h5"
# )
# with h5py.File(init_recon_file, "r") as f:
#     prior["probe"] = np.asarray(f["probe"][()]).view(np.complex64)
# probe = center_crop_or_pad(prior["probe"], n_dp)
# probe_det = np.fft.fftshift(np.fft.fft2(probe[0,0,:,:]))
# plt.imshow(np.abs(probe_det))


#%% ---------------------------------------------------------------- save

# The run loop above already wrote recon_Niter{save_freq_iterations}.h5 ...
# recon_Niter{num_epochs}.h5. This cell stands on its own: run it any time -- after a
# hand-issued task.run(n), or after interrupting the loop -- and it snapshots the
# current state under the number of epochs actually completed.
save_reconstruction(task, recon_dir)

# Extra, not part of the beamline layout: the full loss table including reg_loss.
task.reconstructor.loss_tracker.table.to_csv(recon_dir / "loss.csv", index=False)
print(f"results in {recon_dir}")

# %%
