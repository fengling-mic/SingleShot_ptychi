#%%
#%%
# RPI (Randomized Probe Imaging) single-shot reconstruction of EVERY exposure of a 12-ID-C
# timeseries -- the same sample position exposed over and over (S0025: 150 x 2 ms on the
# Siemens star, cRZP_50nm) -- followed by registration and averaging of the reconstructed
# objects (modulus and phase). Each frame is reconstructed on its own, exactly as the
# single-frame script RPI_SS_recon_50nmZP_blrelax.py does it. The frames then differ only by
# shot noise, by ~1 px of sample jitter between exposures (interferometer: ~10 nm rms), and
# by the gauge freedoms of a single-shot solution (a global phase, plus a small phase ramp
# once the probe is released or the beam pointing jitters); the align + average cells remove
# those before averaging. The raw data are preprocessed here with a single-scan port of the
# beamline's 2A_12ide_preprocess.py when preproc/<scan>/ does not exist yet.
#
# The reconstruction follows Levitan et al., "Single-frame far-field diffractive imaging
# with randomized illumination," Opt. Express 28, 37103 (2020).
#
# Forward model (their Eq. 1):  E~ = F{ P . F^-1{ pad(F{O'}) } }
# The object O' lives on a grid COARSER than the probe/detector (band-limited), and is
# upsampled to full resolution by zero-padding its own Fourier transform. It is optimized
# directly with PyTorch autodiff + Adam against the single measured pattern; there is no
# Pty-Chi Task/task.run() here because Pty-Chi's forward model always keeps object and
# probe on the same pixel grid and cannot express the band limit. The probe comes from a
# prior multi-position Pty-Chi reconstruction (init_recon_file) and is held fixed, as in
# the paper -- see rpi_probe_start to release it.
#
# The size of the low-res object is set by the PROBE's numerical aperture, not by the
# detector: the paper's resolution ratio is R = ko/kp where kp is the probe's maximum
# spatial frequency (utils.probe_fourier_radius). Sizing it against the detector's
# Nyquist frequency instead silently runs at R ~ 1.5 here, far past the paper's
# reliability limit of ~0.6, and the reconstruction then just fits shot noise.
#
# This _blrelax variant does not hold the band limit fixed: outside the window
# [rpi_relax_start, rpi_relax_end) the object is fully unconstrained (n_obj_lowres =
# n_dp, no cropping in Fourier space at all); at rpi_relax_start the tight band limit
# is suddenly applied, and every rpi_relaxation_freq epochs thereafter the object's own
# grid is grown back out (by re-embedding its current spectrum into a larger
# zero-padded grid -- lossless at the instant of the grow, it just unlocks a wider
# annulus of spatial frequencies for the optimizer to fill in next) up to
# rpi_relax_max_ratio (RPI's ~0.94 theoretical limit -- see module docstring above --
# reached exactly at rpi_relax_end), at which point it jumps back to fully
# unconstrained again. The defaults (rpi_relax_start=0, rpi_relax_end=num_epochs) give
# a tight-from-the-start schedule that never re-enters the unconstrained phase, trading
# the fast early convergence of a tight band limit for eventual near-full resolution.

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # This makes GPU N appear as GPU 0 to CuPy

import logging
import time
from pathlib import Path

import h5py
import numpy as np
import tifffile
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import fourier_shift
from scipy.signal.windows import tukey
from skimage.registration import phase_cross_correlation
from tqdm.auto import tqdm

from ptychi.utils import (
    add_additional_opr_probe_modes_to_probe,
    get_default_complex_dtype,
    orthogonalize_initial_probe,
)

from utils import (
    center_crop_or_pad,
    collect_rpi_params,
    fourier_resample,
    fourier_ring_correlation,
    fourier_upsample_object,
    frc_half_bit_threshold,
    gray_uint16,
    make_disk_probe,
    make_rpi_recon_dir_name,
    plot_frc,
    probe_fourier_radius,
    remove_phase_ramp,
    rescale_probe_to_counts,
    rpi_diffraction_loss,
    save_initial_conditions,
    simulate_rpi_diffraction,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


#%% ---------------------------------------------------------------- paths

scan = "S0025"
data_root = Path("/mnt/micdata2/12IDC/2026_Data/2026_3/04_ptycho")

dp_file = data_root / "preproc" / scan / "data_roi0_Ndp1024_dp.hdf5"
para_file = data_root / "preproc" / scan / "data_roi0_Ndp1024_para.hdf5"

# Prior multi-position Pty-Chi reconstruction used as the source of the probe: a cRZP_50nm
# step scan of the same star from the same session. Set to None to synthesize a disk probe
# instead.
init_recon_file = (
    data_root / "ptychi_recons" / "S0015"
    / "Ndp512_LSQML_c150_m0.5_gaussian_p10_cp_mm_opr3_ic_pc100_f_ul2" / "recon_Niter1000.h5"
)

out_dir = Path("/mnt/micdata2/12IDC/2026_Data/2026_3/04_ptycho") / "ptychi_recons"
# out_dir = Path(r"\\micdata\data3\fengling\2026_03_results") / "ptychi_recons"
recon_dir_suffix = "_timeseries"         # appended to the folder name, e.g. "_v2" or "_pos"

frame_indices = None       # exposures to reconstruct; None = all of them (range(4) to test)
reuse_saved_frames = True  # load frames already in rpi_frames.h5 instead of redoing them

# --- preprocessing (only when para_file does not exist yet) -----------------
# A single-scan port of the beamline preprocessor
# 04_ptycho/python_scripts/2A_12ide_preprocess.py (+ position_extraction_utils.read_raw_pos):
# same crop, cleaning, detector mask and output layout, so the files written here are
# interchangeable with 2A's. Running 2A itself on this scan (scanNo_start = scanNo_end = 25)
# works just as well; this cell is then skipped.
preprocess_if_missing = True
raw_scan_dir = data_root / "ptycho" / scan
raw_pos_dir = data_root / "positions" / scan
det_pixel_mask_file = Path("/mnt/micdata2/12IDC/pixel_masks/pilatus2M_SAXS_valid_pixel_mask.h5")
beam_center_yx = (524, 748)          # 2A's cen_y, cen_x for the 50 nm ZPs
preproc_n_dp = 1024                  # 2A's det_Npixel -- the Ndp1024 in dp_file's name
preproc_det_dist_m = 10.0            # 2A's dist (the master file says 10000.0 mm)
pos_conv_fac_xy = (-1e-10, 1e-9)     # 2A's conv_fac['ok'] (ppX, ppY): interferometer counts -> m
use_trigger_diff = False             # 2A's default


#%% ---------------------------------------------------------------- preprocess raw data (2A port)


# def _read_first(h5f, keys):
#     """Scalar value of the first of `keys` present in `h5f`, or None (2A's _read_first)."""
#     for key in keys:
#         if key in h5f:
#             value = h5f[key][()]
#             return value.flat[0] if isinstance(value, np.ndarray) else value
#     return None


# def _read_raw_patterns(scan_dir, scan_num, n_pix, center_yx):
#     """2A's read_ptycho_files for one scan: every non-master line file, cropped to n_pix
#     around the beam center, with negative (module gap) and > 1e6 (bad) pixels zeroed.
#     Energy (keV) and exposure (s) come from the line files' /entry/Metadata, falling back
#     to the master file. Returns (dp, energy_kev, exposure_time_s)."""
#     import hdf5plugin  # noqa: F401 -- registers the LZ4 filter the raw Pilatus files use

#     cy, cx = center_yx
#     h = n_pix // 2
#     line_files = sorted(p for p in scan_dir.glob(f"*{scan_num:04d}_*.h5") if "master" not in p.name)
#     if not line_files:
#         raise FileNotFoundError(f"no raw line files in {scan_dir}")
#     dp, energy, exposure = [], None, None
#     for line_file in line_files:
#         with h5py.File(line_file, "r") as f:
#             data = f["entry/data/data"][..., cy - h : cy + h, cx - h : cx + h]
#             line_energy = _read_first(f, ["/entry/Metadata/monoE"])
#             line_exposure = _read_first(f, ["/entry/Metadata/ExposureTime"])
#         if line_energy is not None:
#             energy = line_energy
#         if line_exposure is not None:
#             exposure = line_exposure
#         if data.ndim == 2:
#             data = data[None]
#         data[(data < 0) | (data > 1e6)] = 0
#         dp.append(data)
#         print(f"  {line_file.name}: {data.shape[0]} patterns")
#     if energy is None or exposure is None:
#         master = next(scan_dir.glob("*_master.h5"))
#         with h5py.File(master, "r") as f:
#             if energy is None:
#                 energy = _read_first(f, ["/entry/instrument/monochromator/monoE"])
#             if exposure is None:
#                 exposure = _read_first(f, ["/entry/instrument/detector/ExposureTime"])
#     return np.concatenate(dp), energy, exposure


# def _read_raw_pos(pos_fname, use_trigger_diff=True):
#     """position_extraction_utils.read_raw_pos: per-exposure [x, y] interferometer readings
#     (raw counts), averaged within each value of the hardware trigger counter (column 2)."""
#     from scipy.stats import binned_statistic

#     with h5py.File(pos_fname, "r") as f:
#         data = f["/entry/data/data"][()]
#     pos_x, pos_y, trigger = data[:, 1], data[:, 7], data[:, 2]
#     bins = np.arange(trigger.min(), trigger.max() + 2)
#     idx_trigger = np.where(np.diff(trigger) != 0)[0] + 1
#     if use_trigger_diff:
#         x, y = pos_x[idx_trigger].mean(), pos_y[idx_trigger].mean()
#     else:
#         n_counts = np.histogram(trigger, bins=bins)[0]
#         n_per_exposure = int(n_counts[1]) if len(n_counts) > 1 else 1
#         x = binned_statistic(trigger, pos_x, statistic="mean", bins=bins)[0][1:]
#         y = binned_statistic(trigger, pos_y, statistic="mean", bins=bins)[0][1:]
#         if x.size > 1:
#             x[-1] = pos_x[idx_trigger[-1] : idx_trigger[-1] + n_per_exposure].mean()
#             y[-1] = pos_y[idx_trigger[-1] : idx_trigger[-1] + n_per_exposure].mean()
#     return np.vstack((x, y)).T


# if not para_file.exists():
#     if not preprocess_if_missing:
#         raise FileNotFoundError(f"{para_file} not found -- run 2A_12ide_preprocess.py on "
#                                 f"{scan}, or set preprocess_if_missing = True")
#     scan_num = int(scan[1:])
#     print(f"preprocessing raw scan {scan} from {raw_scan_dir}")
#     dp_raw, energy_raw, exposure_raw = _read_raw_patterns(
#         raw_scan_dir, scan_num, preproc_n_dp, beam_center_yx
#     )
#     pos_files = sorted(p for p in raw_pos_dir.glob(f"*{scan_num:04d}_*.h5") if "master" not in p.name)
#     if not pos_files:
#         raise FileNotFoundError(f"no interferometer files in {raw_pos_dir}")
#     pos_raw = np.concatenate([_read_raw_pos(p, use_trigger_diff) for p in pos_files])
#     pos_raw = pos_raw * np.asarray(pos_conv_fac_xy)
#     if abs(len(pos_raw) - len(dp_raw)) > 1:
#         # 2A falls back to the master file's nominal positions here, but for a timeseries
#         # those are the unused raster of the scan template, not the exposures.
#         raise ValueError(f"{len(pos_raw)} positions vs {len(dp_raw)} diffraction patterns")
#     if len(pos_raw) != len(dp_raw):
#         # 2A's off-by-one branch (drop_first_off_by_one = False): truncate to the shorter.
#         n_keep = min(len(pos_raw), len(dp_raw))
#         print(f"  WARNING: {len(pos_raw)} positions vs {len(dp_raw)} patterns, truncating to {n_keep}")
#         pos_raw, dp_raw = pos_raw[:n_keep], dp_raw[:n_keep]

#     dp_file.parent.mkdir(parents=True, exist_ok=True)
#     cy, cx = beam_center_yx
#     h = preproc_n_dp // 2
#     with h5py.File(dp_file, "w") as f:
#         f.create_dataset("dp", dtype="float32", data=dp_raw, compression="gzip")
#         if det_pixel_mask_file.exists():
#             with h5py.File(det_pixel_mask_file, "r") as fmask:
#                 valid = fmask["valid_pixel_mask"][cy - h : cy + h, cx - h : cx + h]
#             f.create_dataset("det_pixel_mask", dtype=bool, data=valid, compression="gzip")
#     with h5py.File(para_file, "w") as f:
#         f.create_dataset("energy", shape=(1,), dtype="float32", data=energy_raw)
#         f.create_dataset("detector_distance", shape=(1,), dtype="float32", data=preproc_det_dist_m)
#         f.create_dataset("exposure_time_s", shape=(1,), dtype="float32", data=exposure_raw)
#         for name, column in (("ppX", 0), ("ppY", 1)):
#             dset = f.create_dataset(name, dtype="float64", data=pos_raw[:, column])
#             dset.attrs["pos_status"] = "ok"
#             dset.attrs["pos_conv_fac"] = pos_conv_fac_xy[column]
#             dset.attrs["use_trigger_diff"] = use_trigger_diff
#     print(f"  wrote {dp_file} {dp_raw.shape} and {para_file.name} ({len(pos_raw)} positions)")
#     del dp_raw


#%% ---------------------------------------------------------------- read the parameters from the file
with h5py.File(para_file, "r") as f:
    print(f"keys in {para_file.name}: {list(f.keys())}")
    ppx = np.asarray(f["ppX"][()], dtype=np.float64).squeeze()
    ppy = np.asarray(f["ppY"][()], dtype=np.float64).squeeze()
    energy_kev = np.asarray(f["energy"][()], dtype=np.float32).squeeze()
    detector_distance_m = np.asarray(f["detector_distance"][()], dtype=np.float32).squeeze()
    exposure_time_ms = np.asarray(f["exposure_time_s"][()], dtype=np.float32).squeeze()


#%% ---------------------------------------------------------------- geometry & knobs

n_dp = 1024                          # detector crop
wavelength_m = 1.24e-9 / energy_kev # trasfer from keV to meters
det_pixel_m = 172e-6                # fracPy exampleData.dxd
det_dist_m = detector_distance_m    # fracPy exampleData.zo
far_field = True                    # fracPy propagatorType 'Fraunhofer'

pixel_size_m = wavelength_m * det_dist_m / (n_dp * det_pixel_m)

n_probe_modes = 10             # None = keep every incoherent mode in the prior probe
n_opr_modes = 1                  # a single frame carries no probe-variation information
probe_diameter_m = 3.5e-6        # only used when no probe comes from init_recon_file

# --- band limit -------------------------------------------------------------
# R = ko/kp, measured against the probe's own Fourier support (NOT the detector).
# The paper: R < 0.4 "virtually guaranteed to succeed", R <= 0.6 workable, R ~ 0.94
# is the theoretical limit. Here kp ~ 87 px, so R = 0.5 gives an 88 px object at
# ~102 nm pitch -- the same regime as the paper's own X-ray demo (70 px, 83 nm).
# The 30 nm Siemens star features are below this limit and cannot be recovered.
rpi_resolution_ratio = 10
rpi_kp_quantile = 0.98           # fraction of probe far-field power used to define kp

# --- optimizer --------------------------------------------------------------
rpi_optimizer_cls = torch.optim.Adam
num_epochs = 10000                # max optimizer iterations per restart
rpi_lr = 0.005                    # Adam step on an object of magnitude ~1
rpi_lr_decay_factor = 0.5
rpi_lr_decay_patience = 100      # if loss doesn't improve for this many epochs, decay lr*0.5
rpi_min_lr = 1e-10                # stop when lr decays below this
rpi_loss_floor = 1e-20            # stop when loss falls below this
rpi_num_restarts = 1             # measured: the solution is init-independent here
rpi_object_init = "unit"         # "unit" (1 + noise, a transmission object) or "random" (paper)
rpi_init_sigma = 0.1             # init noise std ("random" uses 1.0 per the paper)
rpi_background_counts = 0.0      # known detector background (Eq. 2's B_ij), if any
# rpi_diffraction_loss differentiates sqrt(pred): a float32 pixel of pred that underflows to
# 0 where the data has counts gives a -inf gradient, and one Adam step later the whole
# object is NaN. pred is clamped here first (as in simulation/RPI_SS_simu_probe_shapes.py).
rpi_intensity_floor = 1e-6       # counts

# --- band limit relaxation (this script only) --------------------------------
# Outside [rpi_relax_start, rpi_relax_end), the object is fully unconstrained
# (n_obj_lowres = n_dp, no cropping in Fourier space at all). At epoch rpi_relax_start
# the tight crop (rpi_resolution_ratio-derived) is suddenly applied, then every
# rpi_relaxation_freq epochs it grows back out -- capped at rpi_relax_max_ratio
# (n_obj_lowres_cap, RPI's ~0.94 theoretical limit; growing further within the window
# would only fit noise), reached exactly at rpi_relax_end -- at which point it jumps
# back to fully unconstrained (n_dp) again. Defaults below (0, num_epochs) reproduce a
# tight-from-epoch-0 schedule that never re-enters the unconstrained phase. Set
# rpi_relaxation_freq to None to disable relaxation entirely (fixed band limit, as in
# the base script).
rpi_relaxation_freq = 10000
rpi_relax_start = 0
rpi_relax_end = 10000
rpi_relax_max_ratio = 0.98   # ceiling achieved_R grows back to WITHIN the relax window

# --- staged probe update ----------------------------------------------------
# Set rpi_probe_start = 200 to freeze the probe for 200 iterations and then refine it.
# Measured on this dataset (frame 46), against the 81-position ptychography recon:
#     probe fixed          data loss 0.0097   eps 0.092   probe change  0.0%
#     release@200 anchor 0 data loss 0.0000   eps 0.092   probe change 18.5%
#     release@200 anchor 3 data loss 0.0046   eps 0.092   probe change  4.1%
# The Poisson noise floor is 0.0124, so every released run fits noise, and none improves
# the object. Default off. Useful only if the probe may have drifted between the
# calibration scan and the shot -- it has not here. Every frame gets its OWN refined probe
# when released, so a fixed probe (None) keeps the frames more consistent for averaging.
rpi_probe_start = 100
rpi_probe_lr_rel = 0.001         # probe lr = this * mean|P| (probe entries are ~1e-3)
rpi_probe_anchor = 3.0           # weight of ||P - P0||^2 / ||P0||^2 keeping P near calibration

rpi_illumination_threshold = 0.10   # fraction of peak illumination defining the usable FOV

# --- align + average (this script only) -------------------------------------
align_remove_ramp = True         # fit/remove each frame's phase ramp (else only its offset)
align_upsample_factor = 20       # subpixel precision of the registration: 1/20 px
align_iterations = 3             # register onto the running average this many times
align_margin_px = 32             # border kept around the illuminated box, absorbs the shifts
average_min_corr = None          # drop frames whose correlation with the average is below this

# fracPy flip switches
flip_dp_x = False
flip_dp_y = False
flip_positions_x = False
flip_positions_y = False
swap_position_axes = False       # True if stored positions are (x, y) not (y, x)

random_seed = 123

print(f"pixel size = {pixel_size_m * 1e9:.3f} nm, FOV = {n_dp * pixel_size_m * 1e6:.2f} um")

#%% ---------------------------------------------------------------- load diffraction patterns

with h5py.File(dp_file, "r") as f:
    print(f"keys in {dp_file.name}: {list(f.keys())}")
    patterns = f["dp"][()]
    # Dead/hot detector pixels. Fitting them as if they were real counts biases the
    # solution badly (ground-truth loss 0.036 -> 0.020 once masked).
    det_mask = np.asarray(f["det_pixel_mask"][()], dtype=bool)
print(f"raw ptychogram: {patterns.shape}")

patterns = center_crop_or_pad(patterns, n_dp)
det_mask = center_crop_or_pad(det_mask, n_dp)
if flip_dp_x:
    patterns = patterns[..., :, ::-1]
    det_mask = det_mask[:, ::-1]
if flip_dp_y:
    patterns = patterns[..., ::-1, :]
    det_mask = det_mask[::-1, :]
patterns = np.ascontiguousarray(patterns, dtype=np.float32)
det_mask = np.ascontiguousarray(det_mask)
np.clip(patterns, 0, None, out=patterns)

n_frames_total = len(patterns)
if frame_indices is None:
    frame_indices = range(n_frames_total)
frame_indices = np.asarray(list(frame_indices), dtype=int)
assert frame_indices.min() >= 0 and frame_indices.max() < n_frames_total, (
    f"frame_indices out of range for {n_frames_total} patterns"
)
patterns = patterns[frame_indices]
n_frames = len(frame_indices)
# Run label, not a frame: make_rpi_recon_dir_name / collect_rpi_params read `frame_index`
# from this module's globals.
frame_index = f"{frame_indices[0]}-{frame_indices[-1]}"

counts = (patterns * det_mask).sum(axis=(-2, -1))
print(f"reconstructing {n_frames} of {n_frames_total} exposures ({exposure_time_ms * 1e3:g} ms each), "
      f"valid detector pixels {det_mask.mean() * 100:.1f}%")
print(f"  counts per frame (valid pixels): min {counts.min():.3e}, median {np.median(counts):.3e}, "
      f"max {counts.max():.3e}")


#%% ---------------------------------------------------------------- positions (diagnostic)

# Per-exposure interferometer positions (2A: trigger-binned, in m). The sample is meant to
# sit still, so these only show the jitter between exposures -- a cross-check for the image
# registration below, not an input to the reconstruction (an RPI object lives in the probe
# frame).
positions_px_all = np.stack((np.atleast_1d(ppy), np.atleast_1d(ppx)), axis=-1) / pixel_size_m
if swap_position_axes:
    positions_px_all = positions_px_all[:, ::-1].copy()
if flip_positions_y:
    positions_px_all[:, 0] = -positions_px_all[:, 0]
if flip_positions_x:
    positions_px_all[:, 1] = -positions_px_all[:, 1]

if len(positions_px_all) == n_frames_total:
    positions_px = positions_px_all[frame_indices]
else:
    print(f"WARNING: {len(positions_px_all)} positions for {n_frames_total} patterns; "
          f"skipping the interferometer comparison")
    positions_px = np.full((n_frames, 2), np.nan)

pos_nm = (positions_px - positions_px.mean(axis=0, keepdims=True)) * pixel_size_m * 1e9
fig, ax = plt.subplots(figsize=(4.8, 4))
sc = ax.scatter(pos_nm[:, 1], pos_nm[:, 0], c=frame_indices, s=8, cmap="viridis")
fig.colorbar(sc, ax=ax, label="frame")
ax.set_aspect("equal")
ax.set_xlabel("x [nm]")
ax.set_ylabel("y [nm]")
ax.set_title(f"{scan} interferometer, mean removed\n"
             f"std y {np.std(pos_nm[:, 0]):.1f} nm, x {np.std(pos_nm[:, 1]):.1f} nm "
             f"(pixel {pixel_size_m * 1e9:.1f} nm)", fontsize=9)
plt.tight_layout()
plt.show()


#%% ---------------------------------------------------------------- initial probe

prior = {}
if init_recon_file is not None:
    with h5py.File(init_recon_file, "r") as f:
        print(f"keys in {init_recon_file.name}: {list(f.keys())}")
        prior["probe"] = np.asarray(f["probe"][()]).view(np.complex64)

if "probe" in prior:
    # The probe must be RESAMPLED onto the n_dp grid, not center-cropped: the array FOV
    # is fixed at wavelength*z/det_pixel regardless of n_dp (see fourier_resample).
    if prior["probe"].shape[-1] != n_dp:
        print(f"resampling probe {prior['probe'].shape[-1]} -> {n_dp} px over the fixed "
              f"{n_dp * pixel_size_m * 1e6:.2f} um FOV")
    probe = fourier_resample(prior["probe"], n_dp)
    # (n_opr, n_modes, h, w); fold any extra leading axes (e.g. a wavelength axis)
    # into the OPR axis.
    probe = probe.reshape((-1,) + probe.shape[-3:])
    probe = torch.as_tensor(np.ascontiguousarray(probe), dtype=get_default_complex_dtype())
    print(f"probe from {init_recon_file.name}: {tuple(probe.shape)}")
else:
    probe = torch.as_tensor(
        make_disk_probe(n_dp, probe_diameter_m / pixel_size_m),
        dtype=get_default_complex_dtype(),
    )
    print(f"synthesized disk probe, diameter {probe_diameter_m * 1e6:.2f} um")

# Incoherent modes: default to keeping all of them. Dropping modes throws away real
# incoherent power (the tail modes here carry ~27% of it) and the rescale below then
# inflates the survivors to compensate, which distorts the forward model.
if n_probe_modes is None:
    n_probe_modes = probe.shape[1]
if probe.shape[1] > n_probe_modes:
    probe = probe[:, :n_probe_modes]
elif probe.shape[1] < n_probe_modes:
    padded = torch.zeros(
        (probe.shape[0], n_probe_modes, *probe.shape[-2:]), dtype=get_default_complex_dtype()
    )
    padded[:, : probe.shape[1]] = probe
    probe = orthogonalize_initial_probe(padded, secondary_mode_energy=0.02)

# OPR modes.
if probe.shape[0] > n_opr_modes:
    probe = probe[:n_opr_modes]
elif probe.shape[0] < n_opr_modes:
    probe = add_additional_opr_probe_modes_to_probe(probe, n_opr_modes - probe.shape[0])

mode_power = (probe[0].abs() ** 2).sum(dim=(-2, -1))
mode_power = (mode_power / mode_power.sum()).numpy()
print(f"probe: {tuple(probe.shape)} (n_opr, n_modes, h, w)")
print(f"  incoherent mode power fractions: {np.round(mode_power, 4)}")

fig, axes = plt.subplots(1, probe.shape[1], figsize=(2.2 * probe.shape[1], 2.4))
for i, ax in enumerate(np.atleast_1d(axes)):
    ax.imshow(np.abs(probe[0, i].numpy()), cmap="gray")
    ax.set_title(f"mode {i}\n{mode_power[i] * 100:.1f}%", fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.show()


#%% ---------------------------------------------------------------- RPI setup

torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mask = torch.as_tensor(det_mask.astype(np.float32), device=torch_device)
# Rescaled to each frame's own counts in reconstruct_frame; everything derived from the
# probe in this cell (kp, the illumination footprint) does not depend on its scale.
probe_base = probe[0].to(torch_device)

# Band limit, defined against the probe's numerical aperture (see module docstring).
assert n_dp % 2 == 0, "n_dp must be even so that n_dp - n_obj_lowres stays even"
kp = probe_fourier_radius(probe_base, rpi_kp_quantile)
# n_obj_lowres is forced even, which keeps the zero-padding in fourier_upsample_object
# symmetric; an odd total pad puts DC one bin off and corrupts the whole upsampled array.
n_obj_lowres = 2 * int(round(rpi_resolution_ratio * kp))
n_obj_lowres = int(np.clip(n_obj_lowres, 2, n_dp))
achieved_R = (n_obj_lowres / 2) / kp
object_pixel_size_m = pixel_size_m * n_dp / n_obj_lowres
# Ceiling the relaxation schedule grows back out to -- see rpi_relax_max_ratio above:
# there is never a reason to grow past RPI's ~0.94 theoretical limit, so this (not n_dp)
# is what "capped-at-max" means everywhere in _schedule_size below.
n_obj_lowres_cap = 2 * int(round(rpi_relax_max_ratio * kp))
n_obj_lowres_cap = int(np.clip(n_obj_lowres_cap, 2, n_dp))
print(
    f"RPI: kp = {kp} px (detector half-width {n_dp // 2}) -> object {n_obj_lowres}x{n_obj_lowres}, "
    f"R = {achieved_R:.2f}, pixel size {object_pixel_size_m * 1e9:.1f} nm, device {torch_device}"
)
if achieved_R > 0.6:
    print(f"  WARNING: R = {achieved_R:.2f} exceeds the paper's reliable range (<= 0.6)")
if rpi_relaxation_freq and rpi_relax_end > rpi_relax_start:
    print(f"  bandlimit relaxation: capped at {n_obj_lowres_cap} (R = {rpi_relax_max_ratio:g}) "
          f"before epoch {rpi_relax_start}, cropped to {n_obj_lowres} there, growing every "
          f"{rpi_relaxation_freq} epochs back to {n_obj_lowres_cap} (R = {rpi_relax_max_ratio:g}) "
          f"by epoch {rpi_relax_end}")

# Output folder, in the same out_dir/scan/<tag>/ layout the Pty-Chi scripts use --
# see make_rpi_recon_dir_name for the tag (no shared LSQML/Pty-Chi knobs apply here).
recon_dir = out_dir / scan / make_rpi_recon_dir_name(
    recon_dir_suffix, optimizer_name=rpi_optimizer_cls.__name__
)
save_initial_conditions(recon_dir, params=collect_rpi_params(), positions_px=positions_px,
                        params_filename="rpi_params.json")

# Illuminated field of view: object pixels outside it are not constrained by the data.
illumination = (probe_base.abs() ** 2).sum(0)
illumination = (illumination / illumination.max()).cpu().numpy()
ill_rows = np.where(illumination.max(axis=1) > rpi_illumination_threshold)[0]
ill_cols = np.where(illumination.max(axis=0) > rpi_illumination_threshold)[0]
ill_slice = (slice(ill_rows[0], ill_rows[-1] + 1), slice(ill_cols[0], ill_cols[-1] + 1))
print(
    f"  illuminated FOV (> {rpi_illumination_threshold:g} of peak): "
    f"{ill_rows[-1] - ill_rows[0] + 1} x {ill_cols[-1] - ill_cols[0] + 1} px "
    f"= {(ill_rows[-1] - ill_rows[0] + 1) * pixel_size_m * 1e6:.2f} um"
)


def _lit_square(illum, threshold):
    """(row_slice, col_slice): even-sided square bbox of where `illum` exceeds `threshold`
    of its peak (FRC_figs4paper.lit_square). Square because fourier_ring_correlation bins
    by integer FFT radius, which is only isotropic in frequency for a square image."""
    rows, cols = np.where(illum > threshold * illum.max())
    side = max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    side += side % 2
    slices = []
    for lo, hi, n in ((rows.min(), rows.max(), illum.shape[0]), (cols.min(), cols.max(), illum.shape[1])):
        start = int(np.clip((lo + hi + 1) // 2 - side // 2, 0, n - side))
        slices.append(slice(start, start + side))
    return tuple(slices)


# Alignment windows on the full n_dp grid: `inner` is what gets registered, averaged and
# saved; `outer` adds align_margin_px around it so a Fourier shift wraps only margin pixels
# into view. `ii` is `inner` expressed inside an `outer` crop.
inner = _lit_square(illumination, rpi_illumination_threshold)
outer = tuple(slice(max(s.start - align_margin_px, 0), min(s.stop + align_margin_px, n_dp))
              for s in inner)
ii = tuple(slice(i.start - o.start, i.stop - o.start) for i, o in zip(inner, outer))
print(f"  align/average window {inner[0].stop - inner[0].start} px square "
      f"(+ {align_margin_px} px margin)")


#%% ---------------------------------------------------------------- band-limit geometry

# Band-limit geometry in reciprocal space, overlaid on the probe's far field: kp is a
# circular (isotropic) quantile of the probe's Fourier power, but n_obj_lowres actually crops
# the object's spectrum to a SQUARE box (fourier_upsample_object pads/crops a centered block,
# no radial mask) -- so the enforced cutoff reaches further out along the diagonals than a
# true disk of radius ko = R * kp would.
ko = n_obj_lowres / 2
probe_far = (torch.abs(torch.fft.fftshift(torch.fft.fft2(probe_base), dim=(-2, -1))) ** 2) \
    .sum(0).cpu().numpy()

probe_log_floor = 1e-3
probe_far_n = np.maximum(probe_far / probe_far.max(), probe_log_floor)

n_half = n_dp / 2
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im_probe = ax.imshow(np.log10(probe_far_n), cmap="gray", origin="lower",
                     vmin=np.log10(probe_log_floor), vmax=0,
                     extent=[-n_half, n_half, -n_half, n_half])
fig.colorbar(im_probe, ax=ax, location="right", fraction=0.046, pad=0.04,
            label="probe log10(I / I_max)")
ax.add_patch(plt.Circle((0, 0), kp, fill=False, color="C0", lw=1.5,
                        label=f"kp = {kp} px  (circle, {rpi_kp_quantile:g} quantile)"))
ax.add_patch(plt.Rectangle((-kp, -kp), 2 * kp, 2 * kp, fill=False, color="C1", lw=1.5,
                           label=f"2kp x 2kp = {2 * kp} px  (circumscribing box)"))
ax.add_patch(plt.Rectangle((-ko, -ko), 2 * ko, 2 * ko, fill=False, color="C2", lw=2,
                           label=f"2ko x 2ko = {n_obj_lowres} px  (n_obj_lowres, R = {achieved_R:.2f})"))
lim = 2 * kp
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ax.axhline(0, color="0.85", lw=0.5, zorder=0)
ax.axvline(0, color="0.85", lw=0.5, zorder=0)
ax.set_xlabel("kx [detector px]")
ax.set_ylabel("ky [detector px]")
ax.set_title("RPI band-limit geometry in reciprocal space")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()
fig.savefig(recon_dir / "bandlimit_init.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- per-frame reconstruction

probe_optimizable = rpi_probe_start is not None

# Band limit relaxation schedule: n_obj_lowres/achieved_R/object_pixel_size_m computed
# above are the tight, INITIAL (cropped) values; n_obj_lowres_cap (also computed above)
# is the ceiling -- _schedule_size below decides what n_obj_lowres should be at any given
# epoch (see the knob block for the 3-phase design: capped-at-max -> crop at
# rpi_relax_start -> grow back to the cap by rpi_relax_end).
n_obj_lowres_init, achieved_R_init, object_pixel_size_m_init = (
    n_obj_lowres, achieved_R, object_pixel_size_m
)
relax_enabled = bool(rpi_relaxation_freq) and rpi_relax_end > rpi_relax_start
if relax_enabled:
    n_relax_events = max((rpi_relax_end - rpi_relax_start) // rpi_relaxation_freq, 1)
    if rpi_relax_end > num_epochs:
        print(f"  WARNING: rpi_relax_end={rpi_relax_end} > num_epochs={num_epochs}; "
              f"the object won't reach the rpi_relax_max_ratio cap before training ends")


def _round_even(x):
    return int(2 * round(x / 2))


def _resize_object(obj, n_new):
    """Bidirectional version of fourier_upsample_object: crop OR zero-pad obj's own FFT
    to n_new (matching fourier_resample's crop branch for the shrink case). Needed
    because relaxation must be able to crop the object back down at rpi_relax_start,
    not just grow it."""
    n_old = obj.shape[-1]
    if n_new == n_old:
        return obj
    spec = torch.fft.fftshift(torch.fft.fft2(obj, norm="ortho"))
    if n_new > n_old:
        out = torch.zeros((n_new, n_new), dtype=spec.dtype, device=spec.device)
        lo = (n_new - n_old) // 2
        out[lo : lo + n_old, lo : lo + n_old] = spec
    else:
        lo = (n_old - n_new) // 2
        out = spec[lo : lo + n_new, lo : lo + n_new]
    return torch.fft.ifft2(torch.fft.ifftshift(out), norm="ortho") * (n_new / n_old)


def _schedule_size(epoch):
    """Target n_obj_lowres just before running epoch `epoch` (0-indexed).

    Caps at n_obj_lowres_cap (rpi_relax_max_ratio), not n_dp: RPI has no reliable signal
    past R ~ 0.94 (see module docstring), so there's never a reason to grow further,
    inside the relax window or out. The epoch == rpi_relax_end - 1 branch guarantees the
    cap is actually reached BY the last epoch of the window even when
    rpi_relax_end == num_epochs (the loop never visits epoch rpi_relax_end itself, so
    waiting for that epoch to snap to the cap would otherwise leave the last
    ~1/n_relax_events of the object permanently cropped)."""
    if not relax_enabled:
        return n_obj_lowres_init
    if epoch < rpi_relax_start:
        return n_obj_lowres_cap
    if epoch >= rpi_relax_end - 1:
        return n_obj_lowres_cap
    steps = (epoch - rpi_relax_start) // rpi_relaxation_freq
    frac = min(steps / n_relax_events, 1.0)
    return _round_even(n_obj_lowres_init + (n_obj_lowres_cap - n_obj_lowres_init) * frac)


def reconstruct_frame(measured, desc=""):
    """RPI reconstruction of one measured pattern: the single-frame script's restart loop,
    with the calibration probe rescaled to THIS frame's counts. Every frame starts from the
    same random init (random_seed + restart), so frames differ only through their data.
    Returns the best restart's results as a dict."""
    probe_ref = rescale_probe_to_counts(probe_base, measured, mask)  # calibration probe, the anchor
    probe_ref_power = (probe_ref.abs() ** 2).sum()
    probe_lr = rpi_probe_lr_rel * probe_ref.abs().mean().item()
    # Poisson shot-noise floor of the loss: Var(sqrt(I)) ~ 1/4 per valid pixel. A converged
    # reconstruction should land NEAR this, not far below it -- below means it is fitting noise.
    noise_floor = float((mask.sum() / 4) / (measured * mask).sum())

    best = None
    for restart in range(rpi_num_restarts):
        n_obj_lowres = _schedule_size(0)
        relax_history = [(0, n_obj_lowres)]

        torch.manual_seed(random_seed + restart)
        noise = torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device) \
            + 1j * torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device)
        if rpi_object_init == "random":                # the paper's init (its objects were random)
            obj_lowres = rpi_init_sigma * noise
        else:                                          # a transmission object sits near 1
            obj_lowres = torch.ones_like(noise) + rpi_init_sigma * noise
        obj_lowres = obj_lowres.to(get_default_complex_dtype()).requires_grad_(True)

        probe_var = probe_ref.clone().requires_grad_(probe_optimizable)
        groups = [{"params": [obj_lowres], "lr": rpi_lr}]
        if probe_optimizable:
            groups.append({"params": [probe_var], "lr": probe_lr})
        optimizer = rpi_optimizer_cls(groups)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=rpi_lr_decay_factor, patience=rpi_lr_decay_patience
        )

        losses = []
        bar = tqdm(range(num_epochs), desc=f"{desc} restart {restart + 1}/{rpi_num_restarts}",
                   leave=False)
        for epoch in bar:
            target = _schedule_size(epoch)
            if target != n_obj_lowres:
                # Re-embed the object's own (unchanged) spectrum into a differently-sized
                # zero-padded/cropped grid (see the single-frame script for the details);
                # obj_lowres becomes a new leaf tensor, so it must replace the old one in the
                # optimizer's param group, and Adam reinitializes its state on the next step.
                with torch.no_grad():
                    obj_lowres = _resize_object(obj_lowres, target).requires_grad_(True)
                optimizer.param_groups[0]["params"] = [obj_lowres]
                n_obj_lowres = target
                relax_history.append((epoch, n_obj_lowres))

            probe_live = probe_optimizable and epoch >= rpi_probe_start
            probe_now = probe_var if probe_live else probe_ref

            optimizer.zero_grad()
            pred = simulate_rpi_diffraction(obj_lowres, probe_now, n_dp, rpi_background_counts)
            loss = rpi_diffraction_loss(pred.clamp_min(rpi_intensity_floor), measured, mask)
            total = loss
            if probe_live and rpi_probe_anchor > 0:
                total = total + rpi_probe_anchor * ((probe_now - probe_ref).abs() ** 2).sum() / probe_ref_power
            total.backward()
            # Checked before step(): a finite objective can still have an infinite gradient,
            # and stepping on it would leave obj_lowres NaN. Stopping keeps the last finite one.
            live_params = [obj_lowres] + ([probe_var] if probe_live else [])
            if not (torch.isfinite(total) and all(torch.isfinite(p.grad).all() for p in live_params)):
                bar.write(f"  {desc} epoch {epoch}: non-finite objective or gradient, stopping here")
                break
            optimizer.step()
            if probe_live:
                # Remove the O <-> P scaling ambiguity opened by releasing the probe.
                with torch.no_grad():
                    probe_var *= torch.sqrt(probe_ref_power / (probe_var.abs() ** 2).sum())

            losses.append(loss.item())
            scheduler.step(losses[-1])
            lr_now = optimizer.param_groups[0]["lr"]
            if epoch % 20 == 0 or epoch == num_epochs - 1:
                bar.set_postfix(loss=f"{losses[-1]:.5f}", floor=f"{noise_floor:.5f}", lr=f"{lr_now:.2e}",
                                probe="on" if probe_live else "off", nobj=n_obj_lowres)

            if losses[-1] < rpi_loss_floor or lr_now < rpi_min_lr:
                break
        bar.close()
        if not losses:
            raise RuntimeError(f"{desc}: non-finite objective at the first epoch -- check the inputs")

        if best is None or losses[-1] < best["final_loss"]:
            best = {
                "obj_lowres": obj_lowres.detach().clone(),
                "probe": probe_var.detach().clone(),
                "losses": losses,
                "final_loss": losses[-1],
                "n_obj_lowres": n_obj_lowres,
                "relax_history": relax_history,
            }

    best["noise_floor"] = noise_floor
    best["achieved_R"] = (best["n_obj_lowres"] / 2) / kp
    best["probe_change_pct"] = (
        float((best["probe"] - probe_ref).abs().sum() / probe_ref.abs().sum()) * 100
        if probe_optimizable else 0.0
    )
    return best


#%% ---------------------------------------------------------------- run every frame

# One group per frame in rpi_frames.h5, written as soon as the frame finishes, so a crash
# costs at most the frame in progress. With reuse_saved_frames, frames already in the file
# are loaded instead of redone (the folder name encodes the knobs, so a changed setup lands
# in a new folder rather than reusing stale frames).
frames_file = recon_dir / "rpi_frames.h5"
outer_shape = (outer[0].stop - outer[0].start, outer[1].stop - outer[1].start)
crops = np.zeros((n_frames, *outer_shape), dtype=np.complex64)
final_loss = np.zeros(n_frames)
noise_floor = np.zeros(n_frames)
n_iters = np.zeros(n_frames, dtype=int)
n_obj_final = np.zeros(n_frames, dtype=int)
probe_change_pct = np.zeros(n_frames)

t_start = time.time()
for i, idx in enumerate(frame_indices):
    key = f"frame{idx:03d}"
    t0 = time.time()
    # The file is open only to read or write a frame, never during a reconstruction, so an
    # interrupt mid-frame cannot leave it half-written.
    with h5py.File(frames_file, "a") as f:
        loaded = reuse_saved_frames and key in f
        if loaded:
            g = f[key]
            obj_lowres_np = g["object_lowres"][()]
            n_iters[i] = len(g["loss"])
            final_loss[i], noise_floor[i] = g.attrs["final_loss"], g.attrs["noise_floor"]
            n_obj_final[i], probe_change_pct[i] = g.attrs["n_obj_lowres"], g.attrs["probe_change_pct"]
    if not loaded:
        measured = torch.as_tensor(patterns[i], dtype=torch.float32, device=torch_device)
        res = reconstruct_frame(measured, desc=f"frame {idx} ({i + 1}/{n_frames})")
        obj_lowres_np = res["obj_lowres"].cpu().numpy().astype(np.complex64)
        n_iters[i] = len(res["losses"])
        final_loss[i], noise_floor[i] = res["final_loss"], res["noise_floor"]
        n_obj_final[i], probe_change_pct[i] = res["n_obj_lowres"], res["probe_change_pct"]
        with h5py.File(frames_file, "a") as f:
            if key in f:
                del f[key]
            g = f.create_group(key)
            g.create_dataset("object_lowres", data=obj_lowres_np)
            g.create_dataset("loss", data=np.asarray(res["losses"], dtype=np.float64))
            g.create_dataset("relax_schedule", data=np.asarray(res["relax_history"], dtype=np.int64))
            g.attrs.update({
                "frame_index": int(idx),
                "final_loss": res["final_loss"],
                "noise_floor": res["noise_floor"],
                "counts": float(counts[i]),
                "n_obj_lowres": res["n_obj_lowres"],
                "achieved_R": res["achieved_R"],
                "probe_change_pct": res["probe_change_pct"],
            })

    with torch.no_grad():
        obj_fullres = fourier_upsample_object(torch.as_tensor(obj_lowres_np, device=torch_device), n_dp)
    crops[i] = obj_fullres.cpu().numpy()[outer]
    print(f"  frame {idx:3d} ({i + 1}/{n_frames}): {n_iters[i]} iters, loss {final_loss[i]:.5f} "
          f"= {final_loss[i] / noise_floor[i]:.2f} x floor, {counts[i]:.3e} counts, "
          f"Nobj {n_obj_final[i]}, probe change {probe_change_pct[i]:.1f}%, "
          + ("loaded" if loaded else f"{time.time() - t0:.0f} s"))

print(f"{n_frames} frames in {(time.time() - t_start) / 60:.1f} min -> {frames_file}")
n_overfit = int((final_loss < 0.7 * noise_floor).sum())
if n_overfit:
    print(f"  NOTE: {n_overfit} frames end well below their Poisson floor (< 0.7 x) -- the fit "
          f"is absorbing shot noise. Lower rpi_resolution_ratio.")


#%% ---------------------------------------------------------------- align + average

# Every frame images the same patch of the star, but (i) the sample jitters by ~1 px between
# exposures, and (ii) each single-shot solution is only defined up to a global phase -- plus
# a small linear phase ramp once the probe is released or the beam pointing jitters (a far
# field shift). So: fix each frame's phase gauge on the illuminated window, then register
# every frame onto the running average and re-average, align_iterations times. Shifts are
# always re-estimated from the gauge-fixed crops, never accumulated. This cell re-runs on
# its own after the frame loop.


def _apply_phase_gauge(img, ramp_cycles_per_px, offset_rad, center_rc):
    """Divide out, over all of `img`, a phase ramp/offset that remove_phase_ramp fitted on a
    sub-window whose center is pixel `center_rc` of `img` (FRC_figs4paper.apply_phase_gauge)."""
    y = np.arange(img.shape[-2])[:, None] - center_rc[0]
    x = np.arange(img.shape[-1])[None, :] - center_rc[1]
    ramp = 2 * np.pi * (ramp_cycles_per_px[0] * y + ramp_cycles_per_px[1] * x)
    return img * np.exp(-1j * (ramp + offset_rad))


h_in, w_in = ii[0].stop - ii[0].start, ii[1].stop - ii[1].start
align_window = tukey(h_in, 0.25)[:, None] * tukey(w_in, 0.25)[None, :]


def _register(ref, img):
    """Subpixel (row, col) shift that moves `img` onto `ref` (both complex, inner window):
    complex cross-correlation of the mean-subtracted, Tukey-windowed images, so amplitude
    AND phase contrast count (utils.align_pair correlates amplitude only, and this star is
    mostly a phase object). normalization=None: phase normalization whitens the spectra,
    which on noisy single-shot reconstructions hands the peak to the noise."""
    a = (ref - ref.mean()) * align_window
    b = (img - img.mean()) * align_window
    shift, _, _ = phase_cross_correlation(a, b, upsample_factor=align_upsample_factor,
                                          normalization=None)
    return shift


def _complex_corr(a, b):
    """|normalized complex correlation| of two same-shape arrays, means removed
    (phase_metrics' complex_corr in simulation/RPI_SS_simu_probe_shapes.py)."""
    am, bm = a - a.mean(), b - b.mean()
    return float(abs(np.vdot(bm, am)) / np.sqrt(np.vdot(am, am).real * np.vdot(bm, bm).real))


# (a) Phase gauge of each frame, fitted on the illuminated window only.
center_in = (ii[0].start + (h_in - 1) / 2, ii[1].start + (w_in - 1) / 2)
ramps = np.zeros((n_frames, 2))
gauge_offset = np.zeros(n_frames)
gauged = np.empty_like(crops)
for i in range(n_frames):
    if align_remove_ramp:
        _, ramps[i], gauge_offset[i] = remove_phase_ramp(crops[i][ii])
    else:
        gauge_offset[i] = np.angle(crops[i][ii].sum())
    gauged[i] = _apply_phase_gauge(crops[i], ramps[i], gauge_offset[i], center_in)

def _leave_one_out(ref, frame):
    """The average without `frame`'s own contribution. A frame's noise correlates perfectly
    with itself at zero shift and zero phase, so registering it against an average that
    contains it pulls every shift toward zero. On 40 synthetic frames (1.2 px rms jitter,
    0.17 rad single-frame phase noise) the shift error was 0.31 px rms against the plain
    average and 0.07 px against this."""
    return (n_frames * ref - frame) / (n_frames - 1) if n_frames > 1 else ref


# (b, c) Register onto the running (leave-one-out) average. The mean shift is removed each
# pass, so the average stays centered on the illumination rather than drifting.
ref = gauged.mean(axis=0)
shifts = np.zeros((n_frames, 2))
align_phase = np.zeros(n_frames)
aligned = gauged.copy()
for it in range(align_iterations):
    for i in range(n_frames):
        shifts[i] = _register(_leave_one_out(ref, aligned[i])[ii], gauged[i][ii])
    shifts -= shifts.mean(axis=0)
    for i in range(n_frames):
        ref_i = _leave_one_out(ref, aligned[i])
        shifted = np.fft.ifft2(fourier_shift(np.fft.fft2(gauged[i]), shifts[i]))
        align_phase[i] = np.angle(np.vdot(shifted[ii], ref_i[ii]))
        aligned[i] = shifted * np.exp(1j * align_phase[i])
    ref = aligned.mean(axis=0)
    print(f"  alignment pass {it + 1}/{align_iterations}: |shift| median "
          f"{np.median(np.hypot(*shifts.T)):.2f} px, max {np.hypot(*shifts.T).max():.2f} px")

# (d) Per-frame agreement with the (leave-one-out) average, and optional rejection.
corr = np.array([_complex_corr(aligned[i][ii], _leave_one_out(ref, aligned[i])[ii])
                 for i in range(n_frames)])
kept = np.ones(n_frames, dtype=bool) if average_min_corr is None else corr >= average_min_corr
assert kept.any(), f"no frame reaches average_min_corr = {average_min_corr}"
print(f"  correlation with the average: min {corr.min():.3f}, median {np.median(corr):.3f}, "
      f"max {corr.max():.3f}; averaging {kept.sum()} of {n_frames} frames")

# (e) Averages over the kept frames, on the inner window. The phase is a circular mean (the
# angle of the mean unit phasor), so it never wraps; phase_std is the per-pixel spread of
# each frame's phase about it.
stack = aligned[:, ii[0], ii[1]]
amp = np.abs(stack[kept])
object_avg = stack[kept].mean(axis=0)
modulus_avg = amp.mean(axis=0)
phase_avg = np.angle((stack[kept] / np.maximum(amp, 1e-12)).mean(axis=0))
phase_std = np.angle(stack[kept] * np.exp(-1j * phase_avg)).std(axis=0)

shifts_nm = shifts * pixel_size_m * 1e9
if np.isfinite(pos_nm).all():
    # Sign and axis conventions of the interferometer relative to the image are not pinned
    # down here: a strongly NEGATIVE correlation is as good a match as a positive one.
    r_y = np.corrcoef(shifts_nm[:, 0], pos_nm[:, 0])[0, 1]
    r_x = np.corrcoef(shifts_nm[:, 1], pos_nm[:, 1])[0, 1]
    print(f"  registration shift vs interferometer: r_y = {r_y:+.2f}, r_x = {r_x:+.2f} "
          f"(shift std y {shifts_nm[:, 0].std():.1f}, x {shifts_nm[:, 1].std():.1f} nm)")


#%% ---------------------------------------------------------------- inspect

# Per-frame diagnostics against frame index.
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
axes[0, 0].plot(frame_indices, final_loss / noise_floor, ".-", lw=0.5)
axes[0, 0].axhline(1, color="0.5", ls="--", lw=1)
axes[0, 0].set_ylabel("final loss / Poisson floor")
axes[0, 1].plot(frame_indices, counts, ".-", lw=0.5)
axes[0, 1].set_ylabel("counts (valid pixels)")
axes[1, 0].plot(frame_indices, corr, ".-", lw=0.5)
axes[1, 0].plot(frame_indices[~kept], corr[~kept], "x", color="red")   # dropped frames
if average_min_corr is not None:
    axes[1, 0].axhline(average_min_corr, color="red", ls="--", lw=1)
axes[1, 0].set_ylabel("correlation with average")
axes[1, 1].plot(frame_indices, shifts_nm[:, 0], ".-", lw=0.5, color="C0", label="registration y")
axes[1, 1].plot(frame_indices, shifts_nm[:, 1], ".-", lw=0.5, color="C1", label="registration x")
axes[1, 1].plot(frame_indices, pos_nm[:, 0], "--", lw=0.8, color="C0", alpha=0.6,
                label="interferometer y")
axes[1, 1].plot(frame_indices, pos_nm[:, 1], "--", lw=0.8, color="C1", alpha=0.6,
                label="interferometer x")
axes[1, 1].set_ylabel("shift / position [nm], mean removed")
axes[1, 1].legend(fontsize=7, ncol=2)
for ax in axes[1]:
    ax.set_xlabel("frame")
fig.suptitle(f"{scan}: {n_frames} single-shot RPI reconstructions")
plt.tight_layout()
plt.show()

# A few aligned single frames, on the averaged phase's color scale.
phase_lim = np.percentile(phase_avg, [1, 99])
n_show = min(8, n_frames)
fig, axes = plt.subplots(1, n_show, figsize=(2.2 * n_show, 2.6))
for ax, i in zip(np.atleast_1d(axes), np.linspace(0, n_frames - 1, n_show).astype(int)):
    ax.imshow(np.angle(stack[i]), cmap="gray", vmin=phase_lim[0], vmax=phase_lim[1])
    ax.set_title(f"frame {frame_indices[i]}\ncorr {corr[i]:.2f}", fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.show()

# Main result: a representative single frame (median correlation) against the average.
kept_idx = np.flatnonzero(kept)
rep = kept_idx[np.argsort(corr[kept_idx])[len(kept_idx) // 2]]
mod_lim = np.percentile(modulus_avg, [1, 99])
fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
panels = [
    (np.abs(stack[rep]), f"frame {frame_indices[rep]} modulus", mod_lim),
    (np.angle(stack[rep]), f"frame {frame_indices[rep]} phase", phase_lim),
    (phase_std, f"phase std over {kept.sum()} frames [rad]", None),
    (modulus_avg, f"average modulus ({kept.sum()} frames)", mod_lim),
    (phase_avg, f"average phase ({kept.sum()} frames)", phase_lim),
    (np.abs(object_avg), "|complex average|", None),
]
for ax, (img, title, clim) in zip(axes.ravel(), panels):
    im = ax.imshow(img, cmap="gray", vmin=None if clim is None else clim[0],
                   vmax=None if clim is None else clim[1])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.show()


#%% ---------------------------------------------------------------- save

with h5py.File(recon_dir / "rpi_average.h5", "w") as f:
    f.create_dataset("object_avg", data=object_avg.astype(np.complex64))
    f.create_dataset("modulus_avg", data=modulus_avg.astype(np.float32))
    f.create_dataset("phase_avg", data=phase_avg.astype(np.float32))
    f.create_dataset("phase_std", data=phase_std.astype(np.float32))
    f.create_dataset("objects_aligned", data=stack.astype(np.complex64))
    f.create_dataset("frame_indices", data=frame_indices)
    f.create_dataset("kept", data=kept)
    f.create_dataset("shifts_px", data=shifts)
    f.create_dataset("ramp_cycles_per_px", data=ramps)
    f.create_dataset("gauge_offset_rad", data=gauge_offset)
    f.create_dataset("align_phase_rad", data=align_phase)
    f.create_dataset("corr", data=corr)
    f.create_dataset("final_loss", data=final_loss)
    f.create_dataset("noise_floor", data=noise_floor)
    f.create_dataset("counts", data=counts)
    f.create_dataset("positions_px", data=positions_px)
    f.create_dataset("obj_pixel_size_m", data=np.float64(pixel_size_m))
    # [[row_start, row_stop], [col_start, col_stop]] of the saved window on the n_dp grid.
    f.create_dataset("inner_box", data=np.array([[s.start, s.stop] for s in inner]))
    f.attrs.update({
        "scan": scan,
        "init_recon_file": str(init_recon_file),
        "wavelength_m": float(wavelength_m),
        "detector_distance_m": float(det_dist_m),
        "rpi_resolution_ratio": achieved_R_init,
        "probe_fourier_radius_px": kp,
        "n_frames_used": int(kept.sum()),
    })
for name, img in (("modulus_avg", modulus_avg), ("phase_avg", phase_avg)):
    tifffile.imwrite(recon_dir / f"{name}.tiff", gray_uint16(img))
print(f"results in {recon_dir}")


#%% ---------------------------------------------------------------- FRC: does averaging help?

# Phase FRC between the averages of the even- and of the odd-numbered kept frames (two
# independent halves of the data), against the FRC between two single aligned frames.
if len(kept_idx) >= 4:
    def _circular_mean_phase(s):
        return np.angle((s / np.maximum(np.abs(s), 1e-12)).mean(axis=0))

    half_a, half_b = kept_idx[0::2], kept_idx[1::2]
    freq, frc_halves, n_ring = fourier_ring_correlation(
        _circular_mean_phase(stack[half_a]), _circular_mean_phase(stack[half_b]), pixel_size_m
    )
    _, frc_single, _ = fourier_ring_correlation(
        np.angle(stack[kept_idx[0]]), np.angle(stack[kept_idx[1]]), pixel_size_m
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_frc(freq, [frc_single, frc_halves], threshold=frc_half_bit_threshold(n_ring),
             labels=[f"frames {frame_indices[kept_idx[0]]} vs {frame_indices[kept_idx[1]]}",
                     f"even vs odd averages ({len(half_a)} + {len(half_b)} frames)"],
             title=f"{scan} phase FRC", ax=ax, resolution_in_label=True)
    plt.tight_layout()
    fig.savefig(recon_dir / "frc_average.png", dpi=120, bbox_inches="tight")
    plt.show()
