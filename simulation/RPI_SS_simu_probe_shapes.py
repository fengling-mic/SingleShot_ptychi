#%%
# Single-frame RPI (Randomized Probe Imaging) SIMULATION: does the SHAPE of a speckled
# probe's footprint matter? One complex object (mandril.tif phase, cameraman.tif
# amplitude), four probes that differ ONLY in their aperture -- disk, triangle, square,
# pentagon -- and the same band-limited RPI
# reconstruction as vislight/SS_recon_TV.py (Levitan et al., Opt. Express 28, 37103
# (2020), Eq. 1), scored against the known ground truth.
#
# Held fixed across the shapes, so that the aperture is the only variable:
#   - open area: every aperture has the area of a disk of probe_area_diameter_m
#     (aperture_diameter_for_area), so at equal dose the fluence per pixel matches too;
#   - speckle: one make_probe seed draws one diffuser field on the whole grid, and each
#     aperture cuts its footprint out of that same field;
#   - dose: every noiseless pattern is scaled to n_photons before Poisson sampling;
#   - object grid: with rpi_common_band_limit all shapes share the n_obj_lowres the first
#     shape's kp gives. The speckle grain, not the aperture, sets kp: with 82.5 nm grains
#     all four shapes gave kp = 100 px (0.95 quantile);
#   - reconstruction: the same initial object, optimizer and stopping rules.
#
# The probe is the exact one that made the data, held fixed as in the paper, so the only
# gauge left in the object is a global phase. Each run is scored against
#   band-limited truth  the truth's spectrum cropped to n_obj_lowres and padded back --
#                       the best object the forward model can represent;
#   full truth          the object the data was simulated from;
# over each shape's own footprint and over the intersection of all footprints (the same
# object pixels for every shape). The truth's own loss against the noisy data is the level
# a fit should reach; a final loss far below it means the fit is absorbing noise.
#
# Geometry: nominal 12-ID far field, 8 keV, 172 um pixels at 10 m -> 17.6 nm pixels and a
# 9.0 um FOV at n_dp = 512. At probe_area_diameter_m = 3 um every footprint stays inside
# FOV/2 (the triangle is the widest, 4.0 x 3.5 um), so the diffraction intensity stays
# Nyquist-sampled.
#
# Object: both images are shrunk to obj_image_scale of the FOV (1/3 -> 170 px = 3.0 um) and
# sit on a flat background, amplitude 1 and phase 0, like empty space around a sample. The
# footprints are then wider than the image -- the disk just fits it, the triangle, square
# and pentagon reach onto the flat border -- so the own-footprint metrics mix in different
# amounts of border. The common footprint and the FRC square lie inside the image and stay
# the fair comparison. Where the cameraman is dark the phase is undefined, so phase errors
# only count where the true amplitude reaches phase_metric_min_amplitude.
#
# Measured 2026-12-11 with mandril phase + cameraman amplitude at 1/3 of the FOV (50 nm
# grain, R 1 -> Nobj 330, 1e8 photons, TV 0, 4000 epochs): phase RMSE against the
# band-limited truth on the common footprint is 0.091 (triangle), 0.131 (square), 0.154
# (pentagon) and 0.163 rad (disk). The losses level off by ~1000 epochs, at 3.0 - 5.0x the
# truth's loss, in the same order. Caveats: the equal-area footprints cover different amounts
# of the 3 um image (the square lies entirely on it, the triangle spills most onto the flat
# border), and the FRC square contains the opaque coat, where the phase is undefined, so the
# phase FRC (290 - 310 nm) is degraded by it.
#
# Measured 2026-12-10 with the EARLIER object and probe (pure phase, mandril filling the
# grid; 82.5 nm grain, R 0.5 -> Nobj 100, 1e8 photons, TV 0, 4000 epochs); phase RMSE in
# rad against the band-limited truth:
#
#   simulated from                      own footprint    common footprint   loss / truth loss
#   full-res image                      0.029 - 0.033    0.029 (all four)   3.1 - 3.4
#   band-limited image (sim_bandlimit)  0.003            0.003 (all four)   0.97 - 0.98
#
# With the full-res image the error floor is the image's detail beyond the band, not photon
# noise: noise-free data (1000 epochs) gives 0.028 - 0.029 rad on the common pixels and a
# loss near 1.1e-3, not 0. On the common pixels the four shapes agree to 0.0002 rad. Only
# the triangle's own-footprint error is higher (0.033), concentrated in its corners (see
# recons.png); its loss is the highest of the four as well.

from utils import use_inline_backend
use_inline_backend()             # Plot Viewer-compatible backend, in its own cell

#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # This makes GPU N appear as GPU 0 to CuPy

import json
from pathlib import Path

import h5py
import numpy as np
import tifffile
import torch
import matplotlib.pyplot as plt
from skimage.transform import resize
from tqdm.auto import tqdm

from ptychi.utils import get_default_complex_dtype

from utils import (
    aperture,
    aperture_diameter_for_area,
    centered_extent,
    fourier_resample,
    fourier_ring_correlation,
    fourier_upsample_object,
    frc_crossing_px,
    frc_half_bit_threshold,
    make_probe,
    plot_complex,
    probe_fourier_radius,
    rpi_diffraction_loss,
    save_rpi_reconstruction,
    simulate_rpi_diffraction,
    total_variation,
)


#%% ---------------------------------------------------------------- paths

# \\micdata\data3 from Windows, /mnt/micdata3 on the Linux host. Branch rather than
# hardcode: on Windows, Path("/mnt/...").mkdir(parents=True) silently creates C:\mnt\... .
WINDOWS = os.name == "nt"
data_root = (Path("//micdata/data3") if WINDOWS else Path("/mnt/micdata3")) \
    / "fengling" / "RIP_simu_data"

phase_file = data_root / "mandril.tif"        # grey levels -> object phase
amplitude_file = data_root / "cameraman.tif"  # grey levels -> object amplitude; None = uniform 1
out_dir = data_root / "recons"
recon_dir_suffix = ""            # appended to the run folder name, e.g. "_v2"


#%% ---------------------------------------------------------------- geometry & knobs

# --- geometry (nominal 12-ID far field) -------------------------------------
energy_keV = 8.0
wavelength_m = 1.23984e-9 / energy_keV
det_pixel_m = 172e-6
det_dist_m = 10.0
n_dp = 512                       # detector grid = probe grid = full-res object grid
pixel_size_m = wavelength_m * det_dist_m / (n_dp * det_pixel_m)

# --- object -----------------------------------------------------------------
obj_image_scale = 1 / 3          # the images span this fraction of the FOV, centred, flat around
obj_phase_max_rad = np.pi / 2    # phase image min..max -> phase 0..this
obj_amplitude_min = 0.0          # amplitude image black -> this, white -> 1
phase_metric_min_amplitude = 0.1  # phase errors only count where |truth| reaches this
# False: simulate from the full-res image, whose detail beyond the RPI band the band-limited
# object cannot represent (model mismatch, as in an experiment). True: simulate from the
# image already cropped to that band -- an exact forward model, so only noise limits the fit.
sim_bandlimit_object = False

# --- probes -----------------------------------------------------------------
probe_shapes = ["disk", "triangle", "square", "pentagon"]   # aperture() kinds
probe_area_diameter_m = 3.0e-6   # every aperture gets the open area of a disk this wide
probe_speckle = 1.0              # fully developed: Rayleigh amplitude, uniform phase
probe_speckle_grain_m = 50e-9  # delivered grain (autocorrelation FWHM), as in 12ide202611
probe_edge_softness = 0.05       # tanh roll-off, fraction of the aperture radius
probe_seed = 0                   # one seed -> one speckle field, shared by every shape
footprint_threshold = 0.5        # aperture transmission that defines a shape's footprint

# --- dose -------------------------------------------------------------------
n_photons = 1e8                  # total counts per pattern, the same for every shape; None = noise-free
noise_seed = 0

# --- band limit -------------------------------------------------------------
# R = ko/kp against the probe's own Fourier support; the object grid is 2 R kp px.
rpi_resolution_ratio = 1
rpi_kp_quantile = 0.95           # fraction of probe far-field power used to define kp
rpi_common_band_limit = True     # one object grid for all shapes, from the first shape's kp

# --- TV regularization --------------------------------------------------------
rpi_tv_weight = 0.0              # 0 = off; see vislight/SS_recon_TV.py for working values

# --- optimizer --------------------------------------------------------------
rpi_optimizer_cls = torch.optim.Adam
num_epochs = 4000                # max optimizer iterations per shape
rpi_lr = 0.01                    # Adam step on an object of magnitude ~1
rpi_lr_decay_factor = 0.5
rpi_lr_decay_patience = 100      # if the objective doesn't improve for this many epochs, decay lr*0.5
rpi_min_lr = 1e-10               # stop when lr decays below this
rpi_loss_floor = 1e-20           # stop when loss falls below this
rpi_object_init = "unit"         # "unit" (1 + noise, a transmission object) or "random" (paper)
rpi_init_sigma = 0.1             # init noise std
rpi_intensity_floor = 1e-6       # counts; predicted intensity is clamped here before the sqrt
random_seed = 123

dose_tag = "noisefree" if n_photons is None else f"N{n_photons:.0e}".replace("+", "")
obj_tag = phase_file.stem + (f"-{amplitude_file.stem}" if amplitude_file is not None else "")
run_tag = (
    f"{obj_tag}_s{obj_image_scale:.2f}_ph{obj_phase_max_rad:.2f}"
    + (f"_a{obj_amplitude_min:g}" if amplitude_file is not None else "")
    + f"_D{probe_area_diameter_m * 1e6:g}um_"
    f"g{probe_speckle_grain_m * 1e9:g}nm_{dose_tag}_R{rpi_resolution_ratio:g}"
    + (f"_tv{rpi_tv_weight:g}" if rpi_tv_weight else "")
    + ("_blobj" if sim_bandlimit_object else "")
    + recon_dir_suffix
)
out_root = out_dir / run_tag
out_root.mkdir(parents=True, exist_ok=True)

# Colour follows the shape, in a fixed order; line styles repeat the encoding for
# colour-blind readers and greyscale prints.
SHAPE_COLORS = dict(zip(probe_shapes, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                       "#e87ba4", "#008300", "#4a3aa7", "#e34948"]))
SHAPE_STYLES = dict(zip(probe_shapes, ["-", "--", "-.", ":"] * 2))
GRID_COLOR, MUTED_COLOR = "#e1e0d9", "#898781"

print(f"pixel size = {pixel_size_m * 1e9:.2f} nm, FOV = {n_dp * pixel_size_m * 1e6:.2f} um")
print(f"results in {out_root}")


#%% ---------------------------------------------------------------- ground-truth object

def _load_grey(path, size):
    """A TIFF as a grey image in [0, 1], resized to size x size. Anti-aliased, since the
    images are shrunk several-fold."""
    img = tifffile.imread(path).astype(np.float64)
    if img.ndim == 3:            # RGB(A) -> grey
        img = img[..., :3].mean(axis=-1)
    img = resize(img, (size, size), order=3, anti_aliasing=True)
    return (img - img.min()) / np.ptp(img)


# Even size, so the images centre exactly; around them the grid stays flat at amplitude 1,
# phase 0.
n_img = 2 * int(round(obj_image_scale * n_dp / 2))
phase_img = _load_grey(phase_file, n_img)
amp_img = np.ones((n_img, n_img)) if amplitude_file is None else _load_grey(amplitude_file, n_img)
lo = (n_dp - n_img) // 2
obj_true = np.ones((n_dp, n_dp), dtype=np.complex64)
obj_true[lo : lo + n_img, lo : lo + n_img] = (
    (obj_amplitude_min + (1 - obj_amplitude_min) * amp_img)
    * np.exp(1j * obj_phase_max_rad * phase_img)
)
print(f"object: {n_img} px = {n_img * pixel_size_m * 1e6:.2f} um on the {n_dp} px grid; "
      f"phase 0..{obj_phase_max_rad:.3f} rad from {phase_file.name}, amplitude "
      + ("1" if amplitude_file is None else f"{obj_amplitude_min:g}..1 from {amplitude_file.name}"))

# The full-res object; with sim_bandlimit_object the band-limit cell replaces it later.
ext_obj = centered_extent(obj_true.shape, pixel_size_m, unit="um")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for ax, img_, title, label, clim in (
    (axes[0], np.abs(obj_true), "object amplitude", "amplitude", (0, 1)),
    (axes[1], np.angle(obj_true), "object phase", "phase [rad]", (0, obj_phase_max_rad)),
):
    im = ax.imshow(img_, cmap="gray", vmin=clim[0], vmax=clim[1], extent=ext_obj)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=label)
    ax.set_title(title)
    ax.set_xlabel("x [um]"), ax.set_ylabel("y [um]")
fig.savefig(out_root / "object.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- probes

probe_area_m2 = np.pi * (probe_area_diameter_m / 2) ** 2
_c = (np.arange(n_dp) - n_dp // 2) * pixel_size_m
X, Y = np.meshgrid(_c, _c, indexing="xy")        # make_probe's sample-plane grid

probes, footprints, diameters_m = {}, {}, {}
for shape in probe_shapes:
    diameters_m[shape] = float(aperture_diameter_for_area(shape, probe_area_m2))
    probes[shape] = make_probe(
        n_dp, kind=shape, diameter=diameters_m[shape], pixel_size_m=pixel_size_m,
        wavelength_m=wavelength_m, edge_softness=probe_edge_softness, speckle=probe_speckle,
        speckle_grain_m=probe_speckle_grain_m, seed=probe_seed, power=None,
        verbose=shape == probe_shapes[0],
    )[0]                                          # (n_opr, n_modes, h, w) -> (n_modes, h, w)
    ap = aperture(X, Y, shape, diameters_m[shape], edge_softness=probe_edge_softness,
                  min_edge=pixel_size_m)
    footprints[shape] = ap > footprint_threshold
    rows = np.flatnonzero(footprints[shape].any(axis=1))
    cols = np.flatnonzero(footprints[shape].any(axis=0))
    extent_px = max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1
    print(f"  {shape:9s} diameter {diameters_m[shape] * 1e6:.3f} um, open area "
          f"{ap.sum() * pixel_size_m ** 2 / probe_area_m2:.3f} x target, widest "
          f"{extent_px * pixel_size_m * 1e6:.2f} um")
    if extent_px > n_dp // 2:
        print(f"    WARNING: wider than FOV/2 ({n_dp // 2} px), so the diffraction intensity "
              f"is under-sampled -- reduce probe_area_diameter_m")

common_footprint = np.logical_and.reduce([footprints[s] for s in probe_shapes])
print(f"common footprint (inside every shape): {common_footprint.sum()} px")

# Amplitude and phase as generated (before the dose scaling, so the amplitude is in
# arbitrary units). Phase is hidden below 1% of the peak amplitude, as in show_probe; the
# speckle phase is uniformly random, hence the cyclic colour map.
n_shapes = len(probe_shapes)
probe_view_um = 1.15 * max(diameters_m.values()) * 1e6
amp_max = max(np.abs(probes[s][0]).max() for s in probe_shapes)
fig, axes = plt.subplots(2, n_shapes, figsize=(3.6 * n_shapes, 7.2), squeeze=False,
                         layout="constrained")
for col, s in enumerate(probe_shapes):
    amp = np.abs(probes[s][0])
    im_amp = axes[0, col].imshow(amp, cmap="gray", vmin=0, vmax=amp_max, extent=ext_obj)
    axes[0, col].set_title(f"{s}: amplitude")
    im_ph = axes[1, col].imshow(np.ma.masked_where(amp < 0.01 * amp.max(), np.angle(probes[s][0])),
                                cmap="twilight", vmin=-np.pi, vmax=np.pi, extent=ext_obj)
    axes[1, col].set_title(f"{s}: phase")
    for ax in axes[:, col]:
        ax.contour(_c * 1e6, _c * 1e6, footprints[s], levels=[0.5], colors=SHAPE_COLORS[s],
                   linewidths=1.0)
        ax.set_xlim(-probe_view_um / 2, probe_view_um / 2)
        ax.set_ylim(probe_view_um / 2, -probe_view_um / 2)
        ax.set_xlabel("x [um]"), ax.set_ylabel("y [um]")
fig.colorbar(im_amp, ax=axes[0, :].tolist(), shrink=0.8, label="amplitude [a.u.]")
cb = fig.colorbar(im_ph, ax=axes[1, :].tolist(), shrink=0.8, label="phase [rad]")
cb.set_ticks([-np.pi, 0, np.pi], labels=["-π", "0", "π"])
fig.savefig(out_root / "probe_amp_phase.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- band limit


def _n_obj_for(kp_px):
    # Forced even, which keeps the zero-padding in fourier_upsample_object symmetric; an
    # odd total pad puts DC one bin off and corrupts the whole upsampled array.
    return int(np.clip(2 * int(round(rpi_resolution_ratio * kp_px)), 2, n_dp))


# kp is a quantile of the normalized far-field power, so the dose scaling applied in the
# next cell does not change it.
assert n_dp % 2 == 0, "n_dp must be even so that n_dp - n_obj_lowres stays even"
kp = {s: probe_fourier_radius(torch.as_tensor(probes[s]), rpi_kp_quantile) for s in probe_shapes}
if rpi_common_band_limit:
    n_obj = dict.fromkeys(probe_shapes, _n_obj_for(kp[probe_shapes[0]]))
else:
    n_obj = {s: _n_obj_for(kp[s]) for s in probe_shapes}
achieved_R = {s: (n_obj[s] / 2) / kp[s] for s in probe_shapes}
object_pixel_size_m = {s: pixel_size_m * n_dp / n_obj[s] for s in probe_shapes}
if sim_bandlimit_object:
    assert rpi_common_band_limit, "sim_bandlimit_object needs one object grid for all shapes"
    obj_true = fourier_resample(fourier_resample(obj_true, n_obj[probe_shapes[0]]), n_dp) \
        .astype(np.complex64)
    print("simulating from the band-limited object (exact forward model)")
# The best object the model can represent: the truth's spectrum cropped to the object grid.
obj_true_bl = {
    s: fourier_resample(fourier_resample(obj_true, n_obj[s]), n_dp).astype(np.complex64)
    for s in probe_shapes
}
for s in probe_shapes:
    print(f"  {s:9s} kp = {kp[s]} px -> object {n_obj[s]}x{n_obj[s]}, R = {achieved_R[s]:.2f}, "
          f"pixel {object_pixel_size_m[s] * 1e9:.1f} nm")


#%% ---------------------------------------------------------------- simulate the diffraction patterns

torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
complex_dtype = get_default_complex_dtype()


def no_upsample(o, n):
    return o                     # an object already on the detector grid


def data_loss(pred, meas):
    # rpi_diffraction_loss differentiates sqrt(pred): a float32 pixel of pred that underflows
    # to exactly 0 where meas > 0 has an infinite gradient, and one Adam step later the whole
    # object is NaN (it hit the disk at epoch 3636 and the square at 1377 before this clamp).
    # The floor is far below one photon, so no real pixel is touched.
    return rpi_diffraction_loss(pred.clamp_min(rpi_intensity_floor), meas, mask)


rng = np.random.default_rng(noise_seed)
obj_true_t = torch.as_tensor(obj_true, dtype=complex_dtype, device=torch_device)
mask = torch.ones((n_dp, n_dp), dtype=torch.float32, device=torch_device)

probe_modes, clean, measured, truth_loss = {}, {}, {}, {}
for shape in probe_shapes:
    p = torch.as_tensor(probes[shape], dtype=complex_dtype, device=torch_device)
    with torch.no_grad():
        intensity = simulate_rpi_diffraction(obj_true_t, p, n_dp, 0.0, upsample=no_upsample)
        if n_photons is not None:
            # Scale the PROBE, not just the pattern, so the probe the reconstruction is
            # handed reproduces these counts exactly.
            scale = n_photons / intensity.sum()
            p = p * torch.sqrt(scale)
            intensity = intensity * scale
    probe_modes[shape] = p
    clean[shape] = intensity.cpu().numpy()
    meas = clean[shape] if n_photons is None else rng.poisson(clean[shape].astype(np.float64))
    measured[shape] = torch.as_tensor(meas, dtype=torch.float32, device=torch_device)
    truth_loss[shape] = float(data_loss(intensity, measured[shape]))
    print(f"  {shape:9s} counts {measured[shape].sum().item():.4e}, peak "
          f"{measured[shape].max().item():.3e}, truth loss {truth_loss[shape]:.3e}")


#%% ---------------------------------------------------------------- show probes and patterns

log_floor = 1e-4
log_counts = {s: np.log10(np.maximum(measured[s].cpu().numpy(), 1.0)) for s in probe_shapes}
counts_max = max(v.max() for v in log_counts.values())
half = n_dp / 2

fig, axes = plt.subplots(3, n_shapes, figsize=(3.6 * n_shapes, 10.5), squeeze=False,
                         layout="constrained")
for col, s in enumerate(probe_shapes):
    ax = axes[0, col]
    plot_complex(probe_modes[s], ax=ax, pixel_size_m=pixel_size_m, unit="um", colorbar=False,
                 title=f"{s}: probe (hue = phase)")
    ax.contour(_c * 1e6, _c * 1e6, footprints[s], levels=[0.5], colors=SHAPE_COLORS[s],
               linewidths=1.0)
    ax.set_xlim(-probe_view_um / 2, probe_view_um / 2)
    ax.set_ylim(probe_view_um / 2, -probe_view_um / 2)

    # The probe's own far field: kp (dashed circle) and the object's square band (solid).
    ax = axes[1, col]
    far = (torch.abs(torch.fft.fftshift(torch.fft.fft2(probe_modes[s]), dim=(-2, -1))) ** 2) \
        .sum(0).cpu().numpy()
    far = np.maximum(far / far.max(), log_floor)
    ax.imshow(np.log10(far), cmap="gray", origin="lower", vmin=np.log10(log_floor), vmax=0,
              extent=[-half, half, -half, half])
    ko = n_obj[s] / 2
    ax.add_patch(plt.Circle((0, 0), kp[s], fill=False, color="w", ls="--", lw=1.2))
    ax.add_patch(plt.Rectangle((-ko, -ko), 2 * ko, 2 * ko, fill=False, color="w", lw=1.2))
    lim = 1.6 * max(kp[s], ko)
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim)
    ax.set_xlabel("kx [detector px]"), ax.set_ylabel("ky [detector px]")
    ax.set_title(f"probe far field (log10)\nkp {kp[s]} px dashed, band R {achieved_R[s]:.2f} solid",
                 fontsize=9)

    ax = axes[2, col]
    im_dp = ax.imshow(log_counts[s], cmap="inferno", vmin=0, vmax=counts_max,
                      extent=[-half, half, -half, half], origin="lower")
    ax.set_xlabel("kx [detector px]"), ax.set_ylabel("ky [detector px]")
    ax.set_title(f"{s}: simulated pattern\n{measured[s].sum().item():.3g} counts", fontsize=9)
fig.colorbar(im_dp, ax=axes[2, :].tolist(), shrink=0.8, label="log10 counts")
fig.savefig(out_root / "probes.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- reconstruct


def reconstruct(measured_i, probe_now, n_obj_lowres, desc):
    """Band-limited RPI fit of one pattern with the probe held fixed: the run loop of
    vislight/SS_recon_TV.py without probe release or restarts."""
    upsample = no_upsample if n_obj_lowres == n_dp else fourier_upsample_object
    torch.manual_seed(random_seed)               # the same initial object for every shape
    noise = torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device) \
        + 1j * torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device)
    if rpi_object_init == "random":              # the paper's init (its objects were random)
        obj_lowres = rpi_init_sigma * noise
    else:                                        # a transmission object sits near 1
        obj_lowres = torch.ones_like(noise) + rpi_init_sigma * noise
    obj_lowres = obj_lowres.to(complex_dtype).requires_grad_(True)

    optimizer = rpi_optimizer_cls([obj_lowres], lr=rpi_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=rpi_lr_decay_factor, patience=rpi_lr_decay_patience
    )
    losses = []
    bar = tqdm(range(num_epochs), desc=desc, leave=True)
    for epoch in bar:
        optimizer.zero_grad()
        pred = simulate_rpi_diffraction(obj_lowres, probe_now, n_dp, 0.0, upsample=upsample)
        loss = data_loss(pred, measured_i)
        total = loss
        if rpi_tv_weight:                        # off (0) skips the TV term altogether
            tv = total_variation(obj_lowres)
            total = loss + rpi_tv_weight * tv
        total.backward()
        # Checked before step(): a finite objective can still have an infinite gradient, and
        # stepping on it would leave obj_lowres NaN. Stopping here keeps the last finite one.
        if not (torch.isfinite(total) and torch.isfinite(obj_lowres.grad).all()):
            bar.write(f"  epoch {epoch}: non-finite objective or gradient, stopping here")
            break
        optimizer.step()

        # losses holds the data term alone, so runs with different TV weights stay
        # comparable; the scheduler follows the objective actually minimized.
        losses.append(loss.item())
        scheduler.step(total.item())
        lr_now = optimizer.param_groups[0]["lr"]
        if epoch % 20 == 0 or epoch == num_epochs - 1:
            postfix = {"loss": f"{losses[-1]:.3e}", "lr": f"{lr_now:.2e}"}
            if rpi_tv_weight:
                postfix["tv"] = f"{tv.item():.4f}"
            bar.set_postfix(postfix)
        if losses[-1] < rpi_loss_floor or lr_now < rpi_min_lr:
            break
    bar.close()
    if not losses:
        raise RuntimeError("non-finite objective at the first epoch -- check the inputs")

    obj_lowres = obj_lowres.detach()
    with torch.no_grad():
        obj_fullres = upsample(obj_lowres, n_dp)
    return obj_lowres, obj_fullres, losses


results = {}
for s in probe_shapes:
    obj_lowres, obj_fullres, losses = reconstruct(measured[s], probe_modes[s], n_obj[s], desc=s)
    results[s] = {
        "obj_lowres": obj_lowres.cpu().numpy(),
        "obj_fullres": obj_fullres.cpu().numpy(),
        "losses": losses,
    }
    msg = f"  {s:9s} {len(losses)} iters, final loss {losses[-1]:.4e}"
    if n_photons is not None:
        msg += f" = {losses[-1] / truth_loss[s]:.2f} x the truth's loss"
    print(msg)


#%% ---------------------------------------------------------------- score against the ground truth


def phase_metrics(rec, ref, region):
    """Phase RMSE, amplitude RMSE, complex correlation and normalized complex error of `rec`
    against `ref` over the boolean `region`, after removing the global phase offset (the
    only gauge left with the probe fixed). The phase error is angle(rec * conj(ref)), so it
    never wraps, and only counts where |ref| >= phase_metric_min_amplitude: where the object
    is (nearly) opaque its phase is undefined."""
    a, b = rec[region], ref[region]
    a = a * np.exp(1j * np.angle(np.vdot(a, b)))
    lit = np.abs(b) >= phase_metric_min_amplitude
    am, bm = a - a.mean(), b - b.mean()
    c = np.vdot(a, b) / np.vdot(a, a)            # best complex scale of rec onto ref
    return {
        "phase_rmse_rad": float(np.sqrt(np.mean(np.angle(a[lit] * np.conj(b[lit])) ** 2))),
        "amplitude_rmse": float(np.sqrt(np.mean((np.abs(a) - np.abs(b)) ** 2))),
        "complex_corr": float(abs(np.vdot(bm, am))
                              / np.sqrt(np.vdot(am, am).real * np.vdot(bm, bm).real)),
        "complex_error": float(np.linalg.norm(c * a - b) / np.linalg.norm(b)),
    }


# Phase FRC on the largest centred square inside the common footprint: the same object
# pixels for every shape, and all of them illuminated.
ctr = n_dp // 2
h = 0
while h < ctr and common_footprint[ctr - h - 1 : ctr + h + 1, ctr - h - 1 : ctr + h + 1].all():
    h += 1
assert h >= 8, f"common footprint too small for an FRC ({2 * h} px square)"
frc_slice = (slice(ctr - h, ctr + h), slice(ctr - h, ctr + h))
frc_shape = (2 * h, 2 * h)
print(f"FRC square: {2 * h} px = {2 * h * pixel_size_m * 1e6:.2f} um")

metrics, frc_curves = {}, {}
for s in probe_shapes:
    rec = results[s]["obj_fullres"]
    m = {}
    for ref_name, ref in (("bl", obj_true_bl[s]), ("full", obj_true)):
        for region_name, region in (("own", footprints[s]), ("common", common_footprint)):
            for key, value in phase_metrics(rec, ref, region).items():
                m[f"{key}_{ref_name}_{region_name}"] = value
        a, b = rec[frc_slice], ref[frc_slice]
        a = a * np.exp(1j * np.angle(np.vdot(a, b)))
        frc_freq, frc, frc_n = fourier_ring_correlation(np.angle(a), np.angle(b), pixel_size_m)
        frc_thr = frc_half_bit_threshold(frc_n)
        r_px = frc_crossing_px(frc_freq, frc, frc_thr, frc_shape, pixel_size_m)
        m[f"frc_period_m_{ref_name}"] = frc_shape[0] * pixel_size_m / r_px if r_px else np.nan
        frc_curves[s, ref_name] = (frc_freq, frc, frc_thr)
    m["final_loss"] = results[s]["losses"][-1]
    m["truth_loss"] = truth_loss[s]
    m["n_iterations"] = len(results[s]["losses"])
    metrics[s] = m

table = [
    ("phase_rmse_rad_bl_own", "RMSE bl/own", "{:.4f}"),
    ("phase_rmse_rad_bl_common", "RMSE bl/common", "{:.4f}"),
    ("phase_rmse_rad_full_common", "RMSE full/common", "{:.4f}"),
    ("amplitude_rmse_bl_common", "ampRMSE bl/common", "{:.4f}"),
    ("complex_corr_bl_common", "corr bl/common", "{:.4f}"),
    ("frc_period_m_full", "FRC full [nm]", "{:.1f}"),
    ("final_loss", "loss", "{:.3e}"),
    ("truth_loss", "truth loss", "{:.3e}"),
]
print(f"phase RMSE in rad (where |truth| >= {phase_metric_min_amplitude:g}); bl = band-limited "
      f"truth, full = full truth; own / common footprint")
print(f"{'shape':10s}" + "".join(f"{label:>18s}" for _, label, _ in table))
for s in probe_shapes:
    vals = [metrics[s][key] * (1e9 if key.startswith("frc") else 1) for key, _, _ in table]
    print(f"{s:10s}" + "".join(f"{fmt.format(v):>18s}" for v, (_, _, fmt) in zip(vals, table)))


#%% ---------------------------------------------------------------- reconstructions vs truth

# One crop for every row: the bounding box of all footprints, so the panels line up.
union = np.logical_or.reduce([footprints[s] for s in probe_shapes])
pad = 8
rows = np.flatnonzero(union.any(axis=1))
cols = np.flatnonzero(union.any(axis=0))
crop = (slice(max(rows[0] - pad, 0), min(rows[-1] + pad + 1, n_dp)),
        slice(max(cols[0] - pad, 0), min(cols[-1] + pad + 1, n_dp)))
xc, yc = _c[crop[1]] * 1e6, _c[crop[0]] * 1e6
ext_crop = [xc[0], xc[-1], yc[-1], yc[0]]
phase_kw = dict(cmap="gray", vmin=0, vmax=obj_phase_max_rad, extent=ext_crop)
amp_kw = dict(cmap="gray", vmin=0, vmax=1, extent=ext_crop)

# Phase errors are blanked outside the footprint and where the truth is too dark for its
# phase to mean anything (the same rule as phase_metrics).
aligned, errors = {}, {}
for s in probe_shapes:
    rec, ref, fp = results[s]["obj_fullres"], obj_true_bl[s], footprints[s]
    aligned[s] = rec * np.exp(1j * np.angle(np.vdot(rec[fp], ref[fp])))
    errors[s] = np.where(fp & (np.abs(ref) >= phase_metric_min_amplitude),
                         np.angle(aligned[s] * np.conj(ref)), np.nan)
err_lim = max(np.nanpercentile(np.abs(errors[s]), 99) for s in probe_shapes)

fig, axes = plt.subplots(n_shapes + 1, 4, figsize=(16.5, 3.7 * (n_shapes + 1)),
                         layout="constrained")
axes[0, 0].imshow(np.abs(obj_true[crop]), **amp_kw)
axes[0, 0].set_title("truth amplitude")
axes[0, 1].imshow(np.angle(obj_true[crop]), **phase_kw)
axes[0, 1].set_title("truth phase")
axes[0, 2].imshow(np.angle(obj_true_bl[probe_shapes[0]][crop]), **phase_kw)
axes[0, 2].set_title(f"band-limited truth phase\nNobj {n_obj[probe_shapes[0]]} (noise where opaque)")
axes[0, 3].axis("off")
axes[0, 3].text(
    0.0, 0.95,
    f"{run_tag}\n\n"
    f"{'noise-free' if n_photons is None else f'{n_photons:.3g} photons per pattern'}\n"
    f"equal area: disk of {probe_area_diameter_m * 1e6:g} um\n"
    f"speckle grain {probe_speckle_grain_m * 1e9:g} nm, seed {probe_seed}\n"
    f"R = {rpi_resolution_ratio:g}, TV {rpi_tv_weight:g}, {num_epochs} epochs max\n\n"
    f"outline: the shape's footprint\nerror: reconstruction - band-limited truth\n"
    f"(blank where |truth| < {phase_metric_min_amplitude:g})",
    va="top", fontsize=9, transform=axes[0, 3].transAxes,
)
for row, s in enumerate(probe_shapes, start=1):
    inten = (np.abs(probe_modes[s].cpu().numpy()) ** 2).sum(0)
    axes[row, 0].imshow(inten[crop], cmap="gray", extent=ext_crop)
    axes[row, 0].set_title(f"{s}: probe intensity")
    im_amp = axes[row, 1].imshow(np.abs(aligned[s][crop]), **amp_kw)
    axes[row, 1].set_title("recon amplitude")
    im_ph = axes[row, 2].imshow(np.angle(aligned[s][crop]), **phase_kw)
    axes[row, 2].set_title("recon phase")
    im_err = axes[row, 3].imshow(errors[s][crop], cmap="RdBu_r", vmin=-err_lim, vmax=err_lim,
                                 extent=ext_crop)
    axes[row, 3].set_title(f"phase error, RMSE {metrics[s]['phase_rmse_rad_bl_own']:.3f} rad")
    for ax in axes[row]:
        ax.contour(xc, yc, footprints[s][crop], levels=[0.5], colors=SHAPE_COLORS[s],
                   linewidths=1.0)
for ax in axes[:, 0]:
    ax.set_ylabel("y [um]")
for ax in axes[-1, :]:
    ax.set_xlabel("x [um]")
fig.colorbar(im_amp, ax=axes[1:, 1].tolist(), shrink=0.5, label="amplitude")
fig.colorbar(im_ph, ax=axes[1:, 2].tolist(), shrink=0.5, label="phase [rad]")
fig.colorbar(im_err, ax=axes[1:, 3].tolist(), shrink=0.5, label="phase error [rad]")
fig.savefig(out_root / "recons.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- convergence, FRC, error summary


def _style(ax):
    ax.grid(color=GRID_COLOR, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")

ax = axes[0]
for s in probe_shapes:
    ax.semilogy(np.arange(1, len(results[s]["losses"]) + 1), results[s]["losses"],
                color=SHAPE_COLORS[s], ls=SHAPE_STYLES[s], lw=1.5, label=s)
    if n_photons is not None:
        ax.axhline(truth_loss[s], color=SHAPE_COLORS[s], ls=SHAPE_STYLES[s], lw=0.8, alpha=0.7)
ax.set_xlabel("iteration"), ax.set_ylabel("data loss")
ax.set_title("convergence" + ("" if n_photons is None else "  (thin lines: the truth's loss)"))
ax.legend(fontsize=8)
_style(ax)

ax = axes[1]
for s in probe_shapes:
    frc_freq, frc, frc_thr = frc_curves[s, "full"]
    period_nm = metrics[s]["frc_period_m_full"] * 1e9
    period_label = f"{period_nm:.0f} nm" if np.isfinite(period_nm) else "no crossing"
    ax.plot(frc_freq * 1e-6, frc, color=SHAPE_COLORS[s], ls=SHAPE_STYLES[s], lw=1.5,
            label=f"{s}  ({period_label})")
ax.plot(frc_freq * 1e-6, frc_thr, color=MUTED_COLOR, ls=(0, (4, 2)), lw=1, label="half-bit")
# Nyquist of the coarsest object grid along the axes: no detail beyond it is representable.
band_edge = 1 / (2 * max(object_pixel_size_m.values()))
ax.axvline(band_edge * 1e-6, color=MUTED_COLOR, ls=":", lw=1, label="object band edge")
ax.set_xlim(0, min(frc_freq[-1], 3 * band_edge) * 1e-6)   # nothing past the band but leakage
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("spatial frequency [1/um]"), ax.set_ylabel("phase FRC")
ax.set_title(f"phase FRC vs full truth, central {frc_shape[0]} px square")
ax.legend(fontsize=8)
_style(ax)

ax = axes[2]
vals = [metrics[s]["phase_rmse_rad_bl_common"] for s in probe_shapes]
bars = ax.bar(probe_shapes, vals, width=0.6, color=[SHAPE_COLORS[s] for s in probe_shapes],
              edgecolor="white", linewidth=2)
ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
ax.set_ylabel("phase RMSE [rad]")
ax.set_title("phase error vs band-limited truth\n(common footprint, same pixels for all)")
_style(ax)
ax.grid(axis="x", visible=False)

fig.savefig(out_root / "summary.png", dpi=120, bbox_inches="tight")
plt.show()


#%% ---------------------------------------------------------------- save

sim_params = {
    "phase_file": str(phase_file),
    "amplitude_file": str(amplitude_file) if amplitude_file is not None else None,
    "n_dp": n_dp,
    "energy_keV": energy_keV,
    "wavelength_m": wavelength_m,
    "det_pixel_m": det_pixel_m,
    "det_dist_m": det_dist_m,
    "pixel_size_m": pixel_size_m,
    "obj_image_scale": obj_image_scale,
    "obj_image_px": n_img,
    "obj_phase_max_rad": obj_phase_max_rad,
    "obj_amplitude_min": obj_amplitude_min,
    "phase_metric_min_amplitude": phase_metric_min_amplitude,
    "sim_bandlimit_object": sim_bandlimit_object,
    "probe_shapes": probe_shapes,
    "probe_area_diameter_m": probe_area_diameter_m,
    "probe_speckle": probe_speckle,
    "probe_speckle_grain_m": probe_speckle_grain_m,
    "probe_edge_softness": probe_edge_softness,
    "probe_seed": probe_seed,
    "footprint_threshold": footprint_threshold,
    "n_photons": n_photons,
    "noise_seed": noise_seed,
    "rpi_resolution_ratio": rpi_resolution_ratio,
    "rpi_kp_quantile": rpi_kp_quantile,
    "rpi_common_band_limit": rpi_common_band_limit,
    "rpi_tv_weight": rpi_tv_weight,
    "optimizer": rpi_optimizer_cls.__name__,
    "num_epochs": num_epochs,
    "rpi_lr": rpi_lr,
    "rpi_lr_decay_factor": rpi_lr_decay_factor,
    "rpi_lr_decay_patience": rpi_lr_decay_patience,
    "rpi_min_lr": rpi_min_lr,
    "rpi_loss_floor": rpi_loss_floor,
    "rpi_object_init": rpi_object_init,
    "rpi_init_sigma": rpi_init_sigma,
    "rpi_intensity_floor": rpi_intensity_floor,
    "random_seed": random_seed,
    # derived
    "aperture_diameter_m": diameters_m,
    "probe_fourier_radius_px": kp,
    "n_obj_lowres": n_obj,
    "achieved_R": achieved_R,
    "frc_square_px": frc_shape[0],
}
with open(out_root / "sim_params.json", "w") as f:
    json.dump(sim_params, f, indent=4)
with open(out_root / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# The simulated data on its own, so other algorithms can be run on exactly these patterns.
with h5py.File(out_root / "sim_data.h5", "w") as f:
    f.create_dataset("object_true", data=obj_true)
    f.attrs["pixel_size_m"] = pixel_size_m
    f.attrs["wavelength_m"] = wavelength_m
    f.attrs["n_photons"] = n_photons or 0.0       # 0 = noise-free
    for s in probe_shapes:
        g = f.create_group(s)
        g.create_dataset("probe", data=probe_modes[s].cpu().numpy()[None])   # (1, n_modes, h, w)
        g.create_dataset("pattern", data=measured[s].cpu().numpy()[None])    # (1, h, w)
        g.create_dataset("pattern_noiseless", data=clean[s][None].astype(np.float32))
        g.create_dataset("footprint", data=footprints[s])
        g.create_dataset("object_true_bandlimited", data=obj_true_bl[s])
        g.attrs["aperture_diameter_m"] = diameters_m[s]
        g.attrs["probe_fourier_radius_px"] = kp[s]
        g.attrs["n_obj_lowres"] = n_obj[s]

for s in probe_shapes:
    save_rpi_reconstruction(
        results[s]["obj_lowres"], results[s]["obj_fullres"], probe_modes[s][None],
        results[s]["losses"], out_root / s,
        pixel_size_m=pixel_size_m, object_pixel_size_m=object_pixel_size_m[s],
        illumination=footprints[s].astype(np.float32),
        extra_attrs={
            "shape": s,
            "aperture_diameter_m": diameters_m[s],
            "probe_fourier_radius_px": kp[s],
            "rpi_resolution_ratio": achieved_R[s],
            "rpi_tv_weight": rpi_tv_weight,
            "n_photons": n_photons or 0.0,
            **metrics[s],
        },
    )
print(f"results in {out_root}")

# %%
