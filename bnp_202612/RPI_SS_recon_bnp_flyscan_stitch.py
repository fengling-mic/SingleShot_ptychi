#%%
# Single-frame RPI reconstruction of EVERY diffraction pattern of an ordinary multi-position
# Bionanoprobe fly scan (S0020, Sandberg2, 2026-3), then stitching of the per-frame objects
# at their scan positions into one full field of view, next to the step-scan (LSQML)
# reconstruction of the same data.
#
# Each pattern is reconstructed on its own with the RPI forward model of Levitan et al.,
# "Single-frame far-field diffractive imaging with randomized illumination," Opt. Express
# 28, 37103 (2020), as 12ide202611/RPI_SS_recon_50nmZP_blrelax_timeseries.py does for one
# frame: a band-limited low-res object O', upsampled by zero-padding its own FFT, times the
# known probe, far field, incoherent sum over the probe modes. The probe is the step-scan
# recon's own (OPR mode 0 = the mean probe, all incoherent modes) and is held fixed. Nothing
# else from the step-scan recon enters a frame's fit; its scan positions only place the
# frames on the canvas.
#
# 8084 frames one after the other would take days, so frames are fitted in batches on the
# GPU: the object parameter is (B, n, n) and the loss is summed over frames, so every frame
# only sees its own gradient. Adam and ReduceLROnPlateau are re-implemented per frame
# (reconstruct_batch), so each frame follows the same trajectory as a sequential
# torch.optim.Adam + ReduceLROnPlateau run of the timeseries script.
#
# Stitching: a single-frame solution is defined only up to a global phase, so the phase
# offset of every frame is fitted against all the others (a greedy pass in scan order, then
# leave-one-out passes), and the frames are combined with the probe intensity as weight,
#     O(r) = sum_b w(r - r_b) o_b(r - r_b) exp(-i phi_b) / sum_b w(r - r_b),
# on the step-scan object's own grid and position convention (pty-chi's place_patches_*), so
# the two images can be compared pixel by pixel.
#
# Frames vs positions: the raw Eiger files hold 81 frames per line (8100 in all), the
# step-scan recon 8084 positions. The beamline's pear dropped the first one or two frames of
# lines 48-59 (those lines start at the 2nd or 3rd x setpoint). Which raw frames go with
# which positions is decided from the data (match_frames_to_positions), not assumed.

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # This makes GPU N appear as GPU 0

import logging
import math
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401 -- registers the LZ4 filter the raw Eiger frames are written with
import numpy as np
import tifffile
import torch
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from tqdm.auto import tqdm

from ptychi.image_proc import (
    extract_patches_fourier_shift,
    extract_patches_integer,
    place_patches_fourier_shift,
    place_patches_integer,
)
from ptychi.utils import get_default_complex_dtype

from utils import (
    collect_rpi_params,
    fourier_ring_correlation,
    fourier_upsample_object,
    frc_half_bit_threshold,
    gray_uint16,
    make_rpi_recon_dir_name,
    object_position_origin,
    plot_frc,
    probe_fourier_radius,
    remove_phase_ramp,
    rescale_probe_to_counts,
    save_initial_conditions,
    scan_bbox_slice,
    simulate_rpi_diffraction,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


#%% ---------------------------------------------------------------- paths

scan = "S0020"
scan_num = 20
instrument = "bnp"
data_root = Path("/net/micdata/data1/bnp/2026-3/Sandberg2")
# data_root = Path(r"\\micdata\data1\bnp\2026-3\Sandberg2")   # Windows: needs hdf5plugin in the venv
raw_scan_dir = data_root / "ptycho" / f"scan_{scan_num:04d}"

# Step-scan Pty-Chi reconstruction of the same data: the source of the probe (OPR mode 0
# only), of the scan positions the frames are stitched at, and of the object compared against.
init_recon_file = (
    data_root / "ptychi_recons" / scan
    / "Ndp64_LSQML_c2500_m0.5_gaussian_p10_cp_mm_opr3_ic_pc0_f_ul2" / "recon_Niter2000.h5"
)

out_dir = data_root / "ptychi_recons"
recon_dir_suffix = "_stitch_nobl"         # appended to the folder name, e.g. "_v2"

# Scan lines to reconstruct now (indices into the recon's 100 lines); None = all of them.
# Frames already in rpi_frames.h5 are kept, so a test on a few lines carries over into the
# full run. range(50, 53) includes a short (79-point) line.
frame_subset_lines = None
frames_per_batch = 2048     # frames fitted at once on the GPU (~1.3 GB per 1000 frames)
reuse_saved_frames = True   # skip frames already in rpi_frames.h5


#%% ---------------------------------------------------------------- geometry & knobs

# From the step-scan recon's pear_params.json.
energy_kev = 10.0
wavelength_m = 1.23984193e-9 / energy_kev
det_dist_m = 2.1
det_pixel_m = 75e-6                  # Eiger
n_dp = 64                            # detector crop
cen_yx = (819, 526)                  # (diff_pattern_center_y, diff_pattern_center_x)
min_frames_per_file = 5              # pear skips files with fewer frames (000000 holds 1)
# pear zeroes counts above this (the Eiger's module gaps read 2**32 - 1); here those pixels
# are masked out of the loss instead of being fitted as real zeros.
bad_pixel_counts = 1e7

pixel_size_m = wavelength_m * det_dist_m / (n_dp * det_pixel_m)

n_probe_modes = 8       # None = every incoherent mode of the recon's probe
n_opr_modes = 1          # OPR dropped: every frame gets OPR mode 0, the mean probe
# Probe power:
#   "recon"     as stored. Pty-Chi's far field is the same unnormalized fft2 as
#               simulate_rpi_diffraction, so the step-scan probe is already in detector counts.
#   "global"    one scale for all frames, matched to the mean pattern (assumes mean |O|^2 = 1).
#   "per_frame" each frame matched to its own counts, as in the timeseries script. This
#               flattens absorption contrast between frames.
probe_intensity = "recon"

# --- band limit -------------------------------------------------------------
# R = ko/kp against the probe's own Fourier support (see the timeseries script). Here
# kp ~ 25 px, so R = 0.5 gives a 24 px object at ~145 nm pitch.
rpi_resolution_ratio = 0.5
rpi_kp_quantile = 0.98           # fraction of probe far-field power used to define kp

# --- optimizer --------------------------------------------------------------
rpi_optimizer_cls = torch.optim.Adam   # what reconstruct_batch reproduces, per frame
num_epochs = 3000                # max optimizer iterations per frame
rpi_lr = 0.004                    # Adam step on an object of magnitude ~1
rpi_lr_decay_factor = 0.5
rpi_lr_decay_patience = 100       # if loss doesn't improve for this many epochs, decay lr*0.5
# torch's ReduceLROnPlateau skips a decay smaller than its eps = 1e-8, so from 0.005 the lr
# never drops below ~2e-8: the timeseries script's 1e-10 never fires there and every frame
# runs all num_epochs. 1e-7 stops a frame after 16 decays.
rpi_min_lr = 1e-7
rpi_loss_floor = 1e-20            # stop when loss falls below this
rpi_object_init = "unit"          # "unit" (1 + noise, a transmission object) or "random" (paper)
rpi_init_sigma = 0.1              # init noise std
rpi_background_counts = 0.0       # known detector background (Eq. 2's B_ij), if any
# rpi_diffraction_loss differentiates sqrt(pred): a float32 pixel of pred that underflows to
# 0 where the data has counts gives a -inf gradient and a NaN object one step later.
rpi_intensity_floor = 1e-6        # counts
rpi_probe_start = None            # probe held fixed (released, it fits noise -- timeseries notes)
rpi_relaxation_freq = None        # fixed band limit
compact_fraction = 0.5            # drop finished frames from the GPU batch once this few are left

# --- stitching --------------------------------------------------------------
stitch_illum_threshold = 0.10   # frame weight = probe intensity, zeroed below this fraction of peak
stitch_min_weight = 0.10        # canvas pixels with less total weight (1 = one frame's peak) are left 0
stitch_phase_passes = 5         # leave-one-out phase-offset passes after the greedy one
stitch_fit_ramp = False         # also fit a linear phase ramp per frame (else the offset only)
match_offset_margin = 1         # control: score the frame/position mapping shifted by this much

random_seed = 123

print(f"pixel size = {pixel_size_m * 1e9:.3f} nm, FOV = {n_dp * pixel_size_m * 1e6:.2f} um")


#%% ---------------------------------------------------------------- step-scan recon: probe, positions, object

with h5py.File(init_recon_file, "r") as f:
    print(f"keys in {init_recon_file.name}: {list(f.keys())}")
    probe_recon = np.asarray(f["probe"][()]).view(np.complex64)
    positions_all = np.asarray(f["positions_px"][()], dtype=np.float64)
    init_positions_all = np.asarray(f["init_positions_px"][()], dtype=np.float64)
    step_object = np.asarray(f["object"][()]).view(np.complex64)
    recon_pixel_size_m = float(f["obj_pixel_size_m"][()])

# The frames are placed with the recon's positions in the recon's pixels, so both grids must
# be the same.
assert abs(recon_pixel_size_m / pixel_size_m - 1) < 1e-4, (
    f"recon pixel {recon_pixel_size_m * 1e9:.4f} nm != {pixel_size_m * 1e9:.4f} nm from the geometry"
)
if step_object.ndim == 3:
    assert step_object.shape[0] == 1, f"multislice step-scan object {step_object.shape}"
    step_object = step_object[0]
n_pos = len(positions_all)

# (n_opr, n_modes, h, w) -> OPR mode 0, the first n_probe_modes incoherent modes.
probe_recon = probe_recon.reshape((-1,) + probe_recon.shape[-3:])
assert probe_recon.shape[-1] == n_dp, f"recon probe is {probe_recon.shape[-1]} px, n_dp = {n_dp}"
if n_probe_modes is None:
    n_probe_modes = probe_recon.shape[1]
probe = torch.as_tensor(np.ascontiguousarray(probe_recon[:n_opr_modes, :n_probe_modes]),
                        dtype=get_default_complex_dtype())

mode_power = (probe[0].abs() ** 2).sum(dim=(-2, -1))
mode_power = (mode_power / mode_power.sum()).numpy()
print(f"step-scan object {step_object.shape}, {n_pos} positions; probe {tuple(probe.shape)} "
      f"(OPR mode 0 of {probe_recon.shape[0]})")
print(f"  incoherent mode power fractions: {np.round(mode_power, 4)}")

fig, axes = plt.subplots(1, probe.shape[1], figsize=(2.2 * probe.shape[1], 2.4))
for i, ax in enumerate(np.atleast_1d(axes)):
    ax.imshow(np.abs(probe[0, i].numpy()), cmap="gray")
    ax.set_title(f"mode {i}\n{mode_power[i] * 100:.1f}%", fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.show()


#%% ---------------------------------------------------------------- raw frames (pear's load_data_bnp)

def load_raw_lines():
    """pear's load_data_bnp, file by file: crop every raw frame to n_dp x n_dp around cen_yx,
    skipping files with fewer than min_frames_per_file frames, as pear does. Returns the
    cropped frames of all kept files (concatenated, float32), the number of frames per kept
    file, the kept file names, and the detector mask (False where any frame reads
    >= bad_pixel_counts: module gaps and hot pixels)."""
    files = sorted(raw_scan_dir.glob(f"bnp_fly{scan_num:04d}_*.h5"))
    assert files, f"no raw files in {raw_scan_dir}"
    r0, c0 = cen_yx[0] - n_dp // 2, cen_yx[1] - n_dp // 2
    frames, line_len, names = [], [], []
    bad = np.zeros((n_dp, n_dp), dtype=bool)
    for fn in tqdm(files, desc="raw files"):
        with h5py.File(fn, "r") as f:
            ds = f["/entry/data/data"]
            if ds.shape[0] < min_frames_per_file:
                print(f"  {fn.name}: {ds.shape[0]} frame(s), skipped (as pear does)")
                continue
            crop = ds[:, r0 : r0 + n_dp, c0 : c0 + n_dp]
        hot = crop >= bad_pixel_counts
        bad |= hot.any(axis=0)
        crop = crop.astype(np.float32)
        crop[hot] = 0
        frames.append(crop)
        line_len.append(len(crop))
        names.append(fn.name)
    return np.concatenate(frames), np.asarray(line_len), names, ~bad


# The crop does not depend on any RPI knob, so it is cached once per scan and crop.
dp_cache_file = out_dir / scan / f"dp_cache_Ndp{n_dp}_y{cen_yx[0]}_x{cen_yx[1]}.h5"
if dp_cache_file.exists():
    with h5py.File(dp_cache_file, "r") as f:
        raw_dp = f["dp"][()]
        raw_line_len = f["line_len"][()]
        raw_names = [s.decode() for s in f["file_names"][()]]
        det_mask = f["det_mask"][()]
    print(f"cropped raw frames loaded from {dp_cache_file}")
else:
    t0 = time.time()
    raw_dp, raw_line_len, raw_names, det_mask = load_raw_lines()
    dp_cache_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dp_cache_file, "w") as f:
        f.create_dataset("dp", data=raw_dp, compression="gzip", compression_opts=4)
        f.create_dataset("line_len", data=raw_line_len)
        f.create_dataset("file_names", data=np.array(raw_names, dtype="S"))
        f.create_dataset("det_mask", data=det_mask)
        f.attrs.update({"raw_scan_dir": str(raw_scan_dir), "cen_yx": cen_yx, "n_dp": n_dp})
    print(f"read {len(raw_names)} raw files in {time.time() - t0:.0f} s -> {dp_cache_file}")
print(f"raw frames {raw_dp.shape} in {len(raw_line_len)} lines "
      f"({np.unique(raw_line_len)} frames per line); masked detector pixels: "
      f"{(~det_mask).sum()} of {det_mask.size}")


#%% ---------------------------------------------------------------- match raw frames to the recon's positions

def split_scan_lines(pos_px):
    """Position indices of each fast-axis line, split where x jumps back by more than half
    the scan width."""
    x = pos_px[:, 1]
    starts = np.flatnonzero(np.diff(x) < -0.5 * (x.max() - x.min())) + 1
    return np.split(np.arange(len(x)), starts)


def _identity_upsample(obj, n_full):
    return obj                       # an object already on the detector grid


def model_patterns(obj, pos_tl, probe_modes, batch=1024):
    """The step-scan model's pattern at each position: recon object x recon probe, far field."""
    obj_t = torch.as_tensor(obj, device=torch_device)
    probe_t = probe_modes.to(torch_device)
    out = []
    with torch.no_grad():
        for i in range(0, len(pos_tl), batch):
            pos = torch.as_tensor(pos_tl[i : i + batch], dtype=torch.float32, device=torch_device)
            patches = extract_patches_fourier_shift(obj_t, pos, (n_dp, n_dp))
            out.append(simulate_rpi_diffraction(patches, probe_t, n_dp, 0.0,
                                                upsample=_identity_upsample).cpu())
    return torch.cat(out)


def _unit_rows(a):
    """Rows minus their mean, scaled to unit norm, so a row-by-row dot is a Pearson r."""
    a = a - a.mean(dim=1, keepdim=True)
    return a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)


def match_frames_to_positions(raw, line_len, pos_lines, model, valid):
    """For every scan line, the contiguous run of raw frames that best matches the step-scan
    model at that line's positions: mean Pearson r between sqrt(measured) and sqrt(model)
    over valid pixels, maximized over the run's offset in the file. Also scores the mapping
    shifted by +-match_offset_margin frames as a control. Returns the raw frame index for
    every position and one (line, n_raw, n_pos, offset, score, control) row per line."""
    keep = torch.as_tensor(valid.ravel())
    raw_starts = np.r_[0, np.cumsum(line_len)[:-1]]
    chosen = np.empty(sum(len(p) for p in pos_lines), dtype=np.int64)
    rows = []
    for line, idx in enumerate(pos_lines):
        n_raw, n_line = int(line_len[line]), len(idx)
        a = torch.as_tensor(raw[raw_starts[line] : raw_starts[line] + n_raw]).reshape(n_raw, -1)
        b = model[idx].reshape(n_line, -1)
        corr = _unit_rows(a[:, keep].sqrt()) @ _unit_rows(b[:, keep].sqrt()).T   # (n_raw, n_line)

        def score(offset):
            j = np.arange(n_line)
            ok = (offset + j >= 0) & (offset + j < n_raw)
            return float(corr[offset + j[ok], j[ok]].mean()) if ok.any() else np.nan

        scores = [score(o) for o in range(n_raw - n_line + 1)]
        best = int(np.argmax(scores))
        control = np.nanmax([score(best - match_offset_margin), score(best + match_offset_margin)])
        chosen[idx] = raw_starts[line] + best + np.arange(n_line)
        rows.append((line, n_raw, n_line, best, scores[best], control))
    return chosen, rows


torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pos_lines = split_scan_lines(init_positions_all)
assert len(pos_lines) == len(raw_line_len), (
    f"{len(pos_lines)} scan lines in the recon, {len(raw_line_len)} raw files"
)
assert all(len(p) <= n for p, n in zip(pos_lines, raw_line_len)), "a line has more positions than frames"

step_origin = np.array(object_position_origin(step_object.shape))
model_dp = model_patterns(step_object, positions_all + step_origin, probe[0])
raw_frame_of_pos, match_rows = match_frames_to_positions(raw_dp, raw_line_len, pos_lines,
                                                         model_dp, det_mask)

print("frame/position match, lines whose positions do not fill their file:")
print("  line  frames  positions  offset  r(best)  r(offset +-1)")
for line, n_raw, n_line, best, sc, ctrl in match_rows:
    if n_line < n_raw:
        print(f"  {line:4d}  {n_raw:6d}  {n_line:9d}  {best:6d}  {sc:7.4f}  {ctrl:9.4f}")
full = np.array([(sc, ctrl) for _, n_raw, n_line, _, sc, ctrl in match_rows if n_line == n_raw])
if len(full):
    print(f"  full lines ({len(full)}): median r {np.median(full[:, 0]):.4f}, "
          f"median r of the +-1 control {np.median(full[:, 1]):.4f}")
not_leading = [r[0] for r in match_rows if r[3] != r[1] - r[2]]
if not_leading:
    print(f"  WARNING: lines {not_leading} keep frames other than the last n -- check the table")
weak = [r[0] for r in match_rows if not r[4] > r[5]]
if weak:
    print(f"  WARNING: lines {weak} match no better than the shifted control")

patterns_all = raw_dp[raw_frame_of_pos]                    # (n_pos, n_dp, n_dp), recon order
line_of_raw = np.repeat(np.arange(len(raw_line_len)), raw_line_len)
frame_in_line = np.arange(len(raw_dp)) - np.repeat(np.r_[0, np.cumsum(raw_line_len)[:-1]], raw_line_len)
frame_map = np.stack([line_of_raw[raw_frame_of_pos], frame_in_line[raw_frame_of_pos]], axis=-1)

if frame_subset_lines is None:
    frame_indices = np.arange(n_pos)
else:
    frame_indices = np.sort(np.concatenate([pos_lines[i] for i in frame_subset_lines]))
# The folder is named for the whole scan, so a run on a subset of lines fills the same
# rpi_frames.h5 as the full run; only the stitched outputs are tagged with the subset.
frame_index = f"0-{n_pos - 1}"
run_tag = "" if frame_subset_lines is None else \
    f"_lines{min(frame_subset_lines)}-{max(frame_subset_lines)}"

counts_all = (patterns_all * det_mask).sum(axis=(-2, -1))
print(f"reconstructing {len(frame_indices)} of {n_pos} frames; counts per frame (valid "
      f"pixels): min {counts_all.min():.3e}, median {np.median(counts_all):.3e}, "
      f"max {counts_all.max():.3e}")


#%% ---------------------------------------------------------------- RPI setup

mask = torch.as_tensor(det_mask.astype(np.float32), device=torch_device)
probe_base = probe[0].to(torch_device)

# Band limit, defined against the probe's numerical aperture.
kp = probe_fourier_radius(probe_base, rpi_kp_quantile)
# Even, so the zero-padding in fourier_upsample_object stays symmetric.
n_obj_lowres = int(np.clip(2 * int(round(rpi_resolution_ratio * kp)), 2, n_dp))
achieved_R = (n_obj_lowres / 2) / kp
object_pixel_size_m = pixel_size_m * n_dp / n_obj_lowres
print(f"RPI: kp = {kp} px (detector half-width {n_dp // 2}) -> object {n_obj_lowres}x{n_obj_lowres}, "
      f"R = {achieved_R:.2f}, pixel size {object_pixel_size_m * 1e9:.1f} nm, device {torch_device}")

# Probe power (see probe_intensity). frame_scale multiplies each frame's predicted intensity.
mean_pattern = torch.as_tensor(patterns_all.mean(axis=0), device=torch_device)
probe_global = rescale_probe_to_counts(probe_base, mean_pattern, mask)
global_vs_recon = float((probe_global.abs() ** 2).sum() / (probe_base.abs() ** 2).sum())
print(f"  probe power matched to the mean pattern would be {global_vs_recon:.3f} x the recon's")
frame_scale = np.ones(n_pos, dtype=np.float32)
if probe_intensity == "recon":
    probe_fit = probe_base
elif probe_intensity in ("global", "per_frame"):
    probe_fit = probe_global
    if probe_intensity == "per_frame":
        frame_scale = (counts_all / counts_all.mean()).astype(np.float32)
else:
    raise ValueError(f"unknown probe_intensity {probe_intensity!r}")
# Poisson shot-noise floor of the loss: Var(sqrt(I)) ~ 1/4 per valid pixel. A converged
# frame should land NEAR this, not far below it -- below means it is fitting noise.
noise_floor_all = (det_mask.sum() / 4) / counts_all

recon_dir = out_dir / scan / make_rpi_recon_dir_name(
    f"_pI{probe_intensity}{recon_dir_suffix}", optimizer_name=rpi_optimizer_cls.__name__
)
save_initial_conditions(recon_dir, params=collect_rpi_params(), patterns=patterns_all,
                        probe=probe, positions_px=positions_all, params_filename="rpi_params.json")

# Frame weight for stitching: the probe intensity, on the connected region where it exceeds
# stitch_illum_threshold, holes filled. The bare threshold also keeps isolated pixels near
# the window edge, where the object is unconstrained; they stamp one dark dot per frame
# into the stitched image. The holes (the dim centre of this defocused probe, >= 3% of peak)
# are kept, with their low weight.
illumination = (probe_base.abs() ** 2).sum(0)
illumination = (illumination / illumination.max()).cpu().numpy()
labels, n_labels = ndimage.label(illumination > stitch_illum_threshold)
support = labels == 1 + np.argmax(ndimage.sum(np.ones_like(labels), labels, range(1, n_labels + 1)))
support = ndimage.binary_fill_holes(support)
weight_np = np.where(support, illumination, 0.0).astype(np.float32)
print(f"  illuminated area (> {stitch_illum_threshold:g} of peak): {(weight_np > 0).sum()} px "
      f"= {2 * np.sqrt((weight_np > 0).sum() / np.pi) * pixel_size_m * 1e6:.2f} um equivalent diameter")


#%% ---------------------------------------------------------------- batched single-frame RPI

def rpi_loss_per_frame(pred, measured, mask):
    """utils.rpi_diffraction_loss for a batch: one normalized amplitude MSE per frame."""
    resid = (pred.sqrt() - measured.sqrt()) ** 2
    return (resid * mask).sum(dim=(-2, -1)) / (measured * mask).sum(dim=(-2, -1))


def _initial_object(n_frames):
    """The timeseries script's init, the same for every frame (same seed), so the frames
    differ only through their data."""
    torch.manual_seed(random_seed)
    noise = torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device) \
        + 1j * torch.randn(n_obj_lowres, n_obj_lowres, dtype=torch.float32, device=torch_device)
    if rpi_object_init == "random":                # the paper's init (its objects were random)
        obj = rpi_init_sigma * noise
    else:                                          # a transmission object sits near 1
        obj = torch.ones_like(noise) + rpi_init_sigma * noise
    return obj.to(get_default_complex_dtype()).expand(n_frames, -1, -1).clone()


def reconstruct_batch(measured, scale, floor, desc=""):
    """Fit every frame of `measured` (B, n_dp, n_dp) on its own, all at once.

    Each frame gets its own Adam state, learning rate and ReduceLROnPlateau counters
    (torch defaults: betas 0.9/0.999, eps 1e-8; plateau threshold 1e-4 relative, eps 1e-8),
    so its trajectory is the one a sequential torch.optim.Adam + ReduceLROnPlateau run would
    take. A frame stops when its lr falls below rpi_min_lr or its loss below rpi_loss_floor;
    a frame whose loss or gradient goes non-finite stops before that step and keeps its last
    finite object (flagged). Finished frames leave the GPU batch once only compact_fraction
    of it is still running. `scale` (B,) multiplies each frame's predicted intensity, and
    `floor` (B,) is its Poisson noise floor (for progress only).

    Returns numpy arrays: obj_lowres (B, n, n), final_loss, n_epochs, nonfinite, and trace,
    the (epoch, median loss / floor, frames still running) every 20 epochs."""
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    plateau_threshold, plateau_eps = 1e-4, 1e-8
    n_frames = measured.shape[0]

    obj = _initial_object(n_frames)
    exp_avg = torch.zeros_like(torch.view_as_real(obj))
    exp_avg_sq = torch.zeros_like(exp_avg)
    lr = torch.full((n_frames,), rpi_lr, device=torch_device)
    best = torch.full((n_frames,), float("inf"), device=torch_device)
    n_bad = torch.zeros(n_frames, dtype=torch.long, device=torch_device)
    last_loss = torch.full((n_frames,), float("nan"), device=torch_device)
    rows = torch.arange(n_frames, device=torch_device)   # batch index of each working row
    live = torch.ones(n_frames, dtype=torch.bool, device=torch_device)

    out_obj = torch.empty_like(obj)
    out_loss = torch.full((n_frames,), float("nan"), device=torch_device)
    out_epochs = torch.zeros(n_frames, dtype=torch.long, device=torch_device)
    out_nonfinite = torch.zeros(n_frames, dtype=torch.bool, device=torch_device)
    trace = []

    def retire(sel, n_epochs_run, nonfinite=False):
        r = rows[sel]
        out_obj[r] = obj[sel]
        out_loss[r] = last_loss[sel]
        out_epochs[r] = n_epochs_run
        out_nonfinite[r] = nonfinite

    bar = tqdm(range(num_epochs), desc=desc, leave=False)
    for epoch in bar:
        n_live = int(live.sum())
        if n_live == 0:
            break
        if n_live <= compact_fraction * len(live):
            (obj, exp_avg, exp_avg_sq, lr, best, n_bad, last_loss, rows, measured, scale,
             floor) = (t[live] for t in (obj, exp_avg, exp_avg_sq, lr, best, n_bad, last_loss,
                                         rows, measured, scale, floor))
            live = live[live]

        obj.requires_grad_(True)
        pred = simulate_rpi_diffraction(obj, probe_fit, n_dp, rpi_background_counts) * scale[:, None, None]
        loss = rpi_loss_per_frame(pred.clamp_min(rpi_intensity_floor), measured, mask)
        grad, = torch.autograd.grad(loss.sum(), obj)
        obj = obj.detach()
        loss = loss.detach()

        with torch.no_grad():
            g = torch.view_as_real(grad)
            # Checked before the step: a finite loss can still have an infinite gradient,
            # and stepping on it would leave the frame NaN.
            broken = live & ~(torch.isfinite(loss) & torch.isfinite(g).flatten(1).all(dim=1))
            if broken.any():
                retire(broken, epoch, nonfinite=True)
                live = live & ~broken

            # Adam, as torch.optim.Adam does it on view_as_real of a complex parameter.
            step = live[:, None, None, None]
            exp_avg = torch.where(step, torch.lerp(exp_avg, g, 1 - beta1), exp_avg)
            exp_avg_sq = torch.where(step, exp_avg_sq * beta2 + (1 - beta2) * g * g, exp_avg_sq)
            t = epoch + 1                  # every running frame has stepped every epoch
            denom = exp_avg_sq.sqrt() / math.sqrt(1 - beta2 ** t) + adam_eps
            update = (lr / (1 - beta1 ** t))[:, None, None, None] * exp_avg / denom
            obj_real = torch.view_as_real(obj)
            obj_real -= torch.where(step, update, torch.zeros_like(update))

            # ReduceLROnPlateau(mode="min", threshold_mode="rel"), one per frame.
            last_loss = torch.where(live, loss, last_loss)
            better = loss < best * (1 - plateau_threshold)
            best = torch.where(live & better, loss, best)
            n_bad = torch.where(live, torch.where(better, 0, n_bad + 1), n_bad)
            decay = live & (n_bad > rpi_lr_decay_patience)
            new_lr = lr * rpi_lr_decay_factor
            lr = torch.where(decay & (lr - new_lr > plateau_eps), new_lr, lr)
            n_bad = torch.where(decay, 0, n_bad)

            finished = live & ((loss < rpi_loss_floor) | (lr < rpi_min_lr))
            if finished.any():
                retire(finished, epoch + 1)
                live = live & ~finished

        if epoch % 20 == 0:
            ratio = float((loss / floor)[live].median()) if live.any() else float("nan")
            trace.append((epoch, ratio, int(live.sum())))
            bar.set_postfix(running=trace[-1][2], loss_over_floor=f"{ratio:.3f}")
    bar.close()
    if live.any():
        retire(live, num_epochs)

    return {
        "obj_lowres": out_obj.cpu().numpy().astype(np.complex64),
        "final_loss": out_loss.cpu().numpy(),
        "n_epochs": out_epochs.cpu().numpy(),
        "nonfinite": out_nonfinite.cpu().numpy(),
        "trace": np.asarray(trace, dtype=np.float64),
    }


#%% ---------------------------------------------------------------- run every frame

# One file for the whole scan, written after every batch, so a crash costs at most the
# batch in progress. The folder name encodes most knobs; the ones it does not are stored as
# attrs and checked, so a changed setup never silently reuses stale frames.
frames_file = recon_dir / "rpi_frames.h5"
frames_attrs = {
    "n_obj_lowres": n_obj_lowres,
    "probe_intensity": probe_intensity,
    "num_epochs": num_epochs,
    "rpi_min_lr": rpi_min_lr,
    "random_seed": random_seed,
    "init_recon_file": str(init_recon_file),
}
with h5py.File(frames_file, "a") as f:
    if "done" in f and reuse_saved_frames:
        stale = {k: (f.attrs.get(k), v) for k, v in frames_attrs.items() if f.attrs.get(k) != v}
        if stale:
            raise RuntimeError(f"{frames_file} was written with other settings {stale}; "
                               f"set reuse_saved_frames = False or change recon_dir_suffix")
    else:
        for key in list(f.keys()):
            del f[key]
        f.create_dataset("object_lowres", shape=(n_pos, n_obj_lowres, n_obj_lowres), dtype=np.complex64)
        f.create_dataset("final_loss", data=np.full(n_pos, np.nan))
        f.create_dataset("n_epochs", data=np.zeros(n_pos, dtype=np.int64))
        f.create_dataset("nonfinite", data=np.zeros(n_pos, dtype=bool))
        f.create_dataset("done", data=np.zeros(n_pos, dtype=bool))
        f.create_dataset("noise_floor", data=noise_floor_all)
        f.create_dataset("counts", data=counts_all)
        f.create_dataset("raw_frame_of_pos", data=frame_map)
        f.attrs.update(frames_attrs)
    done = f["done"][()]

todo = frame_indices[~done[frame_indices]]
print(f"{len(frame_indices) - len(todo)} of {len(frame_indices)} frames already in {frames_file.name}; "
      f"fitting {len(todo)} in batches of {frames_per_batch}")
frame_scale_t = torch.as_tensor(frame_scale, device=torch_device)
noise_floor_t = torch.as_tensor(noise_floor_all, dtype=torch.float32, device=torch_device)
traces = []
t_start = time.time()
for b0 in range(0, len(todo), frames_per_batch):
    idx = todo[b0 : b0 + frames_per_batch]
    t0 = time.time()
    res = reconstruct_batch(
        torch.as_tensor(patterns_all[idx], device=torch_device), frame_scale_t[idx],
        noise_floor_t[idx],
        desc=f"frames {idx[0]}-{idx[-1]} ({b0 // frames_per_batch + 1}/"
             f"{-(-len(todo) // frames_per_batch)})",
    )
    with h5py.File(frames_file, "a") as f:
        f["object_lowres"][idx] = res["obj_lowres"]
        f["final_loss"][idx] = res["final_loss"]
        f["n_epochs"][idx] = res["n_epochs"]
        f["nonfinite"][idx] = res["nonfinite"]
        f["done"][idx] = True
    traces.append(res["trace"])
    ratio = res["final_loss"] / noise_floor_all[idx]
    print(f"  frames {idx[0]}-{idx[-1]}: {time.time() - t0:.0f} s, epochs median "
          f"{np.median(res['n_epochs']):.0f} (max {res['n_epochs'].max()}), loss/floor median "
          f"{np.nanmedian(ratio):.2f}, non-finite {res['nonfinite'].sum()}")
if len(todo):
    print(f"{len(todo)} frames in {(time.time() - t_start) / 60:.1f} min -> {frames_file}")

with h5py.File(frames_file, "r") as f:
    obj_lowres_sel = f["object_lowres"][frame_indices]
    final_loss = f["final_loss"][frame_indices]
    n_epochs_sel = f["n_epochs"][frame_indices]
    nonfinite = f["nonfinite"][frame_indices]
loss_ratio = final_loss / noise_floor_all[frame_indices]
print(f"final loss / Poisson floor: median {np.nanmedian(loss_ratio):.2f}, "
      f"5-95% {np.nanpercentile(loss_ratio, 5):.2f}-{np.nanpercentile(loss_ratio, 95):.2f}; "
      f"non-finite frames: {nonfinite.sum()}")
n_overfit = int((loss_ratio < 0.7).sum())
if n_overfit:
    print(f"  NOTE: {n_overfit} frames end well below their Poisson floor (< 0.7 x) -- the fit "
          f"is absorbing shot noise. Lower rpi_resolution_ratio.")

if traces:
    fig, ax = plt.subplots(figsize=(6, 4))
    for tr in traces:
        ax.semilogy(tr[:, 0], tr[:, 1], lw=0.8)
    ax.axhline(1, color="0.5", ls="--", lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("median loss / Poisson floor (running frames)")
    ax.set_title(f"{scan}: one curve per batch")
    plt.tight_layout()
    fig.savefig(recon_dir / f"loss_trace{run_tag}.png", dpi=120, bbox_inches="tight")
    plt.show()


#%% ---------------------------------------------------------------- stitch

n_sel = len(frame_indices)
canvas_shape = step_object.shape
pos_tl = positions_all[frame_indices] + step_origin    # patch centres, top-left origin (pty-chi)
pos_tl_t = torch.as_tensor(pos_tl, dtype=torch.float32, device=torch_device)
w_t = torch.as_tensor(weight_np, device=torch_device)
cdtype = get_default_complex_dtype()

with torch.no_grad():
    obj_lowres_t = torch.as_tensor(obj_lowres_sel, device=torch_device)
    frames_full = torch.cat([fourier_upsample_object(obj_lowres_t[i : i + 2048], n_dp)
                             for i in range(0, n_sel, 2048)])          # (n_sel, n_dp, n_dp)

# (a) Greedy pass in scan order: each frame's phase offset against the frames before it
# (integer placement, the same rounding as place_patches_integer).
frames_np = frames_full.cpu().numpy()
top = np.round(pos_tl - (n_dp - 1) / 2).astype(int)
assert (top >= 0).all() and (top + n_dp <= np.array(canvas_shape)).all(), \
    "a frame falls off the step-scan object's canvas"
num_np = np.zeros(canvas_shape, dtype=np.complex128)
phase0 = np.zeros(n_sel)
for b in range(n_sel):
    win = (slice(top[b, 0], top[b, 0] + n_dp), slice(top[b, 1], top[b, 1] + n_dp))
    c = np.vdot(num_np[win], weight_np * frames_np[b])
    phase0[b] = np.angle(c) if abs(c) > 0 else 0.0
    num_np[win] += weight_np * frames_np[b] * np.exp(-1j * phase0[b])

# (b) Leave-one-out passes: each frame against all the OTHER frames on its window (its own
# noise would otherwise pull it toward its current phase), optionally with a linear ramp.
yy = (torch.arange(n_dp, device=torch_device) - (n_dp - 1) / 2)[:, None].expand(n_dp, n_dp)
xx = (torch.arange(n_dp, device=torch_device) - (n_dp - 1) / 2)[None, :].expand(n_dp, n_dp)
phase = torch.as_tensor(phase0, dtype=torch.float32, device=torch_device)
ramp = torch.zeros((n_sel, 2), dtype=torch.float32, device=torch_device)   # cycles/px (y, x)


def _gauged():
    ph = phase[:, None, None] + 2 * np.pi * (ramp[:, 0, None, None] * yy + ramp[:, 1, None, None] * xx)
    return frames_full * torch.exp(-1j * ph)


with torch.no_grad():
    for it in range(stitch_phase_passes):
        contrib = w_t * _gauged()
        num = place_patches_integer(torch.zeros(canvas_shape, dtype=cdtype, device=torch_device),
                                    pos_tl_t, contrib)
        others = extract_patches_integer(num, pos_tl_t, (n_dp, n_dp)) - contrib
        cross = w_t * _gauged() * others.conj()                 # (n_sel, n_dp, n_dp)
        d_offset = torch.angle(cross.sum(dim=(-2, -1)))
        phase += d_offset
        if stitch_fit_ramp:
            # Weighted least squares of the residual phase map: a + 2 pi (gy y + gx x).
            resid = torch.angle(cross * torch.exp(-1j * d_offset)[:, None, None])
            wgt = cross.abs()
            basis = torch.stack([torch.ones_like(yy), 2 * np.pi * yy, 2 * np.pi * xx])   # (3, n, n)
            lhs = torch.einsum("bij,pij,qij->bpq", wgt, basis, basis)
            rhs = torch.einsum("bij,pij,bij->bp", wgt, basis, resid)
            sol = torch.linalg.solve(lhs + 1e-9 * torch.eye(3, device=torch_device), rhs)
            phase += sol[:, 0]
            ramp += sol[:, 1:]
        print(f"  phase pass {it + 1}/{stitch_phase_passes}: offset change rms "
              f"{float(d_offset.square().mean().sqrt()):.4f} rad"
              + (f", |ramp| median {float(ramp.norm(dim=1).median()):.2e} cyc/px"
                 if stitch_fit_ramp else ""))

    # (c) Final image with subpixel placement (Fourier shift), as the step-scan model does.
    contrib = w_t * _gauged()
    num = place_patches_fourier_shift(torch.zeros(canvas_shape, dtype=cdtype, device=torch_device),
                                      pos_tl_t, contrib, adjoint_mode=False)
    den = place_patches_fourier_shift(torch.zeros(canvas_shape, dtype=cdtype, device=torch_device),
                                      pos_tl_t, w_t.to(cdtype).expand(n_sel, -1, -1).contiguous(),
                                      adjoint_mode=False).real.clamp_min(0)
    covered = den > stitch_min_weight
    stitched = torch.where(covered, num / den.clamp_min(1e-12), torch.zeros_like(num))

    # Each frame against the step-scan object on the same window (weighted, means removed).
    step_t = torch.as_tensor(step_object, device=torch_device)
    step_crops = extract_patches_fourier_shift(step_t, pos_tl_t, (n_dp, n_dp))
    gauged = _gauged()
    wsum = w_t.sum()
    a = gauged - (w_t * gauged).sum(dim=(-2, -1), keepdim=True) / wsum
    s = step_crops - (w_t * step_crops).sum(dim=(-2, -1), keepdim=True) / wsum
    frame_corr = ((w_t * a * s.conj()).sum(dim=(-2, -1)).abs()
                  / ((w_t * a.abs() ** 2).sum(dim=(-2, -1)) * (w_t * s.abs() ** 2).sum(dim=(-2, -1))).sqrt())

stitched = stitched.cpu().numpy()
den_np = den.cpu().numpy()
covered_np = covered.cpu().numpy()
phase_np = phase.cpu().numpy()
ramp_np = ramp.cpu().numpy()
frame_corr = frame_corr.cpu().numpy()
print(f"stitched {n_sel} frames onto {canvas_shape}; covered {covered_np.mean() * 100:.1f}% of the canvas; "
      f"frame vs step-scan correlation: median {np.median(frame_corr):.3f}, "
      f"5% {np.percentile(frame_corr, 5):.3f}")


#%% ---------------------------------------------------------------- compare with the step-scan object

bbox = scan_bbox_slice(canvas_shape, positions_all[frame_indices])
st_crop = stitched[bbox]
ss_crop = step_object[bbox]
cov_crop = covered_np[bbox]
# One global phase between the two (the stitched image's gauge is arbitrary).
st_crop = st_crop * np.exp(1j * np.angle(np.vdot(st_crop[cov_crop], ss_crop[cov_crop])))

# Registration of the stitched image onto the step-scan object: ~0 px if the frames sit
# where the step-scan model puts them.
reg_shift, _, _ = phase_cross_correlation(ss_crop - ss_crop.mean(), st_crop - st_crop.mean(),
                                          upsample_factor=20, normalization=None)
print(f"stitched vs step-scan registration shift (row, col): {np.round(reg_shift, 2)} px")

phase_lim = np.percentile(np.angle(ss_crop), [1, 99])
mod_lim = np.percentile(np.abs(ss_crop), [1, 99])
tall = st_crop.shape[0] > st_crop.shape[1]
fig, axes = plt.subplots(2, 2, figsize=(10, 12) if tall else (14, 7))
panels = [
    (np.angle(st_crop), f"stitched single-frame RPI, phase ({n_sel} frames)", phase_lim),
    (np.angle(ss_crop), "step-scan LSQML, phase", phase_lim),
    (np.abs(st_crop), "stitched single-frame RPI, modulus", mod_lim),
    (np.abs(ss_crop), "step-scan LSQML, modulus", mod_lim),
]
for ax, (img, title, clim) in zip(axes.T.ravel() if tall else axes.ravel(), panels):
    im = ax.imshow(img, cmap="gray", vmin=clim[0], vmax=clim[1])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
fig.suptitle(f"{scan}: R = {achieved_R:.2f} ({object_pixel_size_m * 1e9:.0f} nm object pitch), "
             f"pixel {pixel_size_m * 1e9:.1f} nm")
plt.tight_layout()
fig.savefig(recon_dir / f"compare_stepscan{run_tag}.png", dpi=150, bbox_inches="tight")
plt.show()

# Per-frame diagnostics at the scan positions.
pos_um = positions_all[frame_indices] * pixel_size_m * 1e6
fig, axes = plt.subplots(1, 2, figsize=(12, 6) if tall else (12, 4))
for ax, (val, label, cmap) in zip(axes, [
    (loss_ratio, "final loss / Poisson floor", "viridis"),
    (frame_corr, "|corr| with the step-scan crop", "magma"),
]):
    sc = ax.scatter(pos_um[:, 1], pos_um[:, 0], c=val, s=6, cmap=cmap,
                    vmin=np.nanpercentile(val, 1), vmax=np.nanpercentile(val, 99))
    fig.colorbar(sc, ax=ax, label=label)
    ax.set_aspect("equal")
    ax.invert_yaxis()                # rows grow downward, as in the images
    ax.set_xlabel("x [um]")
    ax.set_ylabel("y [um]")
plt.tight_layout()
fig.savefig(recon_dir / f"loss_map{run_tag}.png", dpi=120, bbox_inches="tight")
plt.show()

# A few single frames against the step-scan object on the same window. The registration
# shift of each should be ~0 px.
lit = weight_np > 0
lit_rows, lit_cols = np.where(lit.any(axis=1))[0], np.where(lit.any(axis=0))[0]
lit_box = (slice(lit_rows[0], lit_rows[-1] + 1), slice(lit_cols[0], lit_cols[-1] + 1))
gauged_np = gauged.cpu().numpy()
step_crops_np = step_crops.cpu().numpy()
n_show = min(6, n_sel)
show = np.linspace(0, n_sel - 1, n_show).astype(int)
fig, axes = plt.subplots(2, n_show, figsize=(2.4 * n_show, 5.2), squeeze=False)
frame_shifts = []
for col, b in enumerate(show):
    one = gauged_np[b] * np.exp(1j * np.angle(np.vdot(gauged_np[b][lit], step_crops_np[b][lit])))
    sh, _, _ = phase_cross_correlation(step_crops_np[b][lit_box], one[lit_box],
                                       upsample_factor=20, normalization=None)
    frame_shifts.append(sh)
    for row, img in enumerate((one, step_crops_np[b])):
        ax = axes[row, col]
        ax.imshow(np.where(lit, np.angle(img), np.nan)[lit_box], cmap="gray",
                  vmin=phase_lim[0], vmax=phase_lim[1])
        ax.set_xticks([]), ax.set_yticks([])
    axes[0, col].set_title(f"frame {frame_indices[b]}\ncorr {frame_corr[b]:.2f}, "
                           f"shift {sh[0]:+.1f},{sh[1]:+.1f}", fontsize=7)
axes[0, 0].set_ylabel("single-frame RPI")
axes[1, 0].set_ylabel("step-scan crop")
plt.tight_layout()
fig.savefig(recon_dir / f"frames_vs_stepscan{run_tag}.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"single frame vs step-scan crop shifts (row, col): {np.round(frame_shifts, 2).tolist()}")


#%% ---------------------------------------------------------------- FRC against the step-scan object

if min(st_crop.shape) >= 64 and cov_crop.all():
    st_d, _, _ = remove_phase_ramp(st_crop)
    ss_d, _, _ = remove_phase_ramp(ss_crop)
    freq, frc, n_ring = fourier_ring_correlation(np.angle(st_d), np.angle(ss_d), pixel_size_m)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_frc(freq, frc, threshold=frc_half_bit_threshold(n_ring),
             labels=["stitched RPI vs step-scan (phase)"], title=f"{scan} phase FRC", ax=ax,
             resolution_in_label=True)
    plt.tight_layout()
    fig.savefig(recon_dir / f"frc_stitched_vs_stepscan{run_tag}.png", dpi=120, bbox_inches="tight")
    plt.show()
else:
    print("FRC skipped: the compared area is smaller than 64 px or not fully covered")


#%% ---------------------------------------------------------------- save

with h5py.File(recon_dir / f"rpi_stitched{run_tag}.h5", "w") as f:
    # Same layout as a Pty-Chi recon_Niter*.h5 where it overlaps, so the readers in this repo
    # (e.g. FRC_figs4paper.load_step_recon) open it as is.
    f.create_dataset("object", data=stitched[None].astype(np.complex64))
    f.create_dataset("weight", data=den_np.astype(np.float32))
    f.create_dataset("probe", data=probe.numpy().astype(np.complex64))
    f.create_dataset("positions_px", data=positions_all[frame_indices].astype(np.float32))
    f.create_dataset("obj_pixel_size_m", data=np.float64(pixel_size_m))
    f.create_dataset("frame_indices", data=frame_indices)
    f.create_dataset("raw_frame_of_pos", data=frame_map[frame_indices])
    f.create_dataset("phase_offset_rad", data=phase_np)
    f.create_dataset("ramp_cycles_per_px", data=ramp_np)
    f.create_dataset("final_loss", data=final_loss)
    f.create_dataset("noise_floor", data=noise_floor_all[frame_indices])
    f.create_dataset("n_epochs", data=n_epochs_sel)
    f.create_dataset("nonfinite", data=nonfinite)
    f.create_dataset("frame_corr_stepscan", data=frame_corr)
    # [[row_start, row_stop], [col_start, col_stop]] of the compared area on the canvas.
    f.create_dataset("scan_bbox", data=np.array([[s.start, s.stop] for s in bbox]))
    f.attrs.update({
        "scan": scan,
        "init_recon_file": str(init_recon_file),
        "wavelength_m": float(wavelength_m),
        "detector_distance_m": float(det_dist_m),
        "rpi_resolution_ratio": achieved_R,
        "probe_fourier_radius_px": kp,
        "n_obj_lowres": n_obj_lowres,
        "object_pixel_size_m": object_pixel_size_m,
        "probe_intensity": probe_intensity,
        "stitch_illum_threshold": stitch_illum_threshold,
        "stitch_min_weight": stitch_min_weight,
        "stitch_phase_passes": stitch_phase_passes,
        "stitch_fit_ramp": stitch_fit_ramp,
        "registration_shift_px": reg_shift,
    })
for name, img in (("stitched_phase", np.angle(st_crop)), ("stitched_mag", np.abs(st_crop))):
    tifffile.imwrite(recon_dir / f"{name}{run_tag}.tiff", gray_uint16(img))
print(f"results in {recon_dir}")
