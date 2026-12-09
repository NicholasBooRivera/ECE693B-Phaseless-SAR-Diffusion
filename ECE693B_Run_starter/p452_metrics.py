#!/usr/bin/env python3
"""
p452_metrics.py -- evaluation that can tell a useful reconstruction from a mean image.

Whole-image PSNR of one sample is dominated by the shared bright fan (the antenna footprint):
the average training image already scores ~18 dB. These metrics fix that:

  fan_mask()               pixels actually illuminated (ground range >= 3 ft, within +/-45 deg)
  psnr_masked(a, b, m)     PSNR inside a mask, in the to_model domain ([-1, 1])
  psnr_gain_over_floor()   PSNR minus the mean-image floor on the same scenes (report this!)
  sample_mean(samples)     average K diffusion samples (fair comparison against regression)
  target_contrast()        per-target contrast in a reconstruction, using the TRUE footprint
  detection_at_targets()   detected / missed / false alarms from a heatmap or image, by SCR bin

All inputs are 64x64 arrays on the training grid (rows = ground range, cols = cross-range).
Targets come from meta["targets"] (x, y in metres; length in column 7), SCR from meta["scr"].
"""
import numpy as np

FT = 0.3048


def _grid(n=64, scene_ft=20.0):
    w = scene_ft * FT
    dx = w / n
    return -w / 2 + dx / 2 + np.arange(n) * dx, dx / 2 + np.arange(n) * dx


def fan_mask(n=64, min_ft=3.0, half_angle_deg=45.0):
    xs, ys = _grid(n)
    X, Y = np.meshgrid(xs, ys)
    return (Y >= min_ft * FT) & (np.degrees(np.abs(np.arctan2(X, Y))) <= half_angle_deg)


def psnr_masked(pred, ref, mask=None, peak_to_peak=2.0):
    """PSNR of pred vs ref (both in [-1, 1]) over mask (default: fan_mask)."""
    pred, ref = np.squeeze(np.asarray(pred, float)), np.squeeze(np.asarray(ref, float))
    m = fan_mask(pred.shape[-1]) if mask is None else mask
    mse = np.mean((pred[..., m] - ref[..., m]) ** 2)
    return 10 * np.log10(peak_to_peak ** 2 / (mse + 1e-12))


def mean_image(dataset, n=500):
    """Average target image over (part of) a dataset: the 'ignore the input' baseline."""
    idx = np.linspace(0, len(dataset) - 1, min(n, len(dataset))).astype(int)
    acc = None
    for k in idx:
        item = dataset[k]
        y = item[1] if len(item) == 3 else item[0]
        acc = y.astype(float) if acc is None else acc + y
    return (acc / len(idx)).astype(np.float32)


def psnr_gain_over_floor(pred, ref, mean_img, mask=None):
    """PSNR(pred) - PSNR(mean image). > 0 means the model uses the input; report alongside raw PSNR."""
    return psnr_masked(pred, ref, mask) - psnr_masked(mean_img, ref, mask)


def sample_mean(samples):
    """samples: (K, 1, 64, 64) diffusion draws for one input -> their mean (posterior-mean estimate)."""
    return np.mean(np.asarray(samples), axis=0)


def _footprint(t, n=64, margin_m=0.20):
    xs, ys = _grid(n)
    X, Y = np.meshgrid(xs, ys)
    return np.hypot(X - t[2], Y - t[3]) <= t[7] / 2 + margin_m


def target_contrast(img, targets, domain="model", n=64, margin_m=0.20):
    """For each target: 20log10( max|img| in its footprint / rms|img| in the fan outside all footprints ).
    domain="model" for to_model() outputs (network domain), "linear" for raw |BP| magnitudes.
    Compare the same number on the reconstruction and on the true BP image."""
    img = np.squeeze(np.asarray(img))                  # accept (1, 64, 64) loader output
    if domain == "model":                              # to_model output in [-1, 1] -> linear magnitude
        a = 10 ** (((img.astype(float) + 1) / 2 * 56 - 50) / 20)
    else:                                              # "linear": |image| as stored
        a = np.abs(np.asarray(img)).astype(float)
    fan = fan_mask(n)
    allfp = np.zeros_like(fan)
    fps = [_footprint(t, n, margin_m) for t in targets]
    for fp in fps:
        allfp |= fp
    bg = np.sqrt(np.mean(a[fan & ~allfp] ** 2)) + 1e-12
    return np.array([20 * np.log10(a[fp].max() / bg) if fp.any() else np.nan for fp in fps])


def detection_at_targets(score_map, targets, scr=None, thresh=0.5, n=64, margin_m=0.20,
                         scr_bins=(-np.inf, 0, 6, np.inf)):
    """Detection from a per-pixel score/heatmap (or a normalised image) at a fixed threshold.
    A target is detected if any pixel in its footprint exceeds thresh. A false alarm is a connected
    blob above thresh in the fan that touches no footprint. Returns totals and detection rate by SCR bin
    (so 'visible' targets, SCR > 6 dB, can be reported separately)."""
    from scipy.ndimage import label
    s = np.squeeze(np.asarray(score_map))
    fps = [_footprint(t, n, margin_m) for t in targets]
    det = np.array([bool((s[fp] > thresh).any()) for fp in fps], dtype=bool)
    hit = s > thresh
    lab, nb = label(hit & fan_mask(n))
    allfp = np.zeros_like(hit)
    for fp in fps:
        allfp |= fp
    fa = sum(1 for k in range(1, nb + 1) if not (allfp & (lab == k)).any())
    out = dict(n_targets=len(fps), detected=int(det.sum()), false_alarms=fa, det_flags=det)
    if scr is not None and len(fps):
        scr = np.asarray(scr, float)
        for lo, hi in zip(scr_bins[:-1], scr_bins[1:]):
            m = (scr > lo) & (scr <= hi)
            out[f"scr_{lo}_{hi}"] = (int(det[m].sum()), int(m.sum()))
    return out
