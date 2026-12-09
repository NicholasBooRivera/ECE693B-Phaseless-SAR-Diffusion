#!/usr/bin/env python3
"""
p452_training_grid.py -- put real P452 scans on the diffusion model's training grid.

The model is trained on 64x64 images of a 20 ft x 20 ft patch (rail centred in cross-range,
near edge directly below the rail), produced by a MATLAB port of
sar_processor_p452.run_backprojection. Real scans must reach the model through *exactly* the
same chain, so this module re-implements run_backprojection step for step, with one change:
the output grid is passed in instead of being built from MAX_GROUND_RANGE_FT / BP_IMAGE_PX.

    from p452_training_grid import load_scan, process_on_training_grid
    cube, p = load_scan("sar_p452_YYYYmmdd_HHMMSS_raw.npz")      # or the .npy cube + .json
    out = process_on_training_grid(cube, p)                        # out["bp"], out["env"], axes

Verification (python p452_training_grid.py --verify ...): see verify_* functions below.
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

FT = 0.3048


# ----------------------------------------------------------------------------- grid
def training_grid(n=64, scene_ft=20.0, y0_m=0.0):
    """Pixel centres used by gen_uxo_scenes.m / gen_p452_bp_scenes.m (metres)."""
    w = scene_ft * FT
    dx = w / n
    xs = -w / 2 + dx / 2 + np.arange(n) * dx      # cross-range
    ys = y0_m + dx / 2 + np.arange(n) * dx        # ground range
    return xs, ys


# ----------------------------------------------------------------------------- loading
def combine_constant_velocity(scans, stamps, t_start, t_stop, travel_m, dx):
    """Same as sar_collector_p452.combine_constant_velocity (nearest scan per grid point)."""
    stamps = np.asarray(stamps, float)
    arr = np.asarray(scans)
    pos = (stamps - t_start) / (t_stop - t_start) * travel_m
    inside = (pos >= -dx / 2) & (pos <= travel_m + dx / 2)
    arr, pos = arr[inside], pos[inside]
    grid = np.arange(0, travel_m + dx / 2, dx)
    idx = np.abs(pos[None, :] - grid[:, None]).argmin(axis=1)
    return arr[idx].astype(np.float32)


def load_scan(path, cal_offset_m=3.0, h_radar_ft=None):
    """Load a P452 capture: either the *_raw.npz archive or the .npy cube + .json sidecar."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        cube = combine_constant_velocity(z["scans"], z["t_wall"], float(z["t_start"]),
                                         float(z["t_stop"]), meta["rail_travel_m"],
                                         meta["delta_x_m"])
    else:
        cube = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text())
    p = dict(
        dr_m=meta["dr_m"],
        range_start_m=meta.get("range_start_m", 0.0),
        cal_offset_m=cal_offset_m,
        delta_x=meta["delta_x_m"],
        positions_m=(np.asarray(meta["positions_m"], float) if "positions_m" in meta else None),
        h_radar_ft=meta.get("h_radar_ft", 0.0) if h_radar_ft is None else h_radar_ft,
    )
    return np.asarray(cube, float), p


# ----------------------------------------------------------------------------- processor
def backproject_on_grid(sif_time, p, cross_m, down_m, max_slant_m,
                        os_factor=4, gate_ft=1.5, gate_fade=0.5,
                        clutter_removal=True, aperture_window=True,
                        max_aperture_ft=20, want_env=False):
    """run_backprojection (sar_processor_p452.py) with the output grid passed in.
    Returns the complex coherent image and, if want_env, the envelope-only (phaseless) image."""
    num, N = sif_time.shape
    dr0 = p["dr_m"]
    r0 = p["range_start_m"] - p.get("cal_offset_m", 0.0)

    if clutter_removal:
        sif_time = sif_time - sif_time.mean(axis=0, keepdims=True)
    analytic = hilbert(sif_time, axis=1)
    if os_factor > 1:
        n_up = N * os_factor
        spec = np.fft.fft(analytic, axis=1)
        pad = np.zeros((num, n_up), dtype=complex)
        keep = N // 2
        pad[:, :keep] = spec[:, :keep]
        pad[:, -(N - keep):] = spec[:, keep:]
        analytic = np.fft.ifft(pad, axis=1) * os_factor
        dr = dr0 / os_factor
        N = n_up
    else:
        dr = dr0
    slant_axis = r0 + np.arange(N) * dr
    keep = slant_axis <= max_slant_m
    slant_axis = slant_axis[keep]
    rp = analytic[:, keep]

    if gate_ft > 0:
        ramp = np.clip((slant_axis - gate_ft * FT) / (max(gate_fade, 1e-6) * FT), 0.0, 1.0)
        rp = rp * ramp[None, :]

    if p.get("positions_m") is not None and len(p["positions_m"]) == num:
        x_ant = p["positions_m"].astype(float).copy()
    else:
        x_ant = np.arange(num) * p["delta_x"]
    if max_aperture_ft > 0:
        ap = max_aperture_ft * FT
        if x_ant[-1] > ap:
            sel = np.abs(x_ant - x_ant.mean()) <= ap / 2
            x_ant, rp = x_ant[sel], rp[sel, :]
            num = rp.shape[0]
    x_ant = x_ant - x_ant.mean()
    if aperture_window and num > 2:
        rp = rp * np.hanning(num)[:, None]
    env = np.abs(rp) if want_env else None   # gate + taper are real, so |.| commutes with them

    CR, GR = np.meshgrid(cross_m, down_m)
    h = p["h_radar_ft"] * FT
    img = np.zeros(CR.shape, complex)
    img_env = np.zeros(CR.shape) if want_env else None
    last_idx = len(slant_axis) - 2
    for k in range(num):
        R = np.sqrt((CR - x_ant[k]) ** 2 + GR ** 2 + h ** 2)
        idx = (R - r0) / dr
        i0 = np.floor(idx).astype(int)
        frac = idx - i0
        ok = (i0 >= 0) & (i0 < last_idx + 1)
        ii = np.clip(i0, 0, last_idx)
        val = rp[k, ii] * (1 - frac) + rp[k, ii + 1] * frac
        img[ok] += val[ok]
        if want_env:
            ve = env[k, ii] * (1 - frac) + env[k, ii + 1] * frac
            img_env[ok] += ve[ok]
    return img, img_env


def process_on_training_grid(cube, p, n=64, scene_ft=20.0, y0_m=0.0, **kw):
    """Real or simulated cube -> 64x64 training-grid images, same settings as the MATLAB port."""
    xs, ys = training_grid(n, scene_ft, y0_m)
    bp, env = backproject_on_grid(cube, p, xs, ys, max_slant_m=(scene_ft + 5) * FT,
                                  want_env=True, **kw)
    stack, slant = envelope_stack(cube, p)
    return dict(bp=bp, env=env, env_stack=stack, env_slant_m=slant, xs=xs, ys=ys)


def envelope_stack(cube, p, r_lo=0.9, r_hi=7.9, decim=4):
    """Phaseless measurement as saved in /ENVSj: per-position envelope after slow-time mean removal,
    cropped to true slant range [r_lo, r_hi] m and block-averaged by `decim`. Same as env_stack in
    gen_p452_bp_scenes.m. Returns (stack [nPos x nBins], slant axis [m])."""
    dr, cal = p["dr_m"], p.get("cal_offset_m", 0.0) - p.get("range_start_m", 0.0)
    a = np.abs(hilbert(cube - cube.mean(axis=0, keepdims=True), axis=1))
    i0 = int(np.ceil((r_lo + cal) / dr)); i1 = int(np.floor((r_hi + cal) / dr))
    nb = (i1 - i0 + 1) // decim
    seg = a[:, i0:i0 + nb * decim]
    stack = seg.reshape(seg.shape[0], nb, decim).mean(axis=2)
    r = ((i0 + np.arange(nb) * decim) + (decim - 1) / 2) * dr - cal
    return stack, r


def normalize_for_model(img, pct=99.5):
    """(Kept for the calibration statistics.) For network input use p452_bp_dataset.to_model,
    which adds range compensation and the dB window.
    Scale-free magnitude: divide by a high percentile of |img|.
    Real data is in ADC counts and simulation in arbitrary units; this makes them comparable.
    (Use the SAME function on training data.)"""
    a = np.abs(img)
    return a / (np.percentile(a, pct) + 1e-12)


# ----------------------------------------------------------------------------- verification
def verify_against_processor(cube, p, processor_module, n_px=200, max_range_ft=25):
    """(a) With the processor's own grid, this module must reproduce run_backprojection."""
    proc = processor_module
    ref, *_ = proc.run_backprojection(cube.copy(), p | {"c": 3e8, "fc": None}, max_range_ft, 20,
                                      False, 30, 800, 4, 1.5, 0.5,
                                      clutter_removal=True, aperture_window=True,
                                      nx_px=n_px, ny_px=n_px)
    cross = np.linspace(-20 / 2, 20 / 2, n_px) * FT
    down = np.linspace(0.5, max_range_ft, n_px) * FT
    mine, _ = backproject_on_grid(cube.copy(), p, cross, down, (max_range_ft + 5) * FT)
    return float(np.max(np.abs(mine - ref)) / np.max(np.abs(ref)))


def verify_against_matlab(h5file):
    """(b) Simulated raw cubes saved by gen_p452_bp_scenes.m must give the MATLAB BP images."""
    import h5py
    out = []
    with h5py.File(h5file, "r") as f:
        raw = f["/raw"][...]                     # (nRaw, nSamp, nPos)  (MATLAB order reversed)
        idx = f["/raw_index"][...].ravel().astype(int)
        for j, gi in enumerate(idx):
            cube = raw[j].T.astype(float)          # (nPos, nSamp)
            p = dict(dr_m=0.0091536, range_start_m=0.0, cal_offset_m=3.0, delta_x=0.02,
                     positions_m=None, h_radar_ft=5.0)
            o = process_on_training_grid(cube, p)
            bp_ml = (f["/BP_re"][gi - 1] + 1j * f["/BP_im"][gi - 1]).T   # rows = range
            err = np.max(np.abs(o["bp"] - bp_ml)) / np.max(np.abs(bp_ml))
            out.append((int(gi), float(err)))
    return out
