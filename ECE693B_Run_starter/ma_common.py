"""
ma_common.py -- shared pieces for the two-direction (multi-aspect) work.

Geometry (Nick's 2-pass drawing, world coordinates in ft, scene = 20 x 20 ft square, centre (10, 10)):
    pass 1 ("N"): rail centre (10, 0), moves +x, looks +y      -> its 64x64 image IS the world grid:
                  column j -> x = 10 + XS[j]/FT,  row i -> y = YS[i]/FT
    pass 2 ("W"): rail centre (20, 10), moves +y, looks -x     -> its own 64x64 image is rotated;
                  to_pass1() (prep_cache) puts it on the world grid: A1[i, j] = A2[63 - j, i]
"""
from pathlib import Path

import numpy as np
import torch

from common import META, PIX_M, XS, YS
from p452_bp_dataset import to_model
from p452_training_grid import load_scan, process_on_training_grid
from prep_cache import to_pass1

FT = 0.3048
ISO_FT = np.array([(8.0, 12.0), (10.0, 10.0), (12.0, 8.0)])     # Nov 16 drawing: ISO 1, 2, 3
GX_FT = 10.0 + np.asarray(XS) / FT                                  # world x of each column
GY_FT = np.asarray(YS) / FT                                         # world y of each row
CAL_M, H_FT = 3.0, 6.0        # Nov 16: the processor's own calibration fits (checked on the coherent images);
                              # Nov 8 needed 3.535 (objects logged at 12 ft were at 10 ft). Height from the sidecar.


def process_pass(path, cal=CAL_M, h_ft=H_FT):
    """Real raw cube -> what the models and the detector take (to_model units, the pass's own frame):
    stack (61, 191) phaseless; bp coherent image; env incoherent image."""
    cube, p = load_scan(str(path), cal_offset_m=cal, h_radar_ft=h_ft)
    o = process_on_training_grid(cube, p)
    sl = np.asarray(META["slant_m"], float)
    mag = np.stack([np.interp(sl, o["env_slant_m"], row) for row in np.abs(o["env_stack"])])
    return dict(stack=to_model(mag, slant_m=sl), bp=to_model(np.abs(o["bp"])), env=to_model(np.abs(o["env"])))


def world(img, direction):
    """A pass's own-frame image(s) (..., 64, 64) -> world grid (rows y, cols x)."""
    return img if direction == "N" else to_pass1(img)


def px_to_ft(row, col):
    return GX_FT[np.asarray(col)], GY_FT[np.asarray(row)]


def score_vs_iso(dets_xy, radius_ft=1.0):
    """dets_xy: list of (x, y) ft. -> hits (which ISOs have a detection within radius), extras, errors."""
    d = np.array(dets_xy, float).reshape(-1, 2)
    hit, err = [], []
    used = np.zeros(len(d), bool)
    for iso in ISO_FT:
        if len(d) == 0:
            hit.append(False); err.append(np.nan); continue
        dist = np.hypot(*(d - iso).T)
        dist[used] = np.inf
        k = int(np.argmin(dist))
        ok = dist[k] <= radius_ft
        hit.append(bool(ok)); err.append(float(dist[k]) if ok else np.nan)
        used[k] |= ok
    return dict(hits=int(sum(hit)), which=hit, extras=int((~used).sum()), err_ft=err)


@torch.no_grad()
def sample_mean(model, y, k=32, bs=8, seed=0):
    """k DDIM(50, eta=1) samples for ONE conditioning y (1, C, 64, 64) -> (k, 64, 64) numpy."""
    g = torch.Generator(device=y.device).manual_seed(seed)
    s = torch.cat([model.sample(y.expand(min(bs, k - i), -1, -1, -1).contiguous(), g, steps=50, eta=1.0)
                   for i in range(0, k, bs)])
    return s[:, 0].float().cpu().numpy()
