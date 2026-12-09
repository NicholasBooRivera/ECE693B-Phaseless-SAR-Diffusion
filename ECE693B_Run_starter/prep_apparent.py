#!/usr/bin/env python3
"""
prep_apparent.py -- plan step A0: where each target APPEARS in the image, for detector labels.

    python prep_apparent.py            # data v3 -> cache_v3/<split>_targets_apparent.npy

The labelled (x, y) is the target's geometric centre. In the target-only image BPT its brightest return
sits a median 25 cm away (an end or the near face of an extended object; lifted targets lay over toward
the rail). A detector trained on the centre learns a blurred, offset target. Here each present target's
label is moved to the peak of |BPT| (range-compensated exactly as the model input, so the peak is where
the detector sees it) inside its footprint: within max(3 px, (length/2 + 0.2 m) / pixel) of the centre,
and closer to this target's centre than to any other target's, so neighbours don't steal each other's peak.

Output: (N, 4, 10) float32, same layout as <split>_targets.npy with columns x, y replaced (pixel centres).
Every other field (type, length, yaw, ...) is unchanged, so flip_batch() and footprint matching work as is.
Use with:  load_split(..., labels="apparent")  /  detector.py --labels apparent
"""
import h5py
import numpy as np

from common import CACHE, META, PIX_M, XS, YS
from p452_bp_dataset import range_gain
from prep_cache import CFG, DATA, HERE, SPLITS, _mag, load_cache


def apparent(mag, targets):
    """mag (N, 64, 64) |BPT| with range gain; targets (N, 4, 10) -> new targets and shift [px] (N, 4)."""
    N = len(mag)
    rr, cc = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    out, shift = targets.copy(), np.full(targets.shape[:2], np.nan, np.float32)
    on = targets[..., 0] > 0.5
    row = (targets[..., 3] - YS[0]) / PIX_M                            # (N, 4) fractional pixels
    col = (targets[..., 2] - XS[0]) / PIX_M
    rad = np.maximum(3.0, (targets[..., 7] / 2 + 0.20) / PIX_M)
    d = np.hypot(rr[None, None] - row[..., None, None], cc[None, None] - col[..., None, None])   # (N,4,64,64)
    d = np.where(on[..., None, None], d, np.inf)
    nearest = d.argmin(1)                                                # Voronoi cell of each pixel
    for k in range(4):
        m = (d[:, k] <= rad[:, k, None, None]) & (nearest == k)
        v = np.where(m, mag, -1.0).reshape(N, -1)
        i = v.argmax(1)
        r, c = i // 64, i % 64
        ok = on[:, k] & (v.max(1) > 0)
        out[ok, k, 2] = XS[c[ok]]
        out[ok, k, 3] = YS[r[ok]]
        shift[ok, k] = np.hypot(r[ok] - row[ok, k], c[ok] - col[ok, k])
    return out, shift


def main():
    if not CFG["stack"]:
        raise SystemExit("needs BPT (data v3)")
    gain = range_gain((64, 64), p=CFG["range_comp"])
    for split, (folder, shards) in SPLITS.items():
        c = load_cache(split)
        files = sorted((HERE / folder).glob("p452_bp_shard*.h5"))
        if shards is not None:
            files = [p for p in files if int(p.stem[-3:]) in set(shards)]
        res, sh = [], []
        for p in files:
            with h5py.File(p, "r") as f:
                mag = _mag(f, "BPT") * gain[None]
            n0 = sum(len(r) for r in res)
            t = np.asarray(c["targets"][n0:n0 + len(mag)])
            assert (c["src"][n0:n0 + len(mag), 0] == int(p.stem[-3:])).all(), "cache order != shard order"
            a, s = apparent(mag, t)
            res.append(a); sh.append(s)
        res, sh = np.concatenate(res), np.concatenate(sh)
        np.save(CACHE / f"{split}_targets_apparent.npy", res.astype(np.float32))
        s = sh[np.isfinite(sh)]
        print(f"{split}: {len(s)} targets, shift median {np.median(s):.2f} px ({np.median(s) * PIX_M * 100:.0f} cm),"
              f" >3 px {np.mean(s > 3):.0%}, max {s.max():.1f} px", flush=True)


if __name__ == "__main__":
    main()
