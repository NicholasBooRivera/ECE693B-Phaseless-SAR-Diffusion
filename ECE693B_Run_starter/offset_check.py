#!/usr/bin/env python3
"""
offset_check.py -- is there a systematic cross-range offset in the data or in a model's samples?

    python3 offset_check.py                                          # data only (BP, BPj, ENVj, BPT)
    python3 offset_check.py --ddpm "ddpm_envsj_v3@eta=1,k=32"        # + every one of that run's cached samples

For each isolated bright target (true SCR > 15 dB, no other target within 1.1 m) it finds the brightest pixel within
+-3 rows and +-10 columns (+-0.95 m) of the target's apparent position, and reports that peak's column minus the
target's column (1 px = 9.5 cm), split by which side of the rail centre line the target is on.
A coordinate offset shows as a median away from 0 on both sides; a mirror error as opposite signs on the two sides.
"""
import argparse

import numpy as np

from common import CACHE, PIX_M, RUNS, XS, DATA, target_pixels

CH = ["BP", "BPj", "ENVj", "BPT"]


def offsets(stack, rc, keep):
    """stack (N, H, W) images; keep = list of (scene, target) -> signed column offsets [px]."""
    out = []
    for b, j in keep:
        r0, c0 = int(round(rc[b, j, 0])), int(round(rc[b, j, 1]))
        rs = slice(max(r0 - 3, 0), min(r0 + 4, 64)); cs = slice(max(c0 - 10, 0), min(c0 + 11, 64))
        win = stack[b, rs, cs]
        _, cc = np.unravel_index(win.argmax(), win.shape)
        out.append(cs.start + cc - rc[b, j, 1])
    return np.array(out)


def report(name, d, side):
    print(f"  {name:28s} median {np.median(d):+.2f}  mean {d.mean():+.2f}   left side {np.median(d[side < 0]):+.2f}"
          f"   right side {np.median(d[side > 0]):+.2f}   more than 3 px off: {(np.abs(d) > 3).mean():.2f}"
          f"   + vs - (of those): {(d > 3).sum()}/{(d < -3).sum()}")


def spec_tag(spec):
    """Short row label: run name without 'ddpm_', plus any sampler option other than eta / k (e.g. _w=1)."""
    name, _, opts = spec.partition("@")
    extra = [o for o in opts.split(",") if o and not o.startswith(("eta=", "k="))]
    return name.replace("ddpm_", "") + ("_" + "_".join(extra) if extra else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddpm", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=32)
    args = ap.parse_args()
    img = np.load(CACHE / "val_img.npy", mmap_mode="r")
    ta = np.load(CACHE / "val_targets_apparent.npy")
    scr = np.load(CACHE / "val_scr.npy")
    rc, pres = target_pixels(ta)
    keep = []
    for b in range(len(ta)):
        for j in np.flatnonzero(pres[b]):
            if not scr[b, j] > 15:
                continue
            if any(np.hypot(*(rc[b, k] - rc[b, j])) < 12 for k in np.flatnonzero(pres[b]) if k != j):
                continue
            keep.append((b, j))
    side = np.array([np.sign(XS[0] + rc[b, j, 1] * PIX_M) for b, j in keep])
    print(f"isolated bright targets: {len(keep)} (left {int((side < 0).sum())}, right {int((side > 0).sum())});"
          f" peak column minus target column [px], 1 px = {PIX_M * 100:.1f} cm")
    for i, c in enumerate(CH):
        report(f"data {c}", offsets(np.asarray(img[:, i], np.float32), rc, keep), side)
    for spec in args.ddpm:
        p = RUNS / "eval" / f"{DATA}_val" / f"ddpm_{spec}_k{args.k}.npy"
        if not p.exists():
            print(f"skip {spec}: {p.name} not found"); continue
        s = np.load(p, mmap_mode="r")
        tag = spec_tag(spec)
        d = np.concatenate([offsets(np.asarray(s[:, k, 0], np.float32), rc, keep) for k in range(s.shape[1])])
        report(f"{tag} all {s.shape[1]} samples", d, np.tile(side, s.shape[1]))
        report(f"{tag} mean{s.shape[1]}", offsets(np.asarray(s[:, :, 0], np.float32).mean(1), rc, keep), side)


if __name__ == "__main__":
    main()
