#!/usr/bin/env python3
"""
consistency_check.py -- can the envelope-stack consistency score tell a right image from a wrong one?

No diffusion samples needed: for each scene the true BP image competes with three wrong images, all in the
cache's to_model domain (like the samples):
  shuffle   the true BP of another scene
  missing   the true BP with its UXO removed (|BP - BPT|): a reconstruction that loses targets
  invented  the true BP plus a visible UXO from another scene (|BP + BPT_other|): a hallucinated target
Accuracy = share of scenes where the true image scores higher. 50% = useless, 100% = perfect.
"missing" and "invented" only use scenes / donors with a visible target (true SCR > 6 dB).

    python consistency_check.py --fit data_bp_v3/p452_bp_shard002.h5 --test data_bp_v3/p452_bp_shard001.h5
"""
import argparse
import itertools

import h5py
import numpy as np

from consistency import ConsistencyScorer


def to_model(mag, range_comp=2.0):
    """p452_bp_dataset.to_model, vectorised over (N, 64, 64)."""
    from consistency import range_gain
    m = np.asarray(mag, np.float64) * range_gain(range_comp)[None]
    ref = np.percentile(m, 99.5, axis=(1, 2), keepdims=True)
    d = np.clip(20 * np.log10(m / (ref + 1e-12) + 1e-12), -50.0, 6.0)
    return ((d + 50.0) / 56.0 * 2 - 1).astype(np.float32)


def load(path, n=None):
    f = h5py.File(path, "r")
    sl = slice(0, n)
    cx = lambda name: (f[f"/{name}_re"][sl] + 1j * f[f"/{name}_im"][sl]).transpose(0, 2, 1)
    bp, bpt = cx("BP"), cx("BPT")
    stack = np.abs(f["/ENVSj"][sl]).transpose(0, 2, 1).astype(np.float64)       # (N, 61, 191) linear
    scr = f["/scr"][sl].astype(np.float64)                                       # (N, 4)
    return bp, bpt, stack, scr


def candidates(bp, bpt, scr, seed=0):
    rng = np.random.default_rng(seed)
    N = len(bp)
    vis = np.nan_to_num(scr, nan=-99).max(1) > 6                  # scene has a visible UXO
    donors = np.where(vis)[0]
    true = to_model(np.abs(bp))
    shuffle = np.roll(true, 1, axis=0)
    missing = to_model(np.abs(bp - bpt))
    donor = np.array([rng.choice(donors[donors != i]) for i in range(N)])
    invented = to_model(np.abs(bp + bpt[donor]))
    # an "invented" target only counts if it lands where the scene has no target of its own
    overlap = (np.abs(bpt) > 0.3 * np.abs(bpt).max((1, 2), keepdims=True)) & \
              (np.abs(bpt[donor]) > 0.3 * np.abs(bpt[donor]).max((1, 2), keepdims=True))
    inv_ok = ~overlap.any((1, 2))
    return true, {"shuffle": (shuffle, np.ones(N, bool)), "missing": (missing, vis),
                  "invented": (invented, inv_ok)}


def accuracy(cs, true, cands, stack):
    s_true = cs.score(true, stack)
    out = {}
    for name, (x, use) in cands.items():
        s_alt = cs.score(x, stack)
        out[name] = (float(np.mean(s_true[use] > s_alt[use])), int(use.sum()),
                     float(np.median(s_true[use] - s_alt[use])))
    return out, s_true


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--n", type=int, default=500)
    a = p.parse_args()

    bp, bpt, stack, scr = load(a.fit, a.n)
    true, cands = candidates(bp, bpt, scr)
    print(f"fit shard: {len(bp)} scenes")
    best = None
    for gamma, width in itertools.product([0.75, 1.0, 1.25, 1.5], [0.35, 0.5, 0.75, 1.0]):
        acc, _ = accuracy(ConsistencyScorer(gamma, width), true, cands, stack)
        key = (acc["missing"][0] + acc["invented"][0]) / 2
        print(f"  gamma {gamma:4.2f} width {width:3.1f}: " +
              "  ".join(f"{k} {v[0]:.2f}" for k, v in acc.items()) + f"   (target avg {key:.3f})")
        if best is None or key > best[0]:
            best = (key, gamma, width)
    _, gamma, width = best
    print(f"chosen on fit shard: gamma {gamma}, width {width}")

    bp, bpt, stack, scr = load(a.test, a.n)
    true, cands = candidates(bp, bpt, scr, seed=1)
    acc, s_true = accuracy(ConsistencyScorer(gamma, width), true, cands, stack)
    print(f"TEST shard ({len(bp)} scenes):")
    for k, (v, n, d) in acc.items():
        print(f"  true beats {k:9s}: {100 * v:5.1f}%  of {n} scenes   (median score gap {d:+.4f})")
    print(f"  score of true images: median {np.median(s_true):.3f}, 5-95% [{np.percentile(s_true, 5):.3f}, "
          f"{np.percentile(s_true, 95):.3f}]")


if __name__ == "__main__":
    main()
