#!/usr/bin/env python3
"""
scr_breakdown.py -- detection vs true signal-to-clutter ratio (SCR), per target.

    python scr_breakdown.py                               # true image + raw inputs (CPU is fine)
    python scr_breakdown.py --ddpm "ddpm_envsj_v3@eta=1,k=32"   # + that run's cached samples (s1, mean32, rw best)

Every present target in the val split gets its true SCR (cache scr, from BPT) and its best detector score in
each reconstruction (detector.match, footprint matching, apparent-position labels as eval_recon). Detection is
at the fixed oracle threshold T (the score at which the TRUE image finds 50% of visible targets), so
pd@T on the true image is ~0.5 among visible targets by construction and every method is on the same scale.

Output: results/scr_breakdown_<data>_val.csv and .png, table on stdout.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import CHANNELS, DATA, RUNS, device, load_split
from detector import match, peaks, score_maps, visible
from eval_recon import DET_ARGS, DET_RUN, detection, load_detector

BINS = [-np.inf, -5, 0, 3, 6, 10, 15, np.inf]
LABELS = ["<-5", "-5..0", "0..3", "3..6", "6..10", "10..15", ">15"]


def per_target(det, x, targets, vis, dev):
    s = score_maps(det, x, DET_ARGS, dev)
    v, r, c = peaks(s)
    m = match(v, r, c, targets, DET_ARGS.radius, vis, footprint=DET_ARGS.match == "footprint")
    return m


def thr_for_fa(m, fa_target):
    """Threshold at which this method's false alarms per scene equal fa_target (peaks scoring >= t count)."""
    fs = np.sort(m["score"][~m["hit"]])[::-1]
    n_allowed = int(round(fa_target * m["n_scenes"]))
    return float(fs[n_allowed]) + 1e-7 if n_allowed < len(fs) else 0.0


def spec_tag(spec):
    """Short row label: run name without 'ddpm_', plus any sampler option other than eta / k (e.g. _w=1)."""
    name, _, opts = spec.partition("@")
    extra = [o for o in opts.split(",") if o and not o.startswith(("eta=", "k="))]
    return name.replace("ddpm_", "") + ("_" + "_".join(extra) if extra else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddpm", nargs="*", default=[], help="ddpm specs whose sample cache exists")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--equal-fa", action="store_true", help="give each method its own threshold, set so its false alarms per scene equal the true image's at T (fair to smooth / low-contrast outputs)")
    args = ap.parse_args()
    dev = device()
    x, targets, cache = load_split("val", dev, CHANNELS)
    img = {ch: x[:, j:j + 1] for j, ch in enumerate(CHANNELS)}
    gt = img["BP"]
    scr_all = np.asarray(cache["scr"], np.float64)
    det, det_labels = load_detector(dev, DET_RUN)
    det_t = targets if det_labels == "nominal" else load_split("val", dev, ["BP"], det_labels)[1]
    vis = visible(gt, targets, cache.get("scr"))
    T = detection(det, gt, det_t, vis, dev)["thr@0.5"]
    present = targets[..., 0].cpu().numpy() > 0.5
    scr = scr_all[present]                                       # same order as match()'s per-target arrays
    scr = np.nan_to_num(scr, nan=-99.0)

    recs = {"true image": gt, "input BPT (no clutter)": img["BPT"], "input BPj (coherent)": img["BPj"],
            "input ENVj (envelope)": img["ENVj"]}
    out_dir = RUNS / "eval" / f"{DATA}_val"
    for spec in args.ddpm:
        k = args.k
        p = out_dir / f"ddpm_{spec}_k{k}.npy"
        if not p.exists():
            print(f"skip {spec}: {p.name} not found"); continue
        s = torch.tensor(np.load(p).astype(np.float32), device=dev)
        tag = spec_tag(spec)
        recs[f"{tag} 1 sample"] = s[:, 0]
        recs[f"{tag} mean{k}"] = s.mean(1)
        sc = out_dir / f"rw_{spec}_k{k}_scores.npy"
        if sc.exists():
            best = torch.as_tensor(np.load(sc).argmax(1), device=dev)
            recs[f"{tag} rw best"] = s[torch.arange(len(s), device=dev), best]

    idx = np.digitize(scr, BINS) - 1
    n_bin = np.bincount(idx, minlength=len(LABELS))
    rows, curves, fa_ref = [], {}, None
    for name, rec in recs.items():
        m = per_target(det, rec, det_t, vis, dev)
        t = T if (fa_ref is None or not args.equal_fa) else thr_for_fa(m, fa_ref)
        hit = m["tgt_best"] >= t
        fa = float(((m["score"] >= t) & ~m["hit"]).sum() / m["n_scenes"])
        if fa_ref is None:
            fa_ref = fa
        if args.equal_fa:
            name = f"{name} (t={t:.2f})"
        pd = [float(hit[idx == b].mean()) if n_bin[b] else np.nan for b in range(len(LABELS))]
        pd_vis = float(hit[scr > 6].mean())
        curves[name] = pd
        rows.append((name, pd, pd_vis, fa))

    w = max(len(r[0]) for r in rows)
    print(f"\nDetection rate at " + ("equal false alarms (own threshold t per method)" if args.equal_fa else "the oracle threshold") + f", by true SCR [dB] (val, {present.sum()} targets)")
    print(f"{'':{w}s} " + " ".join(f"{l:>7s}" for l in LABELS) + "   pd(>6dB)   FA/scene")
    print(f"{'n targets':{w}s} " + " ".join(f"{n:7d}" for n in n_bin))
    for name, pd, pv, fa in rows:
        print(f"{name:{w}s} " + " ".join(f"{p:7.2f}" for p in pd) + f"   {pv:8.3f}   {fa:8.3f}")

    SUF = "_eqfa" if args.equal_fa else ""
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    with open(res / f"scr_breakdown_{DATA}_val{SUF}.csv", "w") as f:
        f.write("method," + ",".join(LABELS) + ",pd_gt6dB,fa_per_scene\n")
        f.write("n_targets," + ",".join(map(str, n_bin)) + ",,\n")
        for name, pd, pv, fa in rows:
            f.write(f"{name}," + ",".join(f"{p:.4f}" for p in pd) + f",{pv:.4f},{fa:.4f}\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        xs = np.arange(len(LABELS))
        for name, pd in curves.items():
            ax.plot(xs, pd, marker="o", lw=2.4 if name == "true image" else 1.6,
                    ls="--" if name.startswith("input") else "-", label=name)
        ax.axvspan(3.5, len(LABELS) - 0.5, color="0.92", zorder=0)
        ax.text(3.6, 1.02, "'visible' (> 6 dB)", fontsize=9, color="0.4")
        ax.set_xticks(xs, [f"{l}\n(n={n})" for l, n in zip(LABELS, n_bin)])
        ax.set_xlabel("true signal-to-clutter ratio of the target [dB]")
        ax.set_ylabel("fraction detected at oracle threshold")
        ax.set_ylim(0, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(res / f"scr_breakdown_{DATA}_val{SUF}.png", dpi=150)
        print("->", res / f"scr_breakdown_{DATA}_val{SUF}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
