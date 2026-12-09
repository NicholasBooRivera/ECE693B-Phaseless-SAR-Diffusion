#!/usr/bin/env python3
"""
ma_eval.py -- does a second rail direction help? Scored on the v4ma validation scenes (500), all at equal
false alarms (each method's own threshold set to the true pass-1 image's false alarms at T = 0.50 / scene).

    P452_DATA=v4ma python3 ma_eval.py --two ddpm_envsj2_v4ma --one ddpm_envsj_v3 --k 32

Methods (every image scored by the same detector, det_bp_v3a, in the frame it was made in):
  true image, pass 1                     the single-direction ceiling
  true images, both passes (late fusion) the two-direction ceiling for late fusion
  ONE-direction model, pass 1            what we had (ddpm_envsj_v3: phaseless, one rail)
  ONE-direction model, both (late fusion)  same model run on each pass, detector score maps fused (max)
                                           after pass 2's is rotated onto pass 1's grid
  TWO-direction model                    ddpm_envsj2_v4ma: both phaseless stacks in, pass-1 image out
Each model: average of K samples, and one sample.

Targets are labelled on pass 1's grid (apparent positions, prep_apparent). "Visible" = SCR > 6 dB in pass 1
(the v3 definition), and also by the BEST view, max(SCR pass 1, SCR pass 2), the fair one for two directions.
Also counts bright-target misses by kind (xr_check's classes) for each method.

Writes results/ma_eval_<data>_val.csv, .png and runs/eval/<data>_val/ma_*.npy (sample caches, reused).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import CHANNELS, DATA, RUNS, device, load_split
from detector import match, peaks, score_maps, visible
from envstack import AlignedStack, Conditioner
from eval_recon import DET_ARGS, DET_RUN, detection, load_detector
from prep_cache import load_cache, to_pass1
from train_ddpm import load_model
from xr_check import CATS, classify

BINS = [-np.inf, 0, 6, 10, 15, np.inf]
LABELS = ["<0", "0..6", "6..10", "10..15", ">15"]


def thr_for_fa(m, fa_target):
    fs = np.sort(m["score"][~m["hit"]])[::-1]
    n_allowed = int(round(fa_target * m["n_scenes"]))
    return float(fs[n_allowed]) + 1e-7 if n_allowed < len(fs) else 0.0


@torch.no_grad()
def samples(model, cond_fn, n, k, path, dev, bs=16):
    """K samples per scene for n scenes -> (n, K, 64, 64) float16, cached at path."""
    if path.exists():
        return np.load(path)
    out = np.zeros((n, k, 64, 64), np.float16)
    g = torch.Generator(device=dev).manual_seed(0)
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n), device=dev)
        y = cond_fn(idx)
        yk = y.repeat_interleave(k, 0)
        s = torch.cat([model.sample(yk[j:j + 512], g, steps=50, eta=1.0) for j in range(0, len(yk), 512)])
        out[i:i + len(idx)] = s[:, 0].reshape(len(idx), k, 64, 64).float().cpu().numpy()
        print(f"  {path.stem}: {i + len(idx)}/{n}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--two", default="ddpm_envsj2_v4ma")
    ap.add_argument("--one", default="ddpm_envsj_v3")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--scr", type=float, default=15.0, help="bright-target cut for the miss classes")
    args = ap.parse_args()
    dev = device()
    x, targets, cache = load_split("val", dev, CHANNELS)
    ch = {c: i for i, c in enumerate(CHANNELS)}
    gt, gtW = x[:, ch["BP"]:ch["BP"] + 1], x[:, ch["BPW"]:ch["BPW"] + 1]
    n = len(gt)
    scr = np.nan_to_num(np.asarray(cache["scr"], np.float64), nan=-99)
    scrW = np.nan_to_num(np.asarray(cache["scrW"], np.float64), nan=-99)
    det, det_labels = load_detector(dev, DET_RUN)
    det_t = targets if det_labels == "nominal" else load_split("val", dev, ["BP"], det_labels)[1]
    vis = visible(gt, targets, cache.get("scr"))
    T = detection(det, gt, det_t, vis, dev)["thr@0.5"]
    present = targets[..., 0].cpu().numpy() > 0.5
    s1, sbest = scr[present], np.maximum(scr, scrW)[present]

    out_dir = RUNS / "eval" / f"{DATA}_val"
    align = AlignedStack(dev)
    stack = torch.tensor(np.asarray(cache["stack"]), device=dev)
    stackW = torch.tensor(np.asarray(cache["stackW"]), device=dev)

    def smap(img):                                   # detector score map, (n, 1, 64, 64)
        return score_maps(det, torch.as_tensor(np.asarray(img, np.float32), device=dev)[:, None]
                          if img.ndim == 3 else img, DET_ARGS, dev)

    maps = {"true image, pass 1": smap(gt)}
    maps["true images, both passes (late fusion)"] = torch.maximum(maps["true image, pass 1"],
                                                                   to_pass1(smap(gtW)))
    one = load_model(RUNS / args.one, dev)
    sN = samples(one, lambda i: align(stack[i]), n, args.k, out_dir / f"ma_one_pass1_k{args.k}.npy", dev)
    sW = samples(one, lambda i: align(stackW[i]), n, args.k, out_dir / f"ma_one_pass2_k{args.k}.npy", dev)
    del one
    two = load_model(RUNS / args.two, dev)
    cond2 = Conditioner("ENVSj2", "val", dev)
    s2 = samples(two, lambda i: cond2(i), n, args.k, out_dir / f"ma_two_k{args.k}.npy", dev)
    del two
    for tag, f in ((f"mean{args.k}", lambda s: s.astype(np.float32).mean(1)), ("1 sample", lambda s: s[:, 0])):
        mN, mW = smap(f(sN)), smap(f(sW))
        maps[f"ONE-direction model, pass 1, {tag}"] = mN
        maps[f"ONE-direction model, both (late fusion), {tag}"] = torch.maximum(mN, to_pass1(mW))
        maps[f"TWO-direction model, {tag}"] = smap(f(s2))

    rows, fa_ref = [], None
    for name, sm in maps.items():
        pk = peaks(sm)
        m = match(*pk, det_t, DET_ARGS.radius, vis, footprint=DET_ARGS.match == "footprint")
        t = T if fa_ref is None else thr_for_fa(m, fa_ref)
        if fa_ref is None:
            fa_ref = float(((m["score"] >= T) & ~m["hit"]).sum() / m["n_scenes"])
        hit = m["tgt_best"] >= t
        fa = float(((m["score"] >= t) & ~m["hit"]).sum() / m["n_scenes"])
        b_best = np.digitize(sbest, BINS) - 1
        by_best = [float(hit[b_best == b].mean()) if (b_best == b).any() else np.nan for b in range(len(LABELS))]
        v, r, c = (a.cpu().numpy() for a in pk)
        cls = classify(v, r, c, det_t, np.where(np.isfinite(scr), np.maximum(scr, scrW), np.nan), t, args.scr)
        cat = np.array([q["cat"] for q in cls])
        rows.append(dict(method=name, t=t, fa=fa, vis1=float(hit[s1 > 6].mean()), visbest=float(hit[sbest > 6].mean()),
                         by_best=by_best, **{f"bright_{k}": float((cat == k).mean()) for k in CATS}))
        print(f"{name:52s} t={t:.2f} FA={fa:.2f}  visible(pass-1 SCR) {rows[-1]['vis1']:.3f}  "
              f"visible(best view) {rows[-1]['visbest']:.3f}  bright: " +
              " ".join(f"{k} {rows[-1]['bright_' + k]:.2f}" for k in CATS), flush=True)

    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    import csv
    with open(res / f"ma_eval_{DATA}_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "threshold", "fa_per_scene", "visible_pass1_scr", "visible_best_view"] +
                   [f"best_view_scr_{l}" for l in LABELS] + [f"bright_{k}" for k in CATS])
        for q in rows:
            w.writerow([q["method"]] + [f"{v:.4f}" for v in (q["t"], q["fa"], q["vis1"], q["visbest"])] +
                       [f"{v:.4f}" for v in q["by_best"]] + [f"{q['bright_' + k]:.4f}" for k in CATS])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nb = np.bincount(np.digitize(sbest, BINS) - 1, minlength=len(LABELS))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(len(LABELS))
    for q in rows:
        ls = "--" if q["method"].startswith("true") else "-"
        lw = 2.4 if q["method"].startswith("TWO") else 1.5
        ax.plot(xs, q["by_best"], ls=ls, lw=lw, marker="o", label=f"{q['method']} (visible {q['visbest']:.2f})")
    ax.set_xticks(xs, [f"{l}\n(n={k})" for l, k in zip(LABELS, nb)])
    ax.set_xlabel("target's signal-to-clutter ratio in its BEST view [dB]")
    ax.set_ylabel("fraction detected, 0.5 false alarms / scene")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(res / f"ma_eval_{DATA}_val.png", dpi=140)
    print("->", res / f"ma_eval_{DATA}_val.csv")


if __name__ == "__main__":
    main()
