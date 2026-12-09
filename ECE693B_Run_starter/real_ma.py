#!/usr/bin/env python3
"""
real_ma.py -- blind run on the real Nov 16 two-direction pairs (N_xxx with W_xxx), phaseless only.

    P452_DATA=v4ma python3 real_ma.py --scans real_scans_nov16 --two ddpm_envsj2_v4ma --one ddpm_envsj_v3

For each pair: the TWO-direction model (both phaseless stacks in), the ONE-direction model on pass 1, and
the ONE-direction model on both passes with detector score maps fused (late fusion). Every image goes to
the same detector; detections are peaks above each method's equal-false-alarm threshold from ma_eval.py's
CSV (simulation, 0.5 false alarms / scene). Positions are in the drawing's world frame (ft).
Scoring against the drawing's three ISO positions comes after detection and does not influence it.

Writes results/real_ma/summary.json, real_ma.png.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common import RUNS, device
from detector import peaks, score_maps
from envstack import AlignedStack
from eval_recon import DET_ARGS, DET_RUN, load_detector
from ma_common import GX_FT, GY_FT, ISO_FT, process_pass, sample_mean, score_vs_iso
from prep_cache import to_pass1
from train_ddpm import load_model

PAIRS = {"BBB": ("20261116_183250", "20261116_194427"), "BTE": ("20261116_183820", "20261116_194736"),
         "ETB": ("20261116_184744", "20261116_194915"), "TEB": ("20261116_185910", "20261116_195218")}


def thresholds(path):
    t = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            t[row["method"]] = float(row["threshold"])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", default="real_scans_nov16")
    ap.add_argument("--two", default="ddpm_envsj2_v4ma")
    ap.add_argument("--one", default="ddpm_envsj_v3")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--csv", default="results/ma_eval_v4ma_val.csv")
    args = ap.parse_args()
    dev = device()
    T = thresholds(args.csv)
    t_two, t_one, t_late = (T[f"TWO-direction model, mean{args.k}"], T[f"ONE-direction model, pass 1, mean{args.k}"],
                            T[f"ONE-direction model, both (late fusion), mean{args.k}"])
    det, _ = load_detector(dev, DET_RUN)
    align = AlignedStack(dev)
    one, two = load_model(RUNS / args.one, dev), load_model(RUNS / args.two, dev)
    sc = Path(args.scans)

    def smap(img):
        return score_maps(det, torch.tensor(np.asarray(img, np.float32)[None, None], device=dev), DET_ARGS, dev)

    def dets(sm, thr):
        v, r, c = (a[0].cpu().numpy() for a in peaks(sm, k=10))
        return [(float(GX_FT[cc]), float(GY_FT[rr]), float(s)) for s, rr, cc in zip(v, r, c) if s >= thr]

    out, imgs = {}, {}
    for pair, (tn, tw) in PAIRS.items():
        miss = [t for t in (tn, tw) if not (sc / f"sar_p452_{t}_raw.npz").exists()]
        if miss:
            print(f"{pair}: skipped, missing {miss} in {sc}", flush=True)
            continue
        pN = process_pass(sc / f"sar_p452_{tn}_raw.npz")
        pW = process_pass(sc / f"sar_p452_{tw}_raw.npz")
        yN = align(torch.tensor(pN["stack"][None], device=dev))
        yW = align(torch.tensor(pW["stack"][None], device=dev))
        y2 = torch.cat([yN, yW.transpose(-1, -2).flip(-1)], 1)
        m2 = sample_mean(two, y2, args.k).mean(0)
        m1N = sample_mean(one, yN, args.k).mean(0)
        m1W = sample_mean(one, yW, args.k).mean(0)
        sN, sW = smap(m1N), smap(m1W)
        res = {"TWO-direction model": dets(smap(m2), t_two),
               "ONE-direction model, pass 1": dets(sN, t_one),
               "ONE-direction model, late fusion": dets(torch.maximum(sN, to_pass1(sW)), t_late)}
        out[pair] = {k: dict(detections_ft=[(round(x, 1), round(y, 1), round(s, 2)) for x, y, s in v],
                             **score_vs_iso([(x, y) for x, y, _ in v])) for k, v in res.items()}
        imgs[pair] = dict(two=m2, oneN=m1N, oneW=to_pass1(m1W), bpN=pN["bp"], bpW=to_pass1(pW["bp"]))
        print(pair, {k: (q["hits"], q["extras"]) for k, q in out[pair].items()}, flush=True)

    res_dir = Path(__file__).resolve().parent / "results" / "real_ma"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("bpN", "coherent BP, pass 1 (reference)"), ("bpW", "coherent BP, pass 2 (reference)"),
            ("oneN", "one-direction model, pass 1"), ("oneW", "one-direction model, pass 2"),
            ("two", "TWO-direction model")]
    done = [p for p in PAIRS if p in imgs]
    fig, axs = plt.subplots(len(done), len(cols), figsize=(3.0 * len(cols), 3.0 * len(done)), squeeze=False)
    ext = [GX_FT[0], GX_FT[-1], GY_FT[0], GY_FT[-1]]
    for i, pair in enumerate(done):
        for j, (key, title) in enumerate(cols):
            ax = axs[i, j]
            ax.imshow(imgs[pair][key], cmap="gray", vmin=-1, vmax=1, origin="lower", extent=ext)
            ax.plot(ISO_FT[:, 0], ISO_FT[:, 1], "+", color="c", ms=10, mew=1.3)
            if key == "two":
                for x, y, s in out[pair]["TWO-direction model"]["detections_ft"]:
                    ax.plot(x, y, "o", mfc="none", mec="r", ms=11, mew=1.4)
            if i == 0: ax.set_title(title, fontsize=8)
            if j == 0: ax.set_ylabel(f"{pair}\ny [ft]")
    fig.suptitle("Nov 16 two-direction pairs, phaseless; cyan + = ISO positions from the drawing, red = detections",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(res_dir / "real_ma.png", dpi=120)
    print("->", res_dir)


if __name__ == "__main__":
    main()
