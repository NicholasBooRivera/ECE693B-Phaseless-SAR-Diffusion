#!/usr/bin/env python3
"""
xr_check.py -- why are bright targets missed? Right range but wrong cross-range, or not there at all?

    python3 xr_check.py --ddpm "ddpm_envsj_v3@eta=1,k=32"      # A100 (needs that sample cache)
    python3 xr_check.py                                         # true image + raw inputs only

For every present target with true SCR above --scr (default 15 dB), in each reconstruction, look at the
detector peaks above the oracle threshold T (same detector, labels and T as eval_recon / scr_breakdown) and
classify the target:
  hit          a peak within the target's footprint radius R (the eval's hit rule)
  wrong x      no hit, but a peak at the right ground range (|d_row| <= R) with cross-range off by more than R
  wrong range  no hit, a peak in the right cross-range column band (|d_col| <= R) but the wrong range
  nothing      no peak above T anywhere near that range or column
Peaks that hit ANOTHER present target are ignored, so a neighbour can't be mistaken for a shifted copy.
Rows = ground range, columns = cross-range (x = 0 is the rail centre line).

Output: table on stdout, results/xr_check_<data>_val.csv, results/xr_check_<data>_val.png
(cross-range offsets of "wrong x" peaks, plus example scenes of bright targets missed by the first model).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import CHANNELS, DATA, PIX_M, RUNS, XS, YS, device, load_split, target_pixels
from detector import match, peaks, score_maps, visible
from eval_recon import DET_ARGS, DET_RUN, detection, load_detector

CATS = ["hit", "wrong x", "wrong range", "nothing"]


def classify(score, row, col, targets, scr, T, scr_min):
    """-> list of dicts, one per bright target: category, d_col of the closest right-range peak [px], ..."""
    rc, present = target_pixels(targets.cpu().numpy())
    rad = np.maximum(3.0, (targets[..., 7].cpu().numpy() / 2 + 0.20) / PIX_M)
    out = []
    for b in range(score.shape[0]):
        keep = score[b] >= T
        pr, pc = row[b][keep].astype(float), col[b][keep].astype(float)
        idx = np.flatnonzero(present[b])
        # drop peaks that hit any present target other than the one being examined
        hits_any = [np.hypot(pr - rc[b, j, 0], pc - rc[b, j, 1]) <= rad[b, j] for j in idx]
        for n, j in enumerate(idx):
            if not np.isfinite(scr[b, j]) or scr[b, j] <= scr_min:
                continue
            others = np.zeros(len(pr), bool)
            for m_, h in enumerate(hits_any):
                if m_ != n:
                    others |= h
            dr, dc = pr - rc[b, j, 0], pc - rc[b, j, 1]
            R = rad[b, j]
            own = np.hypot(dr, dc) <= R
            rec = dict(scene=b, tgt=j, scr=float(scr[b, j]), x=float(XS[0] + rc[b, j, 1] * PIX_M),
                       R=float(R), d_col=np.nan, x_peak=np.nan)
            if own.any():
                rec["cat"] = "hit"
            else:
                ok = ~others
                rr = ok & (np.abs(dr) <= R)
                cc = ok & (np.abs(dc) <= R)
                if rr.any():
                    k = np.flatnonzero(rr)[np.abs(dc[rr]).argmin()]
                    rec.update(cat="wrong x", d_col=float(dc[k]), x_peak=float(XS[0] + pc[k] * PIX_M))
                elif cc.any():
                    rec["cat"] = "wrong range"
                else:
                    rec["cat"] = "nothing"
            out.append(rec)
    return out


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
    ap.add_argument("--ddpm", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--scr", type=float, default=15.0, help="only targets with true SCR above this [dB]")
    ap.add_argument("--equal-fa", action="store_true", help="give each method its own threshold, set so its false alarms per scene equal the true image's at T (fair to smooth / low-contrast outputs)")
    args = ap.parse_args()
    dev = device()
    x, targets, cache = load_split("val", dev, CHANNELS)
    img = {ch: x[:, j:j + 1] for j, ch in enumerate(CHANNELS)}
    gt = img["BP"]
    scr = np.asarray(cache["scr"], np.float64)
    det, det_labels = load_detector(dev, DET_RUN)
    det_t = targets if det_labels == "nominal" else load_split("val", dev, ["BP"], det_labels)[1]
    vis = visible(gt, targets, cache.get("scr"))
    T = detection(det, gt, det_t, vis, dev)["thr@0.5"]

    recs = {"true image": gt, "input BPj (coherent)": img["BPj"]}
    out_dir = RUNS / "eval" / f"{DATA}_val"
    model_names = []
    for spec in args.ddpm:
        p = out_dir / f"ddpm_{spec}_k{args.k}.npy"
        if not p.exists():
            print(f"skip {spec}: {p.name} not found"); continue
        s = torch.tensor(np.load(p).astype(np.float32), device=dev)
        tag = spec_tag(spec)
        recs[f"{tag} 1 sample"] = s[:, 0]
        recs[f"{tag} mean{args.k}"] = s.mean(1)
        model_names += [f"{tag} mean{args.k}", f"{tag} 1 sample"]
        del s

    results, maps, fa_ref, thr = {}, {}, None, {}
    for name, rec in recs.items():
        sm = score_maps(det, rec, DET_ARGS, dev)
        pk = peaks(sm)
        m = match(*pk, det_t, DET_ARGS.radius, vis, footprint=DET_ARGS.match == "footprint")
        t = T if (fa_ref is None or not args.equal_fa) else thr_for_fa(m, fa_ref)
        if fa_ref is None:
            fa_ref = float(((m["score"] >= T) & ~m["hit"]).sum() / m["n_scenes"])
        thr[name] = t
        v, r, c = (a.cpu().numpy() for a in pk)
        results[name] = classify(v, r, c, det_t, scr, t, args.scr)
        maps[name] = rec[:, 0].float().cpu().numpy()

    n = len(next(iter(results.values())))
    print(f"\nBright targets (true SCR > {args.scr:g} dB): {n}.  " + (f"Each method at its own threshold t giving {fa_ref:.2f} false alarms/scene (true image at T)" if args.equal_fa else f"Detector peaks above oracle threshold T={T:.3f}"))
    w = max(map(len, results))
    print(f"{'':{w}s} " + " ".join(f"{c:>12s}" for c in CATS) + "   median |dx| of 'wrong x' [m]   toward centre")
    rows = []
    for name, rs in results.items():
        cat = np.array([r["cat"] for r in rs])
        frac = [float((cat == c).mean()) for c in CATS]
        wx = [r for r in rs if r["cat"] == "wrong x"]
        dx = np.abs([r["d_col"] * PIX_M for r in wx]) if wx else np.array([np.nan])
        toward = float(np.mean([abs(r["x_peak"]) < abs(r["x"]) for r in wx])) if wx else np.nan
        rows.append((name, frac, float(np.median(dx)), toward, len(wx)))
        print(f"{name:{w}s} " + " ".join(f"{f:12.2f}" for f in frac) +
              f"   {np.median(dx):10.2f} (n={len(wx)})          {toward:5.2f}   t={thr[name]:.3f}")
    print("toward centre = fraction of 'wrong x' peaks closer to the rail centre line (x=0) than the target")

    SUF = "_eqfa" if args.equal_fa else ""
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    with open(res / f"xr_check_{DATA}_val{SUF}.csv", "w") as f:
        f.write("method," + ",".join(CATS) + ",median_abs_dx_m,frac_toward_centre,n_wrong_x\n")
        for name, frac, mdx, tw, nwx in rows:
            f.write(f"{name}," + ",".join(f"{v:.4f}" for v in frac) + f",{mdx:.4f},{tw:.4f},{nwx}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        focus = model_names[0] if model_names else "input BPj (coherent)"
        miss = [r for r, g in zip(results[focus], results["true image"]) if r["cat"] != "hit" and g["cat"] == "hit"]
        miss = sorted(miss, key=lambda r: -r["scr"])[:4]
        show = ["true image", "input BPj (coherent)"] + model_names
        ncol = len(show)
        nrow = 1 + len(miss)
        fig = plt.figure(figsize=(2.6 * ncol, 2.6 * nrow))
        ax0 = fig.add_subplot(nrow, 1, 1)
        bins = np.linspace(-3, 3, 31)
        for name, rs in results.items():
            d = [r["d_col"] * PIX_M for r in rs if r["cat"] == "wrong x"]
            if d:
                ax0.hist(d, bins=bins, histtype="step", lw=1.8, label=f"{name} (n={len(d)})")
        ax0.set_xlabel("cross-range offset of the right-range peak, peak - target [m]")
        ax0.set_ylabel("targets")
        ax0.set_title(f"'wrong x' misses of bright targets (SCR > {args.scr:g} dB)")
        ax0.legend(fontsize=7)
        ext = [XS[0] - PIX_M / 2, XS[-1] + PIX_M / 2, YS[0] - PIX_M / 2, YS[-1] + PIX_M / 2]
        for i, r in enumerate(miss):
            for j, name in enumerate(show):
                ax = fig.add_subplot(nrow, ncol, (i + 1) * ncol + j + 1)
                ax.imshow(maps[name][r["scene"]], cmap="gray", vmin=-1, vmax=1, origin="lower", extent=ext)
                rc, _ = target_pixels(det_t[r["scene"]].cpu().numpy())
                ty = YS[0] + rc[r["tgt"], 0] * PIX_M
                ax.add_patch(plt.Circle((r["x"], ty), r["R"] * PIX_M, fill=False, color="r", lw=1.2))
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(name, fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"scene {r['scene']}\nSCR {r['scr']:.0f} dB", fontsize=8)
        fig.tight_layout()
        fig.savefig(res / f"xr_check_{DATA}_val{SUF}.png", dpi=130)
        print("->", res / f"xr_check_{DATA}_val{SUF}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
