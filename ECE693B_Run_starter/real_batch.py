#!/usr/bin/env python3
"""real_batch.py -- blind run of a phaseless diffusion model over real P452 scans.
One fixed rule for every scan (no per-scan tuning, scene names not used):
  * input = envelope stack only (phaseless), processed exactly like the training data
  * model = average of K samples; detector peaks above T_MODEL (its equal-false-alarm threshold in simulation)
  * support = in how many of the K single samples a peak above T_SAMPLE lies within 0.5 m of that detection
Reference columns (not used for the guesses): coherent backprojection (needs phase) and envelope backprojection.
    python3 real_batch.py --scans DIR/*_raw.npz --run ddpm_envsj_v3 --cal 3.535 --h-ft 6.0
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from common import META, PIX_M, XS, YS, device
from envstack import AlignedStack
from eval_recon import DET_ARGS, DET_RUN, load_detector
from detector import peaks, score_maps
from p452_bp_dataset import to_model
from p452_training_grid import load_scan, process_on_training_grid
from train_ddpm import load_model

FT = 0.3048
T_COH, T_ENV = 0.46, 0.24      # equal-FA thresholds of the raw images, measured in simulation

ap = argparse.ArgumentParser()
ap.add_argument("--scans", nargs="+", required=True); ap.add_argument("--run", default="ddpm_envsj_v3")
ap.add_argument("--cal", type=float, default=3.535); ap.add_argument("--h-ft", type=float, default=6.0)
ap.add_argument("--k", type=int, default=32); ap.add_argument("--out", default="results/real_batch")
ap.add_argument("--t-model", type=float, default=None, help="threshold on the average (default: this model's sim equal-FA value)")
ap.add_argument("--t-sample", type=float, default=None, help="threshold on single samples for 'support'")
ap.add_argument("--w", type=float, default=0.0, help="classifier-free guidance weight (models trained with --cond-drop)")
args = ap.parse_args()
dev = device(); out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
model = load_model(Path("runs") / args.run, dev); align = AlignedStack(dev)
COND = model.cfg["cond"]
if COND not in ("ENVSj", "ENVSj+BPj"):
    raise SystemExit(f"{args.run} is conditioned on {COND}; this script feeds the envelope stack (+ coherent image)")
# equal-false-alarm thresholds measured in simulation (0.5 FA/scene): average of 32, single sample
SIM_T = {"ddpm_envsj_v3": (0.27, 0.46), "ddpm_envsjbpj_v3": (0.47, 0.43)}.get(args.run)
if SIM_T is None and (args.t_model is None or args.t_sample is None):
    raise SystemExit(f"no simulation thresholds known for {args.run}: pass --t-model and --t-sample")
SIM_T = SIM_T or (None, None)
T_MODEL = args.t_model if args.t_model is not None else SIM_T[0]
T_SAMPLE = args.t_sample if args.t_sample is not None else SIM_T[1]
print(f"{args.run}: input {COND}; thresholds average {T_MODEL}, single sample {T_SAMPLE}", flush=True)
det, _ = load_detector(dev, DET_RUN)


def det_peaks(img, thr, k=10):
    sm = score_maps(det, img.float(), DET_ARGS, dev)
    v, r, c = (a.cpu().numpy() for a in peaks(sm, k=k))
    return [[(float(s), float(XS[0] + cc * PIX_M), float(YS[0] + rr * PIX_M)) for s, rr, cc in zip(vi, ri, ci) if s >= thr]
            for vi, ri, ci in zip(v, r, c)]


summary = {}
for f in sorted(args.scans):
    t0 = time.time(); ts = Path(f).stem.replace("_raw", "").split("p452_")[-1]
    cube, p = load_scan(f, cal_offset_m=args.cal, h_radar_ft=args.h_ft)
    o = process_on_training_grid(cube, p)
    sl = np.asarray(META["slant_m"], float)                      # resample onto the training slant axis
    mag = np.stack([np.interp(sl, o["env_slant_m"], row) for row in np.abs(o["env_stack"])])
    stack = to_model(mag, slant_m=sl)
    bp, env = to_model(np.abs(o["bp"])), to_model(np.abs(o["env"]))
    y = align(torch.tensor(stack[None], device=dev))
    if COND == "ENVSj+BPj":                                     # coherent image as the 62nd channel
        y = torch.cat([y, torch.tensor(bp[None, None], device=dev)], 1)
    g = torch.Generator(device=dev).manual_seed(0)
    s = torch.cat([model.sample(y.expand(min(8, args.k - i), -1, -1, -1).contiguous(), g, steps=50, eta=1.0, w=args.w)
                   for i in range(0, args.k, 8)])
    mean = s.mean(0, keepdim=True)
    d_model = det_peaks(mean, T_MODEL)[0]
    d_samples = det_peaks(s, T_SAMPLE)
    guesses = []
    for sc, x, yy in d_model:
        sup = sum(any(np.hypot(x - x2, yy - y2) <= 0.5 for _, x2, y2 in ds) for ds in d_samples)
        guesses.append(dict(score=round(sc, 2), x_ft=round(x / FT, 1), range_ft=round(yy / FT, 1), support=f"{sup}/{args.k}"))
    t = lambda img, thr: [dict(score=round(a, 2), x_ft=round(b / FT, 1), range_ft=round(c / FT, 1))
                          for a, b, c in det_peaks(torch.tensor(img[None, None], device=dev), thr)[0]]
    summary[ts] = dict(run=args.run + (f" w={args.w:g}" if args.w else ""), cond=COND, t_model=T_MODEL, model=guesses, coherent=t(bp, T_COH), envelope=t(env, T_ENV))
    np.savez(out_dir / f"{ts}.npz", bp=bp, env=env, stack=stack, mean=mean[0, 0].cpu().numpy(),
             samples=s[:4, 0].cpu().numpy())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{ts}  {time.time() - t0:.0f}s  model: " +
          ("; ".join(f"({gg['x_ft']:+.1f}, {gg['range_ft']:.1f}) ft {gg['score']} [{gg['support']}]" for gg in guesses) or "nothing"),
          flush=True)
print("done")
