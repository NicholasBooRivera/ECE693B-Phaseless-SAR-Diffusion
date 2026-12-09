#!/usr/bin/env python3
"""real_demo.py -- run a trained diffusion model on a real P452 scan (phaseless input: envelope stack only).
    python3 real_demo.py --scan sar_p452_20261108_132047_raw.npz --run ddpm_envsj_v3 [--h-ft 5.5] [--k 32]
Writes results/real_<timestamp>_<run>.png/.npz: coherent BP, envelope BP, model average and samples, detector peaks."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from common import META, PIX_M, XS, YS, device
from envstack import AlignedStack
from eval_recon import DET_ARGS, DET_RUN, load_detector
from detector import peaks, score_maps
from p452_bp_dataset import to_model
from p452_training_grid import load_scan, process_on_training_grid
from train_ddpm import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--scan", required=True); ap.add_argument("--run", default="ddpm_envsj_v3")
ap.add_argument("--h-ft", type=float, default=5.5); ap.add_argument("--k", type=int, default=32)
ap.add_argument("--thr", type=float, default=0.27, help="detector threshold (0.27 = this model's equal-FA threshold)")
args = ap.parse_args()
dev = device(); torch.manual_seed(0)
cube, p = load_scan(args.scan, h_radar_ft=args.h_ft)
out = process_on_training_grid(cube, p)
assert np.allclose(out["env_slant_m"], META["slant_m"], atol=1e-3), "slant axis differs from training"
stack = to_model(np.abs(out["env_stack"]), slant_m=out["env_slant_m"])
bp, env = to_model(np.abs(out["bp"])), to_model(np.abs(out["env"]))
m = load_model(RUNS_DIR := Path("runs") / args.run, dev)
cond = m.cfg["cond"]
y = AlignedStack(dev)(torch.tensor(stack[None], device=dev))
if cond == "ENVSj+BPj":
    y = torch.cat([y, torch.tensor(bp[None, None], device=dev)], 1)
elif cond != "ENVSj":
    raise SystemExit(f"{args.run} is conditioned on {cond}; this demo feeds the envelope stack")
g = torch.Generator(device=dev).manual_seed(0)
s = torch.cat([m.sample(y.expand(min(8, args.k - i), -1, -1, -1).contiguous(), g, steps=50, eta=1.0)
               for i in range(0, args.k, 8)])
mean = s.mean(0, keepdim=True)
det, _ = load_detector(dev, DET_RUN)
imgs = {"coherent BP (needs phase)": torch.tensor(bp[None, None], device=dev),
        "envelope BP (phaseless)": torch.tensor(env[None, None], device=dev),
        f"model average of {args.k}": mean, "sample 1": s[:1], "sample 2": s[1:2], "sample 3": s[2:3]}
res = {}
for k, v in imgs.items():
    sm = score_maps(det, v.float(), DET_ARGS, dev)
    pv, pr, pc = (a[0].cpu().numpy() for a in peaks(sm, k=5))
    res[k] = [(float(a), float(XS[0] + c * PIX_M), float(YS[0] + r * PIX_M)) for a, r, c in zip(pv, pr, pc)]
ts = Path(args.scan).stem.replace("_raw", "").split("p452_")[-1]
Path("results").mkdir(exist_ok=True)
np.savez(f"results/real_{ts}_{args.run}.npz", bp=bp, env=env, stack=stack, samples=s[:, 0].cpu().numpy())
(Path("results") / f"real_{ts}_{args.run}_peaks.json").write_text(json.dumps(res, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, len(imgs), figsize=(3.1 * len(imgs), 3.6))
ext = [XS[0] / 0.3048, XS[-1] / 0.3048, YS[0] / 0.3048, YS[-1] / 0.3048]
for ax, (k, v) in zip(axs, imgs.items()):
    ax.imshow(v[0, 0].float().cpu().numpy(), cmap="gray", vmin=-1, vmax=1, origin="lower", extent=ext)
    for sc, x, yy in res[k]:
        if sc >= args.thr:
            ax.plot(x / 0.3048, yy / 0.3048, "o", mfc="none", mec="r", ms=12, mew=1.5)
    ax.plot(0, 10, "+", color="c", ms=14, mew=1.5)
    ax.set_title(k, fontsize=9); ax.set_xlabel("cross-range [ft]")
axs[0].set_ylabel("ground range [ft]")
fig.suptitle(f"Real P452 scan {ts}: one ISO at 10 ft, centre (cyan +); red = detector peaks above {args.thr}", fontsize=10)
fig.tight_layout(); fig.savefig(f"results/real_{ts}_{args.run}.png", dpi=130)
for k, v in res.items():
    print(f"{k:28s} " + "  ".join(f"{sc:.2f}@({x/0.3048:+.1f},{yy/0.3048:.1f})ft" for sc, x, yy in v[:3]))
