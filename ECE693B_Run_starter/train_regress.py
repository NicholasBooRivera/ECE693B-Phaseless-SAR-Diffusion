#!/usr/bin/env python3
"""
train_regress.py -- regression baseline (plan step 2): the shared U-Net maps y -> BP in one pass.

    python train_regress.py --run reg_bpj_v3  --cond BPj  --steps 8000
    python train_regress.py --run reg_envj_v3 --cond ENVj --steps 8000
    python train_regress.py --run reg_envsj_v3 --cond ENVSj --steps 8000   # envelope stack, 61 channels
Rerun the same command to resume. Score with:  python eval_recon.py --methods reg:reg_bpj_v3 reg:reg_envj_v3
(reg_bpj / reg_envj are the v2 runs: score them with P452_DATA=v2.)

Same backbone as the diffusion model (unet.py, no time embedding), trained with MSE, so it estimates the
conditional MEAN E[BP | y]: the best possible PSNR for a single output, but blurred wherever y is
ambiguous. That is exactly the comparison the diffusion model has to win on detail and detection.
Validation every --eval-every steps on all 500 val scenes: PSNR and skill (1 - MSE / MSE of the average
training image); best.pt keeps the lowest validation MSE.
"""
from pathlib import Path

import numpy as np
import torch

from common import Run, autocast, base_parser, device, load_split, run_config, seed_all
from envstack import COND_CHANNELS, Conditioner
from unet import UNet, n_params


def load_regress(run_dir, dev, best=True):
    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    net = UNet(in_ch=COND_CHANNELS[cfg["cond"]], out_ch=1, base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    s = torch.load(run_dir / ("best.pt" if best else "ckpt.pt"), map_location=dev, weights_only=False)
    net.load_state_dict(s["model"])
    return net.eval(), cfg["cond"]


@torch.no_grad()
def predict(net, cond, args, dev, bs=250):
    """cond: a Conditioner (whole split, batched) -> (N, 1, 64, 64) predictions."""
    net.eval()
    out = []
    for y in cond.batches(bs):
        with autocast(args, dev):
            out.append(net(y).float().clamp(-1, 1))
    return torch.cat(out)


def main():
    p = base_parser(__doc__.splitlines()[1])
    p.set_defaults(steps=15000)
    p.add_argument("--cond", required=True, choices=list(COND_CHANNELS))
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--loss", default="mse", choices=["mse", "l1"])
    args = p.parse_args()
    dev = device()
    seed_all(args.seed)
    run = Run(args.run, args)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    net = UNet(in_ch=COND_CHANNELS[args.cond], out_ch=1, base=args.base, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)))
    state = run.resume(net, opt, extra={"sched": sched})
    print(f"regression {args.cond} -> BP: {n_params(net) / 1e6:.1f}M params on {dev}", flush=True)

    tr, _, _ = load_split("train", dev, ["BP"])
    va, _, _ = load_split("val", dev, ["BP"])
    ytr, yva = Conditioner(args.cond, "train", dev), Conditioner(args.cond, "val", dev)
    mse0 = (tr.mean(0, keepdim=True) - va).pow(2).mean().item()                  # average-image MSE
    step, best = state.get("step", 0), state.get("best", float("inf"))
    net.train()
    while step < args.steps:
        idx = torch.randint(len(tr), (args.batch,), device=dev)
        x0, y = tr[idx], ytr(idx)
        f = (torch.rand(args.batch, device=dev) < 0.5)[:, None, None, None]     # left-right mirror
        x0, y = torch.where(f, x0.flip(-1), x0), torch.where(f, ytr.flip(y), y)
        with autocast(args, dev):
            pred = net(y)
        d = pred.float() - x0
        loss = d.pow(2).mean() if args.loss == "mse" else d.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 100 == 0:
            run.log(step=step, loss=loss.item(), lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            xv = predict(net, yva, args, dev)
            mse = (xv - va).pow(2).flatten(1).mean(1)
            m = mse.mean().item()
            run.log(_file="val", step=step, mse=m, psnr=(10 * torch.log10(4 / mse)).mean().item(),
                    skill=1 - m / mse0)
            if m < best:
                best = m
                run.save(net, path=run.dir / "best.pt", step=step, mse=best)
            run.save(net, opt, extra={"sched": sched}, step=step, best=best)
            net.train()
        run.maybe_save(net, opt, args.ckpt_min, extra={"sched": sched}, step=step, best=best)
    print(f"done: best val MSE {best:.4f} (skill {1 - best / mse0:.3f})", flush=True)


if __name__ == "__main__":
    main()
