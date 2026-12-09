#!/usr/bin/env python3
"""
train_ddpm.py -- conditional diffusion (proposal Section 3): learn p(x | y), x = coherent BP, y = BPj / ENVj / ENVSj.

Baseline (Ho et al., 2020): predict the noise eps, linear schedule, y stacked as input channels.
    python train_ddpm.py --run ddpm_bpj_v3   --cond BPj
    python train_ddpm.py --run ddpm_envj_v3  --cond ENVj
    python train_ddpm.py --run ddpm_envsj_v3 --cond ENVSj               # envelope stack, 61 channels
Variants (all keep the same U-Net, data and 50k steps, so only the algorithm changes):
    --param v --schedule cosine --min-snr 5    v-prediction (Salimans & Ho, 2022), cosine schedule (Nichol &
                                              Dhariwal, 2021), Min-SNR loss weighting (Hang et al., 2023)
    --cond-drop 0.1                           drop y in 10% of batches, enabling classifier-free guidance
                                              (Ho & Salimans, 2022) at sampling time (w > 0)
    --residual reg_envsj_v3                   residual diffusion: a regression run gives the mean mu(y); the
                                              model learns p(x - mu | y, mu) (as CorrDiff, Mardani et al.)
    --param bridge --cond BPj                 InDI-style bridge (Delbracio & Milanfar, 2023): start from the
                                              corrupted image instead of noise; x_t = (1-t) x + t (y + s eps)
    python train_ddpm.py --run ddpm_envsj_res_v3 --cond ENVSj --residual reg_envsj_v3

Samplers (no retraining; see Diffusion.sample): DDIM with eta in [0, 1] (eta = 0 the probability-flow ODE,
eta = 1 ancestral, SDE-like), and the EDM Heun sampler with optional stochastic "churn" (Karras et al., 2022).

For evaluation code:  m = load_model("runs/ddpm_bpj_v3", dev);  x = m.sample(y, gen, steps=50, eta=0)
Rerun the same command to resume.
"""
import copy
import json
import math
from pathlib import Path

import torch

from common import RUNS, Run, autocast, base_parser, device, load_split, run_config, seed_all
from envstack import COND_CHANNELS, Conditioner
from unet import UNet, n_params


class Diffusion:
    """Variance-preserving diffusion with T discrete steps. param: what the network predicts (eps | v)."""

    def __init__(self, T=1000, schedule="linear", dev="cpu", param="eps", clip=1.0):
        if schedule == "linear":                                   # Ho et al. (2020)
            betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        else:                                                      # cosine (Nichol & Dhariwal, 2021)
            s = 0.008
            f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + s) / (1 + s) * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        self.T, self.param, self.clip = T, param, clip
        abar = torch.cumprod(1 - betas, 0)
        self.abar = abar.float().to(dev)                           # \bar alpha_t
        ab = abar.clamp(1e-12, 1 - 1e-12)
        self.logsig = (0.5 * torch.log((1 - ab) / ab)).float().to(dev)       # log sigma_t, increasing in t

    def q_sample(self, x0, t, eps):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def target(self, x0, eps, t):
        if self.param == "eps":
            return eps
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * eps - (1 - a).sqrt() * x0                # v

    def loss_weight(self, t, min_snr):
        """Min-SNR-gamma weighting, expressed for the eps or v target (Hang et al., 2023)."""
        if not min_snr:
            return 1.0
        a = self.abar[t]
        snr = a / (1 - a)
        w = snr.clamp(max=min_snr) / (snr if self.param == "eps" else snr + 1)
        return w[:, None, None, None]

    def split(self, out, x, a):
        """network output at x_t (abar = a) -> (x0, eps), x0 clipped to the data range."""
        if self.param == "eps":
            x0 = (x - (1 - a).sqrt() * out) / a.sqrt()
        else:
            x0 = a.sqrt() * x - (1 - a).sqrt() * out
        x0 = x0.clamp(-self.clip, self.clip)
        return x0, (x - a.sqrt() * x0) / (1 - a).sqrt()

    def t_of_sigma(self, sig):
        """continuous timestep for a noise level sigma (interpolated on the discrete schedule)."""
        ls = torch.log(torch.as_tensor(sig, device=self.abar.device)).reshape(1)
        i = torch.searchsorted(self.logsig, ls).clamp(1, self.T - 1)
        lo, hi = self.logsig[i - 1], self.logsig[i]
        return (i - 1 + (ls - lo) / (hi - lo)).clamp(0, self.T - 1)

    def _out(self, net, x, y, t, w, amp):
        """network output with classifier-free guidance: (1 + w) out(y) - w out(no y)."""
        B, dev = x.shape[0], x.device
        tt = t.float().reshape(-1).expand(B) if torch.is_tensor(t) else torch.full((B,), float(t), device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            if y is None:
                return net(x, tt).float()
            if not w:
                return net(torch.cat([x, y], 1), tt).float()
            o = net(torch.cat([torch.cat([x, y], 1), torch.cat([x, y * 0], 1)]), torch.cat([tt, tt])).float()
        oc, ou = o.chunk(2)
        return (1 + w) * oc - w * ou

    @torch.no_grad()
    def sample(self, net, y, steps=50, eta=0.0, generator=None, amp=True, n=1, sampler="ddim", churn=0.0, w=0.0):
        """y: (B, C, H, W) or None. Returns x0 estimates, shape (B, 1, H, W).
        ddim: eta = 0 deterministic (probability-flow ODE), eta = 1 ancestral (SDE-like).
        heun: EDM 2nd-order sampler on sigma = sqrt((1 - abar) / abar), rho = 7; churn > 0 adds noise
              back at each step (stochastic sampler, Karras et al. 2022, Alg. 2)."""
        B, dev = (y.shape[0] if y is not None else n), self.abar.device
        shape = (B, 1, 64, 64)
        if sampler == "heun":
            return self._heun(net, y, shape, steps, generator, amp, churn, w)
        x = torch.randn(shape, device=dev, generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        for i, t in enumerate(ts):
            a = self.abar[t]
            a_prev = self.abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=dev)
            x0, eps = self.split(self._out(net, x, y, t, w, amp), x, a)
            sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).sqrt()
            noise = torch.randn(shape, device=dev, generator=generator) if i + 1 < steps else 0
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * noise
        return x

    def _denoise(self, net, xh, y, sig, w, amp):
        """EDM denoiser D(x; sigma) built from the VP network: x_vp = x / sqrt(1 + sigma^2)."""
        a = torch.as_tensor(1.0 / (1.0 + sig ** 2), device=xh.device, dtype=torch.float32)
        x_vp = xh * a.sqrt()
        x0, _ = self.split(self._out(net, x_vp, y, self.t_of_sigma(sig), w, amp), x_vp, a)
        return x0

    def _heun(self, net, y, shape, steps, gen, amp, churn, w, rho=7.0, s_tmin=0.05, s_tmax=50.0, s_noise=1.003):
        dev = self.abar.device
        smin, smax = math.exp(self.logsig[0].item()), min(math.exp(self.logsig[-1].item()), 80.0)
        i = torch.arange(steps, dtype=torch.float64)
        sig = (smax ** (1 / rho) + i / (steps - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        sig = torch.cat([sig, torch.zeros(1, dtype=torch.float64)]).tolist()
        x = torch.randn(shape, device=dev, generator=gen) * sig[0]
        for k in range(steps):
            s, s_next = sig[k], sig[k + 1]
            g = min(churn / steps, math.sqrt(2) - 1) if s_tmin <= s <= s_tmax else 0.0
            sh = s * (1 + g)
            if g > 0:
                x = x + math.sqrt(sh ** 2 - s ** 2) * s_noise * torch.randn(shape, device=dev, generator=gen)
            d = (x - self._denoise(net, x, y, sh, w, amp)) / sh
            x_next = x + (s_next - sh) * d
            if s_next > 0:
                d2 = (x_next - self._denoise(net, x_next, y, s_next, w, amp)) / s_next
                x_next = x + (s_next - sh) * (d + d2) / 2
            x = x_next
        return x


class Bridge:
    """InDI-style bridge (Delbracio & Milanfar, 2023) from the corrupted image to the clean one:
    x_t = (1 - t) x0 + t (y + s eps), t in [0, 1]; the network predicts x0 from (x_t, y, t)."""

    def __init__(self, T=1000, noise=0.2, dev="cpu", clip=1.0):
        self.T, self.noise, self.clip, self.dev = T, noise, clip, dev

    def q_sample(self, x0, y1, t, eps):
        t = t[:, None, None, None]
        return (1 - t) * x0 + t * (y1 + self.noise * eps)

    @torch.no_grad()
    def sample(self, net, y, steps=50, eta=0.0, generator=None, amp=True, **_):
        """x_{t-d} = (d / t) x0_hat + (1 - d / t) x_t, from t = 1 down to 0 (InDI's update)."""
        dev = y.device
        x = y[:, :1] + self.noise * torch.randn(y[:, :1].shape, device=dev, generator=generator)
        ts = torch.linspace(1, 0, steps + 1, device=dev)
        for i in range(steps):
            t, t_next = ts[i], ts[i + 1]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                x0 = net(torch.cat([x, y], 1), (t * (self.T - 1)).expand(len(x))).float().clamp(-self.clip, self.clip)
            x = x0 if t_next == 0 else (t_next / t) * x + (1 - t_next / t) * x0
        return x


class Model:
    """A trained diffusion run, ready to reconstruct: handles the regression mean of residual runs."""

    def __init__(self, net, proc, cfg, dev, reg=None, scale=1.0):
        self.net, self.proc, self.cfg, self.reg, self.scale = net, proc, cfg, reg, scale

    def cond(self, y):
        """model condition and regression mean (residual runs) for a batch of inputs y."""
        if self.reg is None:
            return y, None
        with torch.autocast(y.device.type, dtype=torch.bfloat16, enabled=y.device.type == "cuda"):
            mu = self.reg(y).float().clamp(-1, 1)
        return torch.cat([y, mu], 1), mu

    @torch.no_grad()
    def sample(self, y, generator=None, **opts):
        yc, mu = self.cond(y)
        x = self.proc.sample(self.net, yc, generator=generator, **opts)
        return x if mu is None else (mu + self.scale * x).clamp(-1, 1)


def make_proc(cfg, dev, scale=1.0):
    clip = 1.0 if not cfg.get("residual") else 2.0 / scale        # residuals live in [-2, 2] / scale
    if cfg.get("param", "eps") == "bridge":
        return Bridge(cfg["T"], cfg.get("bridge_noise", 0.2), dev, clip)
    return Diffusion(cfg["T"], cfg["schedule"], dev, cfg.get("param", "eps"), clip)


def in_channels(cfg):
    return 1 + COND_CHANNELS.get(cfg["cond"], 0) + (1 if cfg.get("residual") else 0)


def load_model(run_dir, dev=None, use_ema=True):
    run_dir = Path(run_dir)
    dev = dev or device()
    cfg = run_config(run_dir)
    net = UNet(in_ch=in_channels(cfg), out_ch=1, base=cfg["base"], time_emb=True, dropout=cfg["dropout"]).to(dev)
    s = torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=False)
    net.load_state_dict(s["ema" if use_ema else "model"])
    reg, scale = None, 1.0
    if cfg.get("residual"):
        from train_regress import load_regress
        reg = load_regress(RUNS / cfg["residual"], dev)[0]
        scale = json.loads((run_dir / "residual.json").read_text())["scale"]
    return Model(net.eval(), make_proc(cfg, dev, scale), cfg, dev, reg, scale)


def load_ddpm(run_dir, dev=None, use_ema=True):
    """Backward-compatible: (net, process) for plain conditional runs."""
    m = load_model(run_dir, dev, use_ema)
    return m.net, m.proc


def psnr(a, b):
    """PSNR in the [-1, 1] model domain (peak-to-peak 2), per image."""
    mse = (a - b).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(4.0 / mse.clamp(min=1e-10))


def save_figure(path, y, xs, x0, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("input y", y), ("sample", xs), ("target BP", x0)] if y is not None else \
           [("sample", xs), ("example BP", x0)]
    n = min(8, xs.shape[0])
    fig, ax = plt.subplots(len(rows), n, figsize=(1.6 * n, 1.6 * len(rows)))
    for r, (name, im) in enumerate(rows):
        for j in range(n):
            a = ax[r, j]
            a.imshow(im[j].float().mean(0).cpu().numpy(), origin="lower", cmap="turbo", vmin=-1, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if j == 0:
                a.set_ylabel(name, fontsize=8)
    fig.suptitle(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close(fig)


@torch.no_grad()
def regress_all(reg, cond, bs=250):
    out = []
    for y in cond.batches(bs):
        with torch.autocast(y.device.type, dtype=torch.bfloat16, enabled=y.device.type == "cuda"):
            out.append(reg(y).float().clamp(-1, 1))
    return torch.cat(out)


def main():
    p = base_parser(__doc__.splitlines()[1])
    p.set_defaults(steps=50000, batch=64, lr=2e-4, eval_every=5000)
    p.add_argument("--cond", required=True, choices=list(COND_CHANNELS) + ["none"])
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--param", default="eps", choices=["eps", "v", "bridge"], help="network target")
    p.add_argument("--min-snr", type=float, default=0.0, help="Min-SNR-gamma loss weighting (0 = off)")
    p.add_argument("--cond-drop", type=float, default=0.0, help="probability of dropping y (for CFG)")
    p.add_argument("--residual", default="", help="regression run: learn x - mu(y) instead of x")
    p.add_argument("--bridge-noise", type=float, default=0.2, help="noise added to y at t = 1 (bridge)")
    p.add_argument("--target", default="BP", choices=["BP", "BPT"],
                   help="image the model learns to produce: BP (full scene) or BPT (targets only, no clutter)")
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--sample-steps", type=int, default=50, help="sampler steps for the periodic check")
    p.add_argument("--n-check", type=int, default=64, help="validation scenes in the periodic check")
    args = p.parse_args()
    if args.param == "bridge" and COND_CHANNELS.get(args.cond) != 1:
        raise SystemExit("the bridge needs a single-channel image input (BPj or ENVj)")
    dev = device()
    seed_all(args.seed)
    run = Run(args.run, args)
    cfg = run_config(run.dir)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cond = args.cond != "none"
    net = UNet(in_ch=in_channels(cfg), out_ch=1, base=args.base, time_emb=True, dropout=args.dropout).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    state = run.resume(net, opt, extra={"ema": ema})

    tr, _, _ = load_split("train", dev, [args.target])
    va, _, _ = load_split("val", dev, [args.target])
    va = va[: args.n_check]
    if cond:
        ytr = Conditioner(args.cond, "train", dev)
        yva = Conditioner(args.cond, "val", dev)(slice(0, args.n_check))
    reg, scale = None, 1.0
    if args.residual:                                          # regression mean, computed once on the GPU
        from train_regress import load_regress
        reg, rcond = load_regress(RUNS / args.residual, dev)
        if rcond != args.cond:
            raise SystemExit(f"{args.residual} was trained on {rcond}, not {args.cond}")
        mu_tr = regress_all(reg, ytr)
        scale = float((tr - mu_tr).std())
        (run.dir / "residual.json").write_text(json.dumps({"scale": scale, "reg": args.residual}))
        print(f"residual on {args.residual}: residual std {scale:.3f}", flush=True)
    proc = make_proc(cfg, dev, scale)
    model = Model(ema, proc, cfg, dev, reg, scale)
    print(f"diffusion cond={args.cond} param={args.param} schedule={args.schedule} min_snr={args.min_snr} "
          f"cond_drop={args.cond_drop} residual={args.residual or '-'}: {n_params(net) / 1e6:.1f}M params on {dev}",
          flush=True)
    gen = torch.Generator(device=dev).manual_seed(1234)            # same start noise at every check

    step = state.get("step", 0)
    if step == 0 and cond and yva.shape[1] == 1:
        run.log(_file="sample", step=0, psnr_mean=psnr(yva, va).mean().item(), what="input_y")
    net.train()
    while step < args.steps:
        idx = torch.randint(len(tr), (args.batch,), device=dev)
        f = (torch.rand(args.batch, device=dev) < 0.5)[:, None, None, None]   # left-right mirror
        if cond and not getattr(ytr, "can_flip", True):                      # two-pass input: no mirror
            f = torch.zeros_like(f)
        x0 = torch.where(f, tr[idx].flip(-1), tr[idx])
        y = None
        if cond:
            y = ytr(idx)
            y = torch.where(f, ytr.flip(y), y) if getattr(ytr, "can_flip", True) else y
            if args.cond_drop:
                keep = (torch.rand(args.batch, device=dev) >= args.cond_drop)[:, None, None, None]
                y = y * keep
        if args.residual:
            mu = torch.where(f, mu_tr[idx].flip(-1), mu_tr[idx])
            x0 = (x0 - mu) / scale
            y = torch.cat([y, mu], 1)
        eps = torch.randn_like(x0)
        if args.param == "bridge":
            tc = torch.rand(args.batch, device=dev)
            xt, target, tin, wgt = proc.q_sample(x0, y[:, :1], tc, eps), x0, tc * (args.T - 1), 1.0
        else:
            t = torch.randint(args.T, (args.batch,), device=dev)
            xt, target, tin = proc.q_sample(x0, t, eps), proc.target(x0, eps, t), t
            wgt = proc.loss_weight(t, args.min_snr)
        with autocast(args, dev):
            pred = net(torch.cat([xt, y], 1) if cond else xt, tin)
        loss = (wgt * (pred.float() - target).pow(2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for g in opt.param_groups:                                 # 1k-step warm-up
            g["lr"] = args.lr * min(1.0, (step + 1) / 1000)
        opt.step()
        step += 1
        d = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        if step % 100 == 0:
            run.log(step=step, loss=loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            if cond:
                xs = torch.cat([model.sample(yva[i:i + 32], gen, steps=args.sample_steps)
                                for i in range(0, len(va), 32)])
                run.log(_file="sample", step=step, psnr_mean=psnr(xs, va).mean().item(), what="ema_sample")
            else:
                xs = proc.sample(ema, None, args.sample_steps, generator=gen, n=16)
            save_figure(run.dir / f"samples_{step:07d}.png", yva if cond else None, xs, va,
                        f"{args.run}  step {step}  {args.sample_steps} steps")
            run.save(net, opt, extra={"ema": ema}, step=step)
            net.train()
        run.maybe_save(net, opt, args.ckpt_min, extra={"ema": ema}, step=step)
    run.save(net, opt, extra={"ema": ema}, step=step)
    print("done", flush=True)


if __name__ == "__main__":
    main()
