#!/usr/bin/env python3
"""
eval_recon.py -- one scorecard for every reconstruction method (proposal Section 4, plan step 4).

    python eval_recon.py --methods oracle mean shuffle input:BPj input:ENVj input:BPT
    python eval_recon.py --methods reg:reg_bpj_v3 reg:reg_envj_v3
    python eval_recon.py --methods ddpm:ddpm_bpj_v3_cloud --k 8
    python eval_recon.py --methods "ddpm:ddpm_envsj_v3@sampler=heun,steps=18,churn=40" "ddpm:ddpm_bpj_v3@eta=1,k=32"
    $env:P452_DATA="v2"; python eval_recon.py --table     # the v2 scorecard (v2 runs: reg_bpj, ddpm_bpj_cloud, ...)
    python eval_recon.py --table                          # print the table of everything scored so far
    python eval_recon.py --methods "rw:ddpm_envsj_v3@eta=1,k=32"   # re-weight cached samples by envelope-stack
                                                          # consistency (consistency.py): /best, /wmean_tau<t>

Methods: oracle (true BP), mean (average training BP, ignores the input), shuffle (true BP of another
scene: a realistic but unrelated image, the chance level for detection), input:<BPj|ENVj> (the degraded
image as is; v3 also input:BPT, the clutter-free target-only image), reg:<run> (regression U-Net), ddpm:<run> (scored twice: one sample "/s1", and the mean of
--k samples "/meanK", plus "/mean4", "/mean16", ... for every power of two below K).
Sampler options after "@": sampler=ddim|heun, steps, eta (ddim: 0 = ODE, 1 = ancestral), churn (heun), w (classifier-free
guidance), k (samples). Defaults: ddim, 50 steps, eta 0, w 0. Every result records the run's recipe and the sampler.
rw:<ddpm spec> (needs that ddpm spec scored first, so its samples are cached): scores each cached sample by how well
the envelope stack it implies matches the measured ENVSj, then keeps the most consistent sample ("/best") or a
softmax-weighted mean ("/wmean_tau<t>", t = 0.002, 0.005, 0.01; large t -> the plain mean). No GPU or retraining.

Why these metrics: every BP image shares the same bright antenna-footprint fan, so whole-image PSNR is
dominated by it and the average training image alone scores ~18.3 dB. Each image metric is therefore
also given as a SKILL relative to that average image: 1 - MSE(method) / MSE(mean image). 0 = no better
than ignoring the input, 1 = perfect, < 0 = worse than the average image.
  fan_gain_db PSNR inside the illuminated fan minus the mean image's (p452_metrics.psnr_gain_over_floor)
  skill       whole image
  tgt_skill   5x5 patches around true targets only
  rng_skill   range profile (mean over columns, per row): what a phaseless envelope can carry
  xr_skill    cross-range profile (mean over rows, per column): what it cannot
              (both after removing each image's overall level, so they measure shape, not brightness)
Detection uses the BP-trained detector of the data version (DET_RUN: v2 det_bp, v3 det_bp_v3) on each reconstruction:
  cpm, pd@0.5         all targets, as in detector.py
  cpm_vis, pd_vis@0.5 visible targets (v3: true SCR > 6 dB; v2: rank >= 0.95 in true BP)
  pd_vis@T, fa@T      at the oracle's 0.5-FA threshold held fixed: fa@T above the oracle's 0.5 means
                      invented targets (hallucination), pd_vis@T below it means lost targets
  unc_corr            ddpm meanK only: correlation of per-pixel sample spread with per-pixel error
Results: runs/eval/<data>_<split>/<method>.json, samples cached as .npy (git-ignored).
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from p452_metrics import fan_mask
from common import CHANNELS, DATA, META, RUNS, device, load_split, run_config, target_pixels
from detector import match, peaks, froc, score_maps, visible
from unet import UNet

DET_ARGS = SimpleNamespace(amp="bf16", radius=3.0, match="footprint")
DET_RUN = {"v2": "det_bp", "v3": "det_bp_v3a", "v4ma": "det_bp_v3a"}[DATA]    # BP-trained detector (v3: apparent-position labels, A0)


# ------------------------------------------------------------------------------------------ image metrics
def psnr(a, b):
    mse = (a - b).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(4.0 / mse.clamp(min=1e-10))


def ssim(a, b, win=11, sigma=1.5, L=2.0):
    g = torch.exp(-(torch.arange(win, device=a.device) - win // 2).float() ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None]
    f = lambda x: F.conv2d(x, w)
    mu_a, mu_b = f(a), f(b)
    saa, sbb, sab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return s.flatten(1).mean(1)


def target_mask(targets, half=2, size=64):
    rc, present = target_pixels(targets)
    r, c = rc[..., 0].round().long(), rc[..., 1].round().long()
    g = torch.arange(size, device=targets.device)
    mr = ((g[None, None, :] - r[..., None]).abs() <= half) & present[..., None]
    mc = ((g[None, None, :] - c[..., None]).abs() <= half)
    return (mr[..., :, None] & mc[..., None, :]).any(1, keepdim=True).float()     # (B, 1, H, W)


def boot_ci(num, den, n=1000, seed=0):
    """95% bootstrap interval over scenes of 1 - sum(num) / sum(den)."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(num), (n, len(num)))
    s = 1 - num[i].sum(1) / den[i].sum(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def image_metrics(x, gt, mean_img, tmask):
    """x, gt: (N, 1, H, W). Skills are against the mean training image."""
    out = {"psnr": psnr(x, gt).mean().item(), "ssim": ssim(x, gt).mean().item()}
    # Nick's p452_metrics convention: PSNR inside the illuminated fan minus the mean-image floor (dB)
    fan = torch.tensor(fan_mask(), device=x.device)
    fmse = lambda a: (a - gt)[..., fan].pow(2).mean().item()
    out["fan_gain_db"] = 10 * np.log10(fmse(mean_img.expand_as(gt)) / max(fmse(x), 1e-12))
    m = mean_img.expand_as(gt)
    def sk(name, f, w=None):
        e = (f(x) - f(gt)).pow(2); e0 = (f(m) - f(gt)).pow(2)
        if w is not None:
            e, e0 = e * w, e0 * w
        num, den = e.flatten(1).sum(1).cpu().numpy(), e0.flatten(1).sum(1).cpu().numpy()
        out[name] = float(1 - num.sum() / den.sum())
        out[name + "_ci"] = boot_ci(num, den)
    sk("skill", lambda v: v)
    sk("tgt_skill", lambda v: v, tmask)
    dc = lambda v: v.mean((-1, -2), keepdim=True)  # per-image level removed: profiles = shape only
    sk("rng_skill", lambda v: (v - dc(v)).mean(-1))  # (N, 1, H): one value per range row
    sk("xr_skill", lambda v: (v - dc(v)).mean(-2))   # (N, 1, W): one value per cross-range column
    return out


# ------------------------------------------------------------------------------------------ detection
def load_detector(dev, run=DET_RUN):
    """-> (net, labels): the detector and the label definition it was trained on (nominal | apparent)."""
    cfg = run_config(RUNS / run)
    net = UNet(in_ch=1, out_ch=1, base=cfg["base"]).to(dev)
    net.load_state_dict(torch.load(RUNS / run / "best.pt", map_location=dev, weights_only=False)["model"])
    return net.eval(), cfg.get("labels", "nominal")


def detection(det, x, targets, vis, dev, t_fixed=None):
    s = score_maps(det, x, DET_ARGS, dev)
    v, r, c = peaks(s)
    m = match(v, r, c, targets, DET_ARGS.radius, vis, footprint=DET_ARGS.match == "footprint")
    res = froc(m)
    out = {k: res[k] for k in ("cpm", "pd@0.5", "empty_fire@0.5") if k in res}
    out.update({k: res.get(k, float("nan")) for k in ("cpm_vis", "pd_vis@0.5")})
    nv = max(res.get("n_visible", 0), 1)
    p = out["pd_vis@0.5"]
    out["pd_vis@0.5_ci"] = [p - 1.96 * np.sqrt(p * (1 - p) / nv), p + 1.96 * np.sqrt(p * (1 - p) / nv)]
    out["thr@0.5"] = res["thr@0.5"]
    if t_fixed is not None:                          # oracle threshold held fixed
        vis_t = m["tgt_vis"] > 0.5
        out["pd_vis@T"] = float((m["tgt_best"][vis_t] >= t_fixed).mean())
        out["fa@T"] = float(((m["score"] >= t_fixed) & ~m["hit"]).sum() / m["n_scenes"])
    return out


# ------------------------------------------------------------------------------------------ methods
def cond_input(cond, img, split, dev):
    """The model input for a whole split: an image channel, or the delay-aligned envelope stack
    (a Conditioner: y[i:j] aligns only that slice; the whole val stack at once would need 2 GB)."""
    if cond.startswith("ENVSj"):
        from envstack import Conditioner
        torch.cuda.empty_cache()
        return Conditioner(cond, split, dev)
    return img[cond]


SAMPLER = {"sampler": "ddim", "steps": 50, "eta": 0.0, "churn": 0.0, "w": 0.0}
RECIPE = ("cond", "target", "param", "schedule", "min_snr", "cond_drop", "residual", "bridge_noise", "steps")


def parse_spec(arg, k):
    """"run@sampler=heun,steps=18,k=32" -> (run, sampler options, k)."""
    run, _, spec = arg.partition("@")
    opts = dict(SAMPLER)
    for kv in filter(None, spec.split(",")):
        key, _, v = kv.partition("=")
        if key == "k":
            k = int(v)
        elif key == "sampler":
            opts[key] = v
        elif key in opts:
            opts[key] = int(v) if key == "steps" else float(v)
        else:
            raise SystemExit(f"unknown sampler option {key} in {arg}")
    return run, opts, k


@torch.no_grad()
def reconstruct(method, img, mean_img, dev, k, out_dir, split="val"):
    """-> (dict name -> (N, 1, H, W) reconstruction, per-pixel spread or None, metadata dict)."""
    kind, _, arg = method.partition(":")
    if kind == "oracle":
        return {"oracle": img["BP"]}, None, {"family": "reference"}
    if kind == "mean":
        return {"mean": mean_img.expand_as(img["BP"]).contiguous()}, None, {"family": "reference"}
    if kind == "shuffle":                            # true BP of a different scene: realistic, unrelated
        perm = torch.roll(torch.arange(len(img["BP"]), device=dev), 1)
        return {"shuffle": img["BP"][perm]}, None, {"family": "reference"}
    if kind == "input":
        return {f"input:{arg}": img[arg]}, None, {"family": "input", "input": arg}
    if kind == "reg":
        from train_regress import load_regress
        net, cond = load_regress(RUNS / arg, dev)
        y = cond_input(cond, img, split, dev)
        xs = []
        for i in range(0, len(y), 250):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                xs.append(net(y[i:i + 250]).float().clamp(-1, 1))
        return {f"reg:{arg}": torch.cat(xs)}, None, {"family": "regression", "input": cond, "run": arg}
    if kind == "ddpm":
        from train_ddpm import load_model
        run, opts, k = parse_spec(arg, k)
        cfg = run_config(RUNS / run)
        meta = {"family": "diffusion", "input": cfg["cond"], "run": run, "k": k, "sampler_opts": opts,
                "recipe": {key: cfg.get(key) for key in RECIPE}}
        cache = out_dir / f"ddpm_{arg}_k{k}.npy"
        timing = out_dir / f"ddpm_{arg}_k{k}.time.json"
        if cache.exists():
            s = torch.tensor(np.load(cache).astype(np.float32), device=dev)
        else:
            model = load_model(RUNS / run, dev)
            y = cond_input(cfg["cond"], img, split, dev)
            gen = torch.Generator(device=dev).manual_seed(0)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            s = torch.stack([torch.cat([model.sample(y[i:i + 250], gen, **opts)
                                        for i in range(0, len(y), 250)]) for _ in range(k)], 1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            sec = (time.time() - t0) / (len(s) * k)
            timing.write_text(json.dumps({"sec_per_sample": sec, "gpu": torch.cuda.get_device_name(0)
                                          if dev.type == "cuda" else "cpu"}))
            np.save(cache, s.half().cpu().numpy())                       # (N, K, 1, H, W)
            print(f"  sampled {arg}: {tuple(s.shape)}, {sec * 1e3:.1f} ms per sample", flush=True)
        if timing.exists():
            meta.update(json.loads(timing.read_text()))
        recs = {f"ddpm:{arg}/s1": s[:, 0]}
        for kk in sorted({kk for kk in (4, 8, 16, 32) if kk < k} | {k}):
            recs[f"ddpm:{arg}/mean{kk}"] = s[:, :kk].mean(1)
        return recs, s.std(1), meta
    if kind == "rw":                                 # consistency re-weighting of cached DDPM samples (consistency.py)
        from consistency import ConsistencyScorer, reweight, stack_from_model
        from prep_cache import load_cache
        run, opts, k = parse_spec(arg, k)
        cfg = run_config(RUNS / run)
        cache = out_dir / f"ddpm_{arg}_k{k}.npy"
        if not cache.exists():
            raise SystemExit(f"{cache.name} missing: score 'ddpm:{arg}' with --k {k} first (it caches the samples)")
        s = np.load(cache).astype(np.float32)                              # (N, K, 1, H, W)
        y = stack_from_model(np.asarray(load_cache(split)["stack"], np.float32), META["slant_m"])
        cs = ConsistencyScorer()
        t0 = time.time()
        r = reweight(s, y, scorer=cs)
        np.save(out_dir / f"rw_{arg}_k{k}_scores.npy", r["scores"])
        meta = {"family": "diffusion+consistency", "input": cfg["cond"], "run": run, "k": k, "sampler_opts": opts,
                "recipe": {key: cfg.get(key) for key in RECIPE},
                "consistency": {"gamma": cs.gamma, "kind": cs.kind, "sec_per_scene": (time.time() - t0) / len(s),
                                "score_mean": float(r["scores"].mean()),
                                "score_spread_within_scene": float(r["scores"].std(1).mean())}}
        recs = {f"rw:{arg}/best": torch.tensor(r["best"], device=dev)}
        for name, v in r.items():
            if name.startswith("wmean"):
                recs[f"rw:{arg}/{name}"] = torch.tensor(v, device=dev)
        print(f"  consistency: mean {r['scores'].mean():.4f}, within-scene spread {r['scores'].std(1).mean():.4f}",
              flush=True)
        return recs, None, meta
    raise SystemExit(f"unknown method {method}")


def print_table(out_dir):
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json")) if not p.name.endswith(".time.json")]
    order = {"oracle": 0, "mean": 1}
    rows.sort(key=lambda r: (order.get(r["method"], 2), r["method"]))
    cols = ["psnr", "fan_gain_db", "ssim", "skill", "tgt_skill", "rng_skill", "xr_skill", "cpm", "cpm_vis", "pd_vis@0.5",
            "pd_vis@T", "fa@T"]
    print(f"{'method':34s}" + "".join(f"{c:>11s}" for c in cols))
    for r in rows:
        print(f"{r['method'][:34]:34s}" + "".join(f"{r.get(c, float('nan')):11.3f}" for c in cols))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--methods", nargs="*", default=[])
    p.add_argument("--k", type=int, default=8, help="DDPM samples per scene")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--table", action="store_true")
    p.add_argument("--det", default=DET_RUN, help="detector run that scores every reconstruction")
    args = p.parse_args()
    out_dir = RUNS / "eval" / (f"{DATA}_{args.split}" + ("" if args.det == DET_RUN else f"_{args.det}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.methods:
        dev = device()
        x, targets, cache = load_split(args.split, dev, CHANNELS)
        img = {ch: x[:, j:j + 1] for j, ch in enumerate(CHANNELS)}
        gt = img["BP"]
        tr, _, _ = load_split("train", dev, ["BP"])
        mean_img = tr.mean(0, keepdim=True); del tr
        tmask = target_mask(targets)
        vis = visible(gt, targets, cache.get("scr"))
        det, det_labels = load_detector(dev, args.det)
        det_t = targets if det_labels == "nominal" else load_split(args.split, dev, ["BP"], det_labels)[1]
        t_oracle = detection(det, gt, det_t, vis, dev)["thr@0.5"]
        for method in args.methods:
            recs, spread, meta = reconstruct(method, img, mean_img, dev, args.k, out_dir, args.split)
            for name, rec in recs.items():
                r = {"method": name, "split": args.split, "detector": args.det, "det_labels": det_labels,
                     "n_scenes": len(gt), "n_visible": int(vis.sum()), **meta}
                if "/mean" in name:
                    r["k_used"] = int(name.rsplit("/mean", 1)[1])
                elif "/s1" in name:
                    r["k_used"] = 1
                elif name.startswith("rw:"):
                    r["k_used"] = meta["k"]                 # chosen from / weighted over all K cached samples
                r.update(image_metrics(rec, gt, mean_img, tmask))
                r.update(detection(det, rec, det_t, vis, dev, t_oracle))
                if spread is not None and "/mean" in name:
                    err = (rec - gt).abs().flatten()
                    r["unc_corr"] = float(torch.corrcoef(torch.stack([spread.flatten(), err]))[0, 1])
                fn = (name.replace(":", "_").replace("/", "_").replace("@", "__").replace(",", "_")
                      .replace("=", "")) + ".json"
                (out_dir / fn).write_text(json.dumps(r, indent=1))
                print(f"scored {name}", flush=True)
    print_table(out_dir)


if __name__ == "__main__":
    main()
