#!/usr/bin/env python3
"""
detector.py -- convolutional heatmap detector (CenterNet-style) on the shared U-Net backbone.

Step 1 of the plan: train on error-free BP to measure the detection ceiling, and keep the trained model
as the tool that scores every reconstruction later (hallucination rate, free-response curves).

    python detector.py --run det_bp                                   # train on BP (resumes if rerun)
    python detector.py --run det_bp --eval-only --eval-channels BP,BPj,ENVj
    python detector.py --run det_bp_v3a --labels apparent --steps 6000        # v3, labels at the BPT peak

Output: a 64x64 map whose local maxima are target centres. A hit is a detection within --radius pixels
(3 px = 28.6 cm) of an unmatched true target; everything else is a false alarm.
Free-response curve = detection rate vs false alarms per scene as the score threshold drops.
Summary "cpm" = mean detection rate at 0.125, 0.25, 0.5, 1, 2 false alarms per scene.
"cpm_vis" / "pd_vis@x" = the same restricted to visible targets (see visible(): true SCR > 6 dB on data v3,
rank >= 0.95 in the true BP image on v2); false alarms still count over the whole scene. Most targets are buried in clutter even in
true BP, so the visible subset is where differences between reconstructions can show.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import (CH, META, PIX_M, Run, autocast, base_parser, device, load_split, seed_all,
                    target_pixels)
from prep_cache import flip_batch
from unet import UNet, n_params

FA_LEVELS = (0.125, 0.25, 0.5, 1.0, 2.0)


# ------------------------------------------------------------------------------------------ targets
def heatmap(targets, sigma=1.0, size=64):
    """Ground-truth heatmap (B, 1, H, W): Gaussian at each present target's nearest pixel, peak exactly 1."""
    rc, present = target_pixels(targets)                       # (B, 4, 2), (B, 4)
    c = rc.round().clamp(0, size - 1)
    g = torch.arange(size, device=targets.device, dtype=torch.float32)
    dr = (g[None, None, :] - c[..., 0:1]) ** 2                 # (B, 4, H)
    dc = (g[None, None, :] - c[..., 1:2]) ** 2                 # (B, 4, W)
    h = torch.exp(-(dr[..., :, None] + dc[..., None, :]) / (2 * sigma ** 2))   # (B, 4, H, W)
    h = h * present[..., None, None]
    return h.amax(1, keepdim=True)


VIS_RANK = 0.95       # v2 "visible" target: its 3x3 peak in true BP beats >= 95% of that image's pixels
VIS_SCR_DB = 6.0      # v3 "visible" target: true signal-to-clutter ratio above 6 dB (Nick's /scr field)


@torch.no_grad()
def visibility(bp, targets, size=64):
    """Rank of each target in the ground-truth BP image (B, 1, H, W): fraction of the image's pixels
    below the 3x3 maximum around the target pixel. (B, 4), NaN for absent slots. Depends only on the
    ground truth, so the visible subset is the same for every reconstruction method."""
    rc, present = target_pixels(targets)
    r = rc[..., 0].round().clamp(0, size - 1).long()
    c = rc[..., 1].round().clamp(0, size - 1).long()
    local = F.max_pool2d(bp.float(), 3, stride=1, padding=1)[:, 0]            # (B, H, W)
    b = torch.arange(bp.shape[0], device=bp.device)[:, None].expand_as(r)
    v = local[b, r, c]                                                         # (B, 4)
    flat = bp.float().flatten(1)                                               # (B, H*W)
    rank = (flat[:, None, :] < v[..., None]).float().mean(-1)
    return torch.where(present, rank, torch.full_like(rank, float("nan")))


def visible(bp, targets, scr=None):
    """(B, 4) float: 1 = visible target, 0 = buried or absent. Uses the true SCR when the data has it
    (v3: SCR > VIS_SCR_DB), else the brightness rank in true BP (v2: rank >= VIS_RANK)."""
    present = targets[..., 0] > 0.5
    if scr is not None:
        scr = torch.as_tensor(scr, device=targets.device)
        v = torch.nan_to_num(scr, nan=-1e9) > VIS_SCR_DB
    else:
        v = torch.nan_to_num(visibility(bp, targets), nan=0.0) >= VIS_RANK
    return (v & present).float()


def focal_loss(logits, gt, alpha=2, beta=4):
    """CenterNet penalty-reduced focal loss, normalised by the number of targets."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    lp = torch.log(p) * (1 - p) ** alpha * pos
    ln = torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * (1 - pos)
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


# ------------------------------------------------------------------------------------------ detection
@torch.no_grad()
def peaks(scores, k=20):
    """Local maxima (3x3) of a score map (B, 1, H, W) -> top-k per scene: score (B, k), row/col (B, k)."""
    keep = scores == F.max_pool2d(scores, 3, stride=1, padding=1)
    s = (scores * keep).flatten(1)
    v, i = s.topk(k, dim=1)
    W = scores.shape[-1]
    return v, i // W, i % W


def match(score, row, col, targets, radius=3.0, vis=None, footprint=False):
    """Greedy per-scene matching in descending score order (so any threshold gives a prefix of it).
    Returns flat arrays over all candidates: score, is_hit, scene index, matched target type, error [px],
    plus the number of true targets and per-target arrays (type, visibility rank, hit score or -inf).
    vis: (B, 4) from visible() (1 = visible), optional.
    footprint=True: a target's hit radius is max(radius, (length / 2 + 0.2 m) / pixel), as in
    p452_metrics.detection_at_targets. Extended targets' brightest return is often an end or the near
    face (and lifted ones lay over toward the rail), a median 25 cm from the labelled centre."""
    score, row, col = (a.cpu().numpy() for a in (score, row, col))
    rc, present = target_pixels(targets.cpu().numpy())
    rad = np.full(present.shape, float(radius))
    if footprint:
        rad = np.maximum(rad, (targets[..., 7].cpu().numpy() / 2 + 0.20) / PIX_M)
    ttype = targets[..., 1].cpu().numpy()
    vis = np.full(present.shape, np.nan) if vis is None else vis.cpu().numpy()
    out_s, out_hit, out_scene, out_err = [], [], [], []
    tgt_type, tgt_best, tgt_vis = [], [], []
    for b in range(score.shape[0]):
        gt, gr = rc[b][present[b]], rad[b][present[b]]
        taken = np.full(len(gt), -np.inf)
        for s, r, c in zip(score[b], row[b], col[b]):
            hit, err = False, np.nan
            if len(gt):
                d = np.hypot(gt[:, 0] - r, gt[:, 1] - c)
                d[np.isfinite(taken)] = np.inf
                j = d.argmin()
                if d[j] <= gr[j]:
                    hit, err, taken[j] = True, d[j], s
            out_s.append(s); out_hit.append(hit); out_scene.append(b); out_err.append(err)
        tgt_type += list(ttype[b][present[b]]); tgt_best += list(taken); tgt_vis += list(vis[b][present[b]])
    return dict(score=np.array(out_s), hit=np.array(out_hit), scene=np.array(out_scene),
                err=np.array(out_err), n_targets=int(present.sum()), n_scenes=score.shape[0],
                tgt_type=np.array(tgt_type), tgt_best=np.array(tgt_best), tgt_vis=np.array(tgt_vis),
                empty=~present.any(1))


def froc(m):
    """Free-response curve and summary numbers from match() output."""
    o = np.argsort(-m["score"], kind="stable")
    hit = m["hit"][o]
    pd = np.cumsum(hit) / max(m["n_targets"], 1)
    fa = np.cumsum(~hit) / m["n_scenes"]
    thr = m["score"][o]
    res = {}
    for lv in FA_LEVELS:
        ok = fa <= lv
        res[f"pd@{lv:g}"] = float(pd[ok].max()) if ok.any() else 0.0
    res["cpm"] = float(np.mean([res[f"pd@{lv:g}"] for lv in FA_LEVELS]))
    # operating point: lowest threshold that keeps false alarms <= 0.5 per scene
    ok = np.nonzero(fa <= 0.5)[0]
    t_op = float(thr[ok[-1]]) if len(ok) else 1.0
    above = m["score"] >= t_op
    res["thr@0.5"] = t_op
    fired = np.zeros(m["n_scenes"], bool)
    np.logical_or.at(fired, m["scene"][above], True)
    res["empty_fire@0.5"] = float(fired[m["empty"]].mean()) if m["empty"].any() else float("nan")
    res["n_empty"] = int(m["empty"].sum())
    e = m["err"][above & m["hit"]]
    res["loc_err_cm@0.5"] = float(np.mean(e) * PIX_M * 100) if len(e) else float("nan")
    by_type = {}
    for ti, name in enumerate(META["uxo_types"], start=1):
        sel = m["tgt_type"] == ti
        if sel.any():
            by_type[name] = (float((m["tgt_best"][sel] >= t_op).mean()), int(sel.sum()))
    res["pd_by_type@0.5"] = by_type
    # visible targets only (see visible()); same thresholds, so false alarms are unchanged.
    # A target counts as found at threshold t iff its matched detection scored >= t (prefix property).
    vis = m["tgt_vis"] > 0.5                            # NaN -> False
    res["n_visible"] = int(vis.sum())
    if vis.any():
        for lv in FA_LEVELS:
            ok = np.nonzero(fa <= lv)[0]
            t = thr[ok[-1]] if len(ok) else np.inf
            res[f"pd_vis@{lv:g}"] = float((m["tgt_best"][vis] >= t).mean())
        res["cpm_vis"] = float(np.mean([res[f"pd_vis@{lv:g}"] for lv in FA_LEVELS]))
    res["curve"] = (fa, pd)
    return res


@torch.no_grad()
def score_maps(net, img, args, dev, bs=250):
    net.eval()
    out = []
    for i in range(0, len(img), bs):
        with autocast(args, dev):
            out.append(torch.sigmoid(net(img[i:i + bs]).float()))
    return torch.cat(out)


def evaluate(net, img, targets, args, dev, vis=None):
    s = score_maps(net, img, args, dev)
    v, r, c = peaks(s)
    return froc(match(v, r, c, targets, args.radius, vis, footprint=args.match == "footprint"))


# ------------------------------------------------------------------------------------------ main
def main():
    p = base_parser(__doc__.splitlines()[1])
    p.add_argument("--input", default="BP", choices=list(CH), help="channel the detector trains on")
    p.add_argument("--sigma", type=float, default=1.0, help="heatmap Gaussian width [px]")
    p.add_argument("--radius", type=float, default=3.0, help="hit radius [px] (3 px = 28.6 cm)")
    p.add_argument("--match", default="footprint", choices=["footprint", "fixed"],
                   help="footprint: radius grows to length/2 + 0.2 m per target (Nick's metric); fixed: --radius")
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--labels", default="nominal", choices=["nominal", "apparent"],
                   help="target position: labelled centre, or the BPT peak in its footprint (prep_apparent.py)")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-channels", default="BP,BPj,ENVj")
    p.add_argument("--split", default="val", choices=["val", "test"],
                   help="evaluation split for --eval-only (test: final numbers only)")
    args = p.parse_args()
    dev = device()
    seed_all(args.seed)
    run = Run(args.run, args)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    net = UNet(in_ch=1, out_ch=1, base=args.base).to(dev)
    torch.nn.init.constant_(net.out[-1].bias, -2.19)           # start at p = 0.1 (focal-loss practice)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)))
    state = run.resume(net, opt, extra={"sched": sched})
    print(f"detector: {n_params(net) / 1e6:.1f}M params on {dev}", flush=True)

    chans = [c.strip() for c in args.eval_channels.split(",")]
    val_img, val_t, _ = load_split(args.split if args.eval_only else "val", dev, chans, args.labels)
    bp_eval, _, c_eval = load_split(args.split if args.eval_only else "val", dev, ["BP"])
    val_vis = visible(bp_eval, val_t, c_eval.get("scr"))

    def eval_all(step, tag):
        out = {}
        for j, ch in enumerate(chans):
            r = evaluate(net, val_img[:, j:j + 1], val_t, args, dev, val_vis)
            out[ch] = r
            run.log(_file=f"eval_{tag}", step=step, channel=ch,
                    **{k: v for k, v in r.items() if isinstance(v, float) or isinstance(v, int)})
        return out

    if args.eval_only:
        best = run.dir / "best.pt"
        if best.exists():
            net.load_state_dict(torch.load(best, map_location=dev, weights_only=False)["model"])
            print("evaluating best.pt", flush=True)
        res = eval_all(state.get("step", 0), args.split)
        summary = {ch: {k: v for k, v in r.items() if k != "curve"} for ch, r in res.items()}
        (run.dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=1))
        np.savez(run.dir / f"froc_{args.split}.npz",
                 **{f"{ch}_{k}": v for ch, r in res.items() for k, v in zip(("fa", "pd"), r["curve"])})
        for ch, r in summary.items():
            print(ch, json.dumps(r["pd_by_type@0.5"]))
        return

    tr_img, tr_t, _ = load_split("train", dev, [args.input], args.labels)
    step, best = state.get("step", 0), state.get("best", -1.0)
    net.train()
    while step < args.steps:
        idx = torch.randint(len(tr_img), (args.batch,), device=dev)
        x, t = tr_img[idx], tr_t[idx]
        f = torch.rand(args.batch, device=dev) < 0.5            # mirror half the batch, labels too
        fx, ft = flip_batch(x[f], t[f])
        x, t = x.clone(), t.clone()
        x[f], t[f] = fx, ft
        with autocast(args, dev):
            logits = net(x)
        loss = focal_loss(logits, heatmap(t, args.sigma))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 100 == 0:
            run.log(step=step, loss=loss.item(), lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            r = eval_all(step, "val")[args.input]
            if r["cpm"] > best:
                best = r["cpm"]
                run.save(net, path=run.dir / "best.pt", step=step, cpm=best)
            run.save(net, opt, extra={"sched": sched}, step=step, best=best)
            net.train()
        run.maybe_save(net, opt, args.ckpt_min, extra={"sched": sched}, step=step, best=best)
    print(f"done: best val cpm on {args.input} = {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
