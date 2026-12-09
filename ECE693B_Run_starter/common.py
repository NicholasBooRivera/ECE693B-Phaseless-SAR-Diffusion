#!/usr/bin/env python3
"""
common.py -- shared plumbing so every training script runs unchanged on the laptop and on Jetstream2.

    run = Run("det_bp", args)            # runs/det_bp/: config.json, train.csv, ckpt.pt
    state = run.resume(model, opt)       # {} on a fresh run, else the saved state (step, best, ...)
    run.log(step=..., loss=...)          # appends a row to runs/<name>/train.csv
    run.maybe_save(model, opt, step=s)   # atomic checkpoint at most every --ckpt-min minutes

Re-running the same command with the same --run name resumes from runs/<name>/ckpt.pt.
"""
import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from prep_cache import CACHE, CHANNELS, DATA, load_cache

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
CH = {name: i for i, name in enumerate(CHANNELS)}     # v3: BP, BPj, ENVj, BPT
META = json.loads((CACHE / "meta.json").read_text())
XS = np.asarray(META["xs_m"])          # cross-range pixel centres [m], column axis
YS = np.asarray(META["ys_m"])          # ground-range pixel centres [m], row axis
PIX_M = float(XS[1] - XS[0])           # 0.09525 m


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--run", required=True, help="run name; outputs in runs/<run>/, rerun to resume")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--ckpt-min", type=float, default=5.0, help="minutes between checkpoints")
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp32"])
    return p


def load_split(split, dev, channels=("BP", "BPj", "ENVj"), labels="nominal"):
    """Whole split on the device: img (N, C, 64, 64) float32 in [-1, 1], targets (N, 4, 10).
    Data version = $P452_DATA (default v3); the envelope stack is c["stack"] in the returned cache.
    labels="apparent": target (x, y) at the target's BPT peak (prep_apparent.py) instead of its centre."""
    c = load_cache(split, mmap=False)
    idx = [CH[k] for k in channels]
    img = torch.tensor(c["img"][:, idx].astype(np.float32), device=dev)
    t = c["targets"]
    if labels == "apparent":
        p = CACHE / f"{split}_targets_apparent.npy"
        if not p.exists():
            raise SystemExit(f"{p.name} missing: run prep_apparent.py")
        t = np.load(p)
    return img, torch.tensor(t, device=dev), c


def target_pixels(targets):
    """targets (..., 4, 10) -> (row, col) as fractional pixel coordinates (..., 4, 2) and a present mask."""
    t = targets
    xs0, ys0 = float(XS[0]), float(YS[0])
    col = (t[..., 2] - xs0) / PIX_M
    row = (t[..., 3] - ys0) / PIX_M
    rc = torch.stack([row, col], -1) if torch.is_tensor(t) else np.stack([row, col], -1)
    present = t[..., 0] > 0.5
    return rc, present


def run_config(run_dir):
    """config.json of a finished run, refusing a run trained on another data version than $P452_DATA
    (runs from before the "data" field existed are v2). Every model loader goes through this."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    # v4ma's pass 1 is v3's generator, scenes, radar and processing unchanged, so v3 models are valid on it
    if cfg.get("data", "v2") != DATA and not (DATA == "v4ma" and cfg.get("data") == "v3"):
        raise SystemExit(f"{run_dir.name} was trained on data {cfg.get('data', 'v2')}, but P452_DATA={DATA}; "
                         f"set P452_DATA={cfg.get('data', 'v2')} or use a {DATA} run")
    return cfg


MUTABLE = {"steps", "eval_only", "eval_channels", "eval_every", "ckpt_min", "split", "match"}   # may change on resume


class Run:
    def __init__(self, name, args):
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ckpt = self.dir / "ckpt.pt"
        cfg = dict(vars(args), data=DATA, host=platform.node(), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        cfg_path = self.dir / "config.json"
        if cfg_path.exists():                       # resuming: refuse silently changed settings
            old = json.loads(cfg_path.read_text())
            diff = {k: (old.get(k), v) for k, v in vars(args).items()     # options newer than the run
                    if k not in MUTABLE and k in old and old[k] != v}     # (absent) ran with the default
            if old.get("data", "v2") != DATA:       # runs before this field existed were all v2
                diff["data"] = (old.get("data", "v2"), DATA)
            if diff:
                raise SystemExit(f"runs/{name} exists with different settings {diff}; use a new --run")
        cfg_path.write_text(json.dumps(cfg, indent=1, default=str))
        self._last_save = time.time()
        self.t0 = time.time()

    def resume(self, model, opt=None, extra=None):
        if not self.ckpt.exists():
            return {}
        s = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        if opt is not None and "opt" in s:
            opt.load_state_dict(s["opt"])
        for k, m in (extra or {}).items():
            if k in s:
                m.load_state_dict(s[k])
        print(f"resumed runs/{self.dir.name} at step {s['state'].get('step')}", flush=True)
        return s["state"]

    def save(self, model, opt=None, path=None, extra=None, **state):
        d = {"model": model.state_dict(), "state": state}
        if opt is not None:
            d["opt"] = opt.state_dict()
        for k, m in (extra or {}).items():
            d[k] = m.state_dict()
        path = Path(path or self.ckpt)
        tmp = path.with_suffix(".tmp")
        torch.save(d, tmp)
        os.replace(tmp, path)                       # atomic: a crash never leaves a half-written ckpt
        self._last_save = time.time()

    def maybe_save(self, model, opt=None, ckpt_min=5.0, extra=None, **state):
        if time.time() - self._last_save > 60 * ckpt_min:
            self.save(model, opt, extra=extra, **state)

    def log(self, _file="train", **row):
        """Append a row to runs/<name>/<_file>.csv (one file per kind of row, fixed columns)."""
        row = {"time_s": round(time.time() - self.t0, 1), **row}
        path = self.dir / f"{_file}.csv"
        if path.exists():                           # columns changed (new metrics): keep old file aside
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if header != list(row):
                os.replace(path, path.with_name(f"{_file}.prev.csv"))
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)


def autocast(args, dev):
    on = args.amp == "bf16" and dev.type == "cuda"
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on)
