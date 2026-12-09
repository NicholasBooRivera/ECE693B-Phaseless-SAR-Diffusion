#!/usr/bin/env python3
"""
prep_cache.py -- build an in-memory-friendly cache of the P452 BP shards, once per data version.

    python prep_cache.py                 # data v3 (default) -> cache_v3/
    set P452_DATA=v2 & python prep_cache.py   # (cmd) / $env:P452_DATA="v2" (PowerShell): old data -> cache_v2/
    from prep_cache import load_cache
    c = load_cache("train")              # dict of numpy arrays (memory-mapped)

Which data version every script uses is set by the environment variable P452_DATA (default v3).

Why: the HDF5 shards are gzip-chunked 64 scenes per chunk, so per-scene reads are slow, and h5py
handles do not mix well with Windows DataLoader workers. The image cache fits on the GPU, so training
indexes tensors directly.

Splits (START_HERE.md): train = shards 2-40 (19,500), val = shard 1 (500), test = *_test (1,000; final only).

Arrays per split:
    img      (N, C, 64, 64) float16   to_model(|field|) in [-1, 1] for CHANNELS (v3: BP, BPj, ENVj, BPT)
    stack    (N, 61, 191)   float16   v3 only: to_model(|ENVSj|), rail position x slant bin (phaseless)
    scr      (N, 4)         float32   v3 only: true per-target SCR [dB], NaN for empty slots
    targets  (N, 4, 10)     float32   target slots x TARGET_FIELDS (already transposed)
    scene    (N, 14)        float32   names in meta.json
    acq      (N, 7)         float32   names in meta.json
    src      (N, 2)         int32     (shard number, index in shard), to trace back to the HDF5
v3 uses to_model's R^2 range compensation (p452_bp_dataset.to_model, range_comp=2); v2 used none.
float16 quantisation in [-1, 1] is <= 5e-4, far below anything the metrics resolve.
No flip is applied here; use flip_batch() at training time.
"""
import json
import os
from pathlib import Path

import h5py
import numpy as np

from p452_bp_dataset import FT, TARGET_FIELDS, range_gain

HERE = Path(__file__).resolve().parent
DATA = os.environ.get("P452_DATA", "v3")
CACHE = HERE / f"cache_{DATA}"
VERSIONS = {
    "v2": dict(folder="data_bp_v2", channels=["BP", "BPj", "ENVj"], range_comp=0.0, stack=False),
    "v3": dict(folder="data_bp_v3", channels=["BP", "BPj", "ENVj", "BPT"], range_comp=2.0, stack=True),
    # v4ma: v3 plus a second rail pass at 90 deg (gen_p452_bp_scenes_2a). Channels ending in W and stackW
    # are in pass 2's OWN rail frame; to_pass1() puts a pass-2 image into pass 1's frame.
    "v4ma": dict(folder="data_bp_v4ma", channels=["BP", "BPj", "ENVj", "BPT", "BPW", "BPjW", "ENVjW", "BPTW"],
                 range_comp=2.0, stack=True, stackW=True),
}
CFG = VERSIONS[DATA]
CHANNELS = CFG["channels"]
SPLITS = {"train": (CFG["folder"], range(2, 41)), "val": (CFG["folder"], [1]),
          "test": (CFG["folder"] + "_test", None)}


def to_model_batch(mag, range_comp=0.0, slant_m=None, pct=99.5, floor_db=-50.0):
    """Vectorised p452_bp_dataset.to_model() over (N, H, W) images or (N, 61, 191) stacks;
    identical maths (range compensation, per-sample percentile, dB window)."""
    mag = np.asarray(mag, np.float64)
    if range_comp:
        if slant_m is None:
            mag = mag * range_gain(mag.shape[1:], p=range_comp)[None]
        else:
            ref = np.hypot(10 * FT, 5.25 * FT)
            mag = mag * np.clip((np.asarray(slant_m) / ref) ** range_comp, 0.1, 10)[None, None, :]
    ref = np.percentile(mag, pct, axis=(1, 2), keepdims=True)
    a = mag / (ref + 1e-12)
    d = np.clip(20 * np.log10(a + 1e-12), floor_db, 6.0)
    return ((d - floor_db) / (6.0 - floor_db) * 2 - 1).astype(np.float32)


def _mag(f, name):
    """|field| for all scenes of a shard, axes fixed as read_field()'s per-scene .T:
    images (N, rows=range, cols=cross-range); ENVSj (N, rail position, slant bin)."""
    if name in ("ENVj", "ENVSj", "ENVjW", "ENVSjW"):
        m = np.abs(f[f"/{name}"][...])
    else:
        m = np.hypot(f[f"/{name}_re"][...], f[f"/{name}_im"][...])
    return m.transpose(0, 2, 1)


def build_split(split):
    folder, shards = SPLITS[split]
    files = sorted((HERE / folder).glob("p452_bp_shard*.h5"))
    if shards is not None:
        files = [p for p in files if int(p.stem[-3:]) in set(shards)]
    if not files:
        raise SystemExit(f"no shards in {HERE / folder}")
    keys = ["img", "targets", "scene", "acq", "src"] + (["stack", "scr"] if CFG["stack"] else []) \
        + (["stackW", "scrW", "acqW"] if CFG.get("stackW") else [])
    out = {k: [] for k in keys}
    rc = CFG["range_comp"]
    for p in files:
        with h5py.File(p, "r") as f:
            n = f["/BP_re"].shape[0]
            out["img"].append(np.stack([to_model_batch(_mag(f, c), rc) for c in CHANNELS], 1)
                              .astype(np.float16))
            if CFG["stack"]:
                slant = f["/ENVSj"].attrs["slant_range_m"].ravel()
                out["stack"].append(to_model_batch(_mag(f, "ENVSj"), rc, slant).astype(np.float16))
                out["scr"].append(f["/scr"][...].astype(np.float32))
            if CFG.get("stackW"):
                out["stackW"].append(to_model_batch(_mag(f, "ENVSjW"), rc, slant).astype(np.float16))
                out["scrW"].append(f["/scrW"][...].astype(np.float32))
                out["acqW"].append(f["/acqW"][...].astype(np.float32))
            out["targets"].append(f["/targets"][...].transpose(0, 2, 1).astype(np.float32))
            out["scene"].append(f["/scene"][...].astype(np.float32))
            out["acq"].append(f["/acq"][...].astype(np.float32))
            out["src"].append(np.stack([np.full(n, int(p.stem[-3:])), np.arange(n)], 1)
                              .astype(np.int32))
            names = {k: f[k].attrs["names"].split(",") for k in ("scene", "acq")}
            names["uxo_types"] = f.attrs["uxo_types"].split(",")
            names["xs_m"] = f.attrs["xs"].ravel().tolist()
            names["ys_m"] = f.attrs["ys"].ravel().tolist()
            if CFG["stack"]:
                names["slant_m"] = slant.tolist()
                names["rail_x_m"] = f["/ENVSj"].attrs["rail_x_m"].ravel().tolist()
        print(f"  {split}: {p.name} ({n})", flush=True)
    CACHE.mkdir(exist_ok=True)
    for k, v in out.items():
        np.save(CACHE / f"{split}_{k}.npy", np.concatenate(v))
    return len(np.concatenate(out["src"])), names


def to_pass1(a):
    """Pass-2 (second rail, looks -x, moves +y) image(s) (..., 64, 64) in its own frame -> pass 1's frame:
    A1[i, j] = A2[n-1-j, i]. Works on numpy arrays and torch tensors."""
    if hasattr(a, "transpose") and hasattr(a, "flip") and not isinstance(a, np.ndarray):
        return a.transpose(-1, -2).flip(-1)
    return np.swapaxes(a, -1, -2)[..., ::-1]


def load_cache(split, mmap=True):
    keys = ["img", "targets", "scene", "acq", "src"] + (["stack", "scr"] if CFG["stack"] else []) \
        + (["stackW", "scrW", "acqW"] if CFG.get("stackW") else [])
    return {k: np.load(CACHE / f"{split}_{k}.npy", mmap_mode="r" if mmap else None) for k in keys}


def flip_batch(img, targets):
    """Mirror a batch left-right, labels included (works on numpy arrays or torch tensors).
    img (..., H, W); targets (..., 4, 10): x -> -x and yaw -> 180 - yaw for present slots.
    For an envelope stack (..., 61, 191) the mirror is the rail-position axis: use flip_stack()."""
    if hasattr(img, "flip"):             # torch
        img = img.flip(-1)
        t = targets.clone()
    else:
        img = img[..., ::-1].copy()
        t = targets.copy()
    on = t[..., 0] > 0.5
    t[..., 2] = t[..., 2] * (1 - 2 * on)
    t[..., 4] = t[..., 4] + on * (180.0 - 2 * t[..., 4])
    return img, t


def flip_stack(stack):
    """Left-right mirror of an envelope stack (..., 61 rail positions, 191 slant bins): the rail is
    centred (rail_x symmetric), so mirroring the scene reverses the rail-position axis."""
    return stack.flip(-2) if hasattr(stack, "flip") else stack[..., ::-1, :].copy()


if __name__ == "__main__":
    meta = {"data": DATA, "channels": CHANNELS, "range_comp": CFG["range_comp"],
            "target_fields": TARGET_FIELDS, "splits": {}}
    for s in SPLITS:
        n, names = build_split(s)
        meta["splits"][s] = n
    meta.update(names)
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1))
    print("done:", meta["splits"], "->", CACHE)
