#!/usr/bin/env python3
"""check_cache.py -- verify cache/ against the HDF5 loader, the flip labels, and the GPU.
    python check_cache.py        (after prep_cache.py)"""
from pathlib import Path

import numpy as np

from p452_bp_dataset import P452BPDataset, flip_targets
from prep_cache import CACHE, CFG, CHANNELS, DATA, SPLITS, flip_batch, flip_stack, load_cache

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


# 1. cache == per-scene loader (to_model on each field), for random scenes of every split
print(f"data {DATA} -> {CACHE.name}")
for split, (folder, shards) in SPLITS.items():
    c = load_cache(split)
    check(len(c["img"]) == {"train": 19500, "val": 500, "test": 1000}[split], f"{split}: scene count")
    if not any((HERE / folder).glob("p452_bp_shard*.h5")):
        print(f"skip {split}: no HDF5 shards here (cloud copy has only cache/), loader comparison skipped")
        continue
    rc = CFG["range_comp"]
    dss = {ch: P452BPDataset(HERE / folder, inputs=None, target=ch, shards=shards, flip_aug=False,
                             range_comp=rc) for ch in CHANNELS + (["ENVSj"] if CFG["stack"] else [])}
    err, terr, serr, scr_ok = 0.0, 0.0, 0.0, True
    for k in rng.choice(len(c["img"]), 8, replace=False):
        for j, ch in enumerate(CHANNELS):
            img, meta = dss[ch][k]
            err = max(err, np.abs(img[0] - c["img"][k, j].astype(np.float32)).max())
        on = c["targets"][k][:, 0] > 0                  # loader returns present targets only (nT, 10)
        terr = max(terr, np.abs(np.asarray(meta["targets"]).reshape(-1, 10) - c["targets"][k][on]).max(initial=0))
        if CFG["stack"]:
            st, _ = dss["ENVSj"][k]
            serr = max(serr, np.abs(st[0] - c["stack"][k].astype(np.float32)).max())
            scr_ok &= np.allclose(meta["scr"], c["scr"][k][:on.sum()], equal_nan=True)
        check(tuple(c["src"][k]) == (int(meta["file"][-6:-3]), meta["idx"]),f"{split}[{k}] src")
    check(err <= 1e-3, f"{split}: images match loader (max |diff| {err:.1e}, float16)")
    check(terr == 0, f"{split}: targets match loader (transposed (4,10))")
    if CFG["stack"]:
        check(serr <= 1e-3, f"{split}: envelope stack matches loader (max |diff| {serr:.1e})")
        check(scr_ok, f"{split}: SCR matches loader")
    check(c["img"].min() >= -1 and c["img"].max() <= 1, f"{split}: images in [-1, 1]")

# 2. flips: labels follow the image; flip twice = identity; numpy == loader helper
c = load_cache("val", mmap=False)
meta_json = __import__("json").loads((CACHE / "meta.json").read_text())
xs = np.array(meta_json["xs_m"])
check(np.allclose(xs[::-1], -xs), "grid is symmetric, so column j mirrors to 63 - j")
img, t = c["img"][:50].astype(np.float32), c["targets"][:50]
fi, ft = flip_batch(img, t)
check(np.array_equal(fi, img[..., ::-1]), "flip_batch mirrors columns")
check(np.allclose(ft, flip_targets(t)), "flip_batch labels == flip_targets")
fi2, ft2 = flip_batch(fi, ft)
check(np.array_equal(fi2, img) and np.allclose(ft2, t), "double flip is identity")
on = t[..., 0] > 0.5
col = np.abs(xs[None, None, :] - t[..., 2:3]).argmin(-1)
fcol = np.abs(xs[None, None, :] - ft[..., 2:3]).argmin(-1)
check(np.all((col + fcol)[on] == 63), "flipped target x lands on the mirrored column")
check(np.all((ft[..., 4] >= 0)[on] & (ft[..., 4] <= 180)[on]), "flipped yaw stays in [0, 180]")
if CFG["stack"]:
    rx = np.array(meta_json["rail_x_m"])
    check(np.allclose(rx[::-1], -rx), "rail positions symmetric, so a mirror reverses the stack's rail axis")
    st = c["stack"][:4].astype(np.float32)
    check(np.array_equal(flip_stack(flip_stack(st)), st) and np.array_equal(flip_stack(st), st[:, ::-1]),
          "flip_stack reverses rail positions; twice = identity")

# 3. torch + GPU, and the torch path of flip_batch
try:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch", torch.__version__, "device:", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    ti, tt = torch.tensor(img, device=dev), torch.tensor(t, device=dev)
    gi, gt = flip_batch(ti, tt)
    check(np.array_equal(gi.cpu().numpy(), fi) and np.allclose(gt.cpu().numpy(), ft), "torch flip_batch == numpy")
    check(dev == "cuda", "CUDA available")
    if dev == "cuda":
        a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        check(torch.isfinite(a @ a).all().item(), "bf16 matmul runs on the GPU")
except ImportError:
    check(False, "torch not installed")

print("ALL PASS" if ok else "SOME CHECKS FAILED")
