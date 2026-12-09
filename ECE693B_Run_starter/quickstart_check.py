#!/usr/bin/env python3
"""
quickstart_check.py -- run this first. Confirms the data loads, shows what the model sees,
and pushes the real P452 scans through the identical pipeline.

    python quickstart_check.py            # from the unzipped folder
Writes quickstart_check.png and prints shapes/ranges. Takes ~1 minute on a laptop.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p452_bp_dataset import P452BPDataset, describe, to_model
from p452_training_grid import load_scan, process_on_training_grid, training_grid

HERE = Path(__file__).resolve().parent
FT = 0.3048

# 1. simulated data ------------------------------------------------------------------
describe(HERE / "data_bp_v3")
train = P452BPDataset(HERE / "data_bp_v3", inputs="ENVj", target="BP", shards=range(2, 41))
val = P452BPDataset(HERE / "data_bp_v3", inputs="ENVj", target="BP", shards=[1], flip_aug=False)
test = P452BPDataset(HERE / "data_bp_v3_test", inputs="ENVj", target="BP", flip_aug=False)
stack = P452BPDataset(HERE / "data_bp_v3", inputs="ENVSj", target="BP", shards=[1], flip_aug=False)
print("envelope-stack pair:", stack[0][0].shape, "->", stack[0][1].shape)
print(f"train {len(train)}  val {len(val)}  test {len(test)} scenes")
x, y, meta = val[0]
print("one pair:", x.shape, x.dtype, f"input range [{x.min():.2f}, {x.max():.2f}]",
      f"target range [{y.min():.2f}, {y.max():.2f}]")

# metrics: the floor every model must beat, and true SCR labels
import p452_metrics as M
mimg = M.mean_image(val, n=200)
floor = np.mean([M.psnr_masked(mimg, val[k][1]) for k in range(0, 500, 10)])
inp = np.mean([M.psnr_masked(val[k][0], val[k][1]) for k in range(0, 500, 10)])
scr = np.concatenate([val[k][2]["scr"] for k in range(500) if len(val[k][2]["targets"])])
print(f"fan PSNR: mean-image floor {floor:.1f} dB, ENVj input as-is {inp:.1f} dB")
print(f"val targets: {len(scr)}, SCR median {np.median(scr):.1f} dB, {100*np.mean(scr > 6):.0f}% above 6 dB")

try:  # optional: confirm it batches in PyTorch
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(val, batch_size=16, shuffle=True, num_workers=0,
                    collate_fn=lambda b: (torch.tensor(np.stack([s[0] for s in b])),
                                          torch.tensor(np.stack([s[1] for s in b]))))
    xb, yb = next(iter(dl))
    print("torch batch:", tuple(xb.shape), tuple(yb.shape))
except ImportError:
    print("torch not installed - skipping DataLoader check")

# 2. real scans through the same chain --------------------------------------------------
reals = sorted((HERE / "real_scans").glob("*_raw.npz"))
real_imgs = []
for f in reals:
    cube, p = load_scan(f, h_radar_ft=5.25)          # actual height ~5.0-5.5 ft; sidecars say 6.0
    o = process_on_training_grid(cube, p)
    real_imgs.append((f.name[9:24], to_model(np.abs(o["env"])), to_model(np.abs(o["bp"]))))
    _ = to_model(np.abs(o["env_stack"]), slant_m=o["env_slant_m"])     # real envelope stack, same format as ENVSj
    print("real scan", f.name, "->", o["bp"].shape)

# 3. figure: what the network sees (to_model domain, [-1, 1]) ------------------------------
xs, ys = training_grid()
ext = [xs[0] / FT, xs[-1] / FT, ys[0] / FT, ys[-1] / FT]
cols = [("sim val #%d" % i,) + tuple(val[i][:2]) for i in (0, 1, 2)]
cols += [("real " + n, e[None], b[None]) for n, e, b in real_imgs]
fig, ax = plt.subplots(2, len(cols), figsize=(3 * len(cols), 6))
for j, (name, inp, tgt) in enumerate(cols):
    for r, img in enumerate((inp, tgt)):
        a = ax[r, j]
        a.imshow(img[0], origin="lower", extent=ext, cmap="turbo", vmin=-1, vmax=1)
        a.tick_params(labelsize=7)
        if r == 0:
            a.set_title(name, fontsize=8)
        if j == 0:
            a.set_ylabel(["input: envelope-only\nground range [ft]",
                          "target: coherent BP\nground range [ft]"][r], fontsize=8)
fig.suptitle("Network inputs/targets after to_model() (50 dB log window -> [-1, 1])", fontsize=10)
plt.tight_layout()
plt.savefig(HERE / "quickstart_check.png", dpi=100)
print("saved quickstart_check.png")
