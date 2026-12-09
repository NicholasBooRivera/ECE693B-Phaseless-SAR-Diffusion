#!/usr/bin/env python3
"""
envstack.py -- plan step B: the envelope stack ENVSj as a 61-channel image-domain input.

ENVSj is (61 rail positions, 191 slant-range bins). The model works on the (64, 64) ground grid. For every
pixel (x, y) and rail position k, the processor's slant range is R_k = sqrt((x - x_k)^2 + y^2 + h^2), with
the nominal antenna height h = 5.25 ft (gen_p452_bp_scenes.m, bp_p452). Reading each position's envelope at
R_k gives a delay-aligned stack (61, 64, 64):
  * a Hann-weighted sum over k is the envelope back-projection ENVj (checked in __main__);
  * keeping the 61 channels apart keeps what that sum throws away: whether the positions AGREE, which is
    what locates a target in cross-range (its hyperbola).

    align = AlignedStack(dev)
    y = align(stack_batch)           # (B, 61, 191) cached stack in [-1, 1] -> (B, 61, 64, 64)
    y_flipped = flip_aligned(y)      # left-right mirror of the scene

    python envstack.py               # check against ENVj on validation shard 1
"""
import numpy as np
import torch

from common import META, XS, YS, load_split
from prep_cache import load_cache

FT = 0.3048
H_NOMINAL = 5.25 * FT


class AlignedStack:
    def __init__(self, dev, h=H_NOMINAL):
        slant = np.asarray(META["slant_m"], np.float64)
        rail = np.asarray(META["rail_x_m"], np.float64)
        R = np.sqrt((XS[None, None, :] - rail[:, None, None]) ** 2 + YS[None, :, None] ** 2 + h ** 2)
        pos = (R - slant[0]) / (slant[1] - slant[0])                    # fractional bin, (61, 64, 64)
        if pos.min() < 0 or pos.max() > len(slant) - 1:
            raise ValueError("scene grid falls outside the stack's slant-range window")
        i0 = np.minimum(np.floor(pos), len(slant) - 2)
        self.i0 = torch.tensor(i0.reshape(len(rail), -1), dtype=torch.long, device=dev)   # (61, 4096)
        self.fr = torch.tensor((pos - i0).reshape(len(rail), -1), dtype=torch.float32, device=dev)
        self.n = len(rail)

    def __call__(self, stack):
        s = stack.float()                                               # (B, 61, 191)
        B = s.shape[0]
        i0 = self.i0.expand(B, -1, -1)
        a = s.gather(2, i0) * (1 - self.fr) + s.gather(2, i0 + 1) * self.fr
        return a.view(B, self.n, 64, 64)


def flip_aligned(y):
    """Left-right mirror of the scene: columns reverse and the (centred) rail positions reverse."""
    return y.flip(-1).flip(-3)


COND_CHANNELS = {"BPj": 1, "ENVj": 1, "ENVSj": 61, "ENVSj+BPj": 62,   # aligned stack + coherent image
                 "ENVSj2": 122}   # v4ma: both rail passes' aligned stacks, pass 2 rotated into pass 1's frame


class Conditioner:
    """The model input y for one split, kept on the device: cond(idx) -> (B, C, 64, 64) float32.
    BPj / ENVj: the cached image (C = 1). ENVSj: the cached stack, delay-aligned per batch (C = 61),
    because all 19,500 aligned stacks would need 19 GB."""

    def __init__(self, name, split, dev):
        self.name, self.ch = name, COND_CHANNELS[name]
        self.stack = name.startswith("ENVSj")
        self.img = None
        if self.stack:
            self.src = torch.tensor(np.asarray(load_cache(split)["stack"]), device=dev)    # float16
            self.align = AlignedStack(dev)
            if name == "ENVSj+BPj":                       # coherent image as a 62nd channel
                self.img = load_split(split, dev, ["BPj"])[0]
            if name == "ENVSj2":                          # second (90 deg) pass, phaseless too
                self.srcW = torch.tensor(np.asarray(load_cache(split)["stackW"]), device=dev)
        else:
            self.src = load_split(split, dev, [name])[0]

    def __len__(self):
        return len(self.src)

    def __call__(self, idx=None):
        s = self.src if idx is None else self.src[idx]
        if not self.stack:
            return s
        a = self.align(s)
        if self.name == "ENVSj2":
            w = self.srcW if idx is None else self.srcW[idx]
            a = torch.cat([a, self.align(w).transpose(-1, -2).flip(-1)], 1)   # pass 2 -> pass 1 frame
        if self.img is not None:
            a = torch.cat([a, self.img if idx is None else self.img[idx]], 1)
        return a

    def __getitem__(self, idx):                     # cond[i:j] builds only that slice (memory)
        return self(idx)

    @property
    def can_flip(self):
        # a left-right mirror of the scene is another valid single-rail scan, but with two rails it would
        # put pass 2's rail on the far side of the scene: no such acquisition exists, so no mirroring
        return self.name != "ENVSj2"

    def flip(self, y):
        if not self.can_flip:
            raise ValueError("ENVSj2 (two rail passes) has no physically valid left-right mirror")
        if not self.stack:
            return y.flip(-1)
        if self.img is None:
            return flip_aligned(y)
        return torch.cat([flip_aligned(y[:, :61]), y[:, 61:].flip(-1)], 1)

    def batches(self, bs=250):
        for i in range(0, len(self), bs):
            yield self(slice(i, i + bs))


if __name__ == "__main__":
    import h5py
    from pathlib import Path

    here = Path(__file__).resolve().parent
    f = h5py.File(here / "data_bp_v3" / "p452_bp_shard001.h5", "r")
    n = 32
    env_stack = np.abs(f["/ENVSj"][:n]).transpose(0, 2, 1)             # linear (n, 61, 191)
    envj = np.abs(f["/ENVj"][:n]).transpose(0, 2, 1)                   # linear (n, 64, 64)
    align = AlignedStack("cpu")
    a = align(torch.tensor(env_stack)).numpy()                          # (n, 61, 64, 64)
    w = np.hanning(61)                                                  # == MATLAB hann(61)
    s = (a * w[None, :, None, None]).sum(1)
    cc = [np.corrcoef(s[i].ravel(), envj[i].ravel())[0, 1] for i in range(n)]
    print(f"Hann-weighted sum of the aligned stack vs ENVj, {n} scenes: correlation median {np.median(cc):.4f},"
          f" min {np.min(cc):.4f}")
    # mirror check: aligning a rail-reversed stack == flipping the aligned stack
    af = align(torch.tensor(env_stack[:, ::-1].copy()))
    print("flip consistency max |diff|:", float((af - flip_aligned(torch.tensor(a))).abs().max()))
