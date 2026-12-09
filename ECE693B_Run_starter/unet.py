#!/usr/bin/env python3
"""
unet.py -- the ONE backbone shared by every learned method (detector, regression, GAN generator, DDPM),
so differences in results come from the training algorithm, not the network (proposal Section 4).

    net = UNet(in_ch=1, out_ch=1)                    # detector / regression (no time input)
    net = UNet(in_ch=2, out_ch=1, time_emb=True)     # conditional DDPM: [x_t, y] -> eps, called net(x, t)

DDPM-style U-Net (Ho et al., 2020): residual blocks with GroupNorm + SiLU, self-attention at 16x16 and
8x8, 64 -> 32 -> 16 -> 8. Default size (base=64, mults 1,2,2,4): 17.6M parameters, 18.5M with the
time embedding (base=96 gives ~40M if more capacity is needed).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


def timestep_embedding(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb, dropout):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout) if temb else None
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(F.silu(e))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.o, self.h = gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).unbind(1)
        a = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.o(a.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=64, mults=(1, 2, 2, 4), n_res=2, attn_res=(16, 8),
                 dropout=0.1, time_emb=False, size=64):
        super().__init__()
        temb = 4 * base if time_emb else 0
        self.base = base
        self.temb = nn.Sequential(nn.Linear(base, temb), nn.SiLU(), nn.Linear(temb, temb)) if temb else None
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chans, c, res = [base], base, size
        self.down = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, base * m, temb, dropout)])
                c = base * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.down.append(blk)
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, temb, dropout), Attn(c), ResBlock(c, c, temb, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), base * m, temb, dropout)])
                c = base * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.up.append(blk)
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(gn(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))

    @staticmethod
    def _run(blk, h, e):
        for layer in blk:
            h = layer(h, e) if isinstance(layer, ResBlock) else layer(h)
        return h

    def forward(self, x, t=None):
        e = None
        if self.temb is not None:
            e = self.temb(timestep_embedding(t, self.base))
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = self._run(blk, h, e)
            hs.append(h)
        h = self._run(self.mid, h, e)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = torch.cat([h, hs.pop()], 1)
            h = self._run(blk, h, e)
        return self.out(h)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for kw in (dict(in_ch=1), dict(in_ch=2, time_emb=True)):
        net = UNet(**kw)
        x = torch.randn(2, kw["in_ch"], 64, 64)
        y = net(x, torch.tensor([3, 500]) if kw.get("time_emb") else None)
        print(kw, tuple(y.shape), f"{n_params(net) / 1e6:.1f}M params")
