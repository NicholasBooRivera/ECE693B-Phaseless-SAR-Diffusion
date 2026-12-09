#!/usr/bin/env python3
"""
p452_bp_dataset.py -- PyTorch-ready loader for the simulated P452 back-projection shards (v3).

Each shard (p452_bp_shardNNN.h5, 500 scenes) was written by gen_p452_bp_scenes.m. MATLAB is
column-major, so h5py returns axes reversed; this loader undoes that. Images come out as (64, 64)
with rows = ground range (0 -> 20 ft) and columns = cross-range (-10 -> +10 ft).

    from p452_bp_dataset import P452BPDataset
    ds = P452BPDataset("data_bp_v3", inputs="ENVj", target="BP")       # conditional pairs
    ds = P452BPDataset("data_bp_v3", inputs="ENVSj", target="BP")      # envelope STACK -> image
    ds = P452BPDataset("data_bp_v3", inputs=None, target="BP")         # unconditional prior
    x_in, x_tgt, meta = ds[0]       # meta["scr"] = true per-target SCR [dB], meta["targets"] ...

Image fields (64 x 64):
    X     complex ground-truth reflectivity
    BP    coherent back-projection, nominal rail positions          (the "proper image")
    BPj   coherent back-projection of data with platform position errors (no autofocus)
    ENVj  envelope-only (phaseless) back-projection of the same jittered data
    BPT   coherent back-projection of the UXO scatterers ONLY (noise-free, nominal geometry)
Stack field (61 rail positions x 191 slant-range bins, 0.9-7.9 m, 3.66 cm):
    ENVSj per-position envelope |analytic| of the jittered data -- the full phaseless measurement.
          Unlike ENVj it keeps each target's hyperbola, i.e. the cross-range information.
Per-scene vectors: scene (14), targets (4 x 10), acq (7), scr (4; NaN = no target).
"""
from pathlib import Path

import h5py
import numpy as np

FT = 0.3048
FIELDS = {"X": ("/X_re", "/X_im"), "BP": ("/BP_re", "/BP_im"), "BPj": ("/BPj_re", "/BPj_im"),
          "ENVj": ("/ENVj", None), "BPT": ("/BPT_re", "/BPT_im"), "ENVSj": ("/ENVSj", None)}


def _grid(n=64, scene_ft=20.0):
    w = scene_ft * FT
    dx = w / n
    xs = -w / 2 + dx / 2 + np.arange(n) * dx
    ys = dx / 2 + np.arange(n) * dx
    return xs, ys


def range_gain(shape=(64, 64), p=2.0, h_ft=5.25, ref_ft=10.0, max_db=20.0):
    """Amplitude gain (R / R_ref)^p on the training grid (R = slant range from the rail centre).
    p = 2 undoes two-way spreading and makes the typical clutter level flat over 5-20 ft.
    Capped at +/- max_db. Use p = 0 to disable."""
    xs, ys = _grid(shape[0])
    X, Y = np.meshgrid(xs, ys)
    R = np.sqrt(X ** 2 + Y ** 2 + (h_ft * FT) ** 2)
    Rref = np.hypot(ref_ft * FT, h_ft * FT)
    g_db = np.clip(20 * p * np.log10(R / Rref), -max_db, max_db)
    return 10 ** (g_db / 20)


def to_model(mag, range_comp=2.0, pct=99.5, floor_db=-50.0, slant_m=None):
    """|image| (64x64) or |envelope stack| -> float32 in [-1, 1].
    1) optional range compensation (R^range_comp amplitude), 2) divide by the 99.5th percentile,
    3) dB, clipped to [floor_db, +6], 4) linear map to [-1, 1].
    Apply the SAME call to real scans (p452_training_grid output)."""
    mag = np.asarray(mag, float)
    if range_comp:
        if mag.shape == (64, 64):
            mag = mag * range_gain(mag.shape, p=range_comp)
        elif slant_m is not None:                      # envelope stack: gain along slant range
            ref = np.hypot(10 * FT, 5.25 * FT)
            mag = mag * np.clip((np.asarray(slant_m) / ref) ** range_comp, 0.1, 10)[None, :]
    a = mag / (np.percentile(mag, pct) + 1e-12)
    d = np.clip(20 * np.log10(a + 1e-12), floor_db, 6.0)
    return ((d - floor_db) / (6.0 - floor_db) * 2 - 1).astype(np.float32)


def read_field(f, name, i):
    re, im = FIELDS[name]
    a = f[re][i].T
    if im is not None:
        a = a + 1j * f[im][i].T
    return a


def targets_table(f, i):
    """(nT x 10) array of present targets: present,type,x,y,yaw_deg,tilt_deg,diam,length,cond,lift."""
    t = f["/targets"][i].T
    return t[t[:, 0] > 0]


# --- fixed-slot helpers used by prep_cache.py / check_cache.py (Run) --------------------------------
TARGET_FIELDS = ["present", "type", "x", "y", "yaw_deg", "tilt_deg", "diam", "length", "cond", "lift"]


def read_targets(f, i):
    """All 4 target slots of scene i as (4, 10), columns = TARGET_FIELDS (absent slots: present = 0)."""
    return np.asarray(f["/targets"][i], dtype=np.float32).T.copy()


def flip_targets(t):
    """Mirror (..., 4, 10) target labels with a left-right image flip: x -> -x, yaw -> 180 - yaw
    (yaw = tail->nose angle from +x in [0, 180), gen_uxo_scenes.m). Same rule as __getitem__."""
    t = t.copy()
    on = t[..., 0] > 0.5
    t[..., 2] = np.where(on, -t[..., 2], t[..., 2])
    t[..., 4] = np.where(on, 180.0 - t[..., 4], t[..., 4])
    return t


class P452BPDataset:
    def __init__(self, folder, inputs="ENVj", target="BP", shards=None, flip_aug=True, range_comp=2.0):
        self.files = sorted(Path(folder).glob("p452_bp_shard*.h5"))
        if shards is not None:
            self.files = [f for f in self.files if int(f.stem[-3:]) in set(shards)]
        self.index = []
        for fi, f in enumerate(self.files):
            with h5py.File(f, "r") as h:
                n = h["/BP_re"].shape[0]
            self.index += [(fi, i) for i in range(n)]
        self.inputs, self.target, self.flip_aug, self.rc = inputs, target, flip_aug, range_comp
        self._h = {}

    def __len__(self):
        return len(self.index)

    def _file(self, fi):
        if fi not in self._h:
            self._h[fi] = h5py.File(self.files[fi], "r")
        return self._h[fi]

    def _prep(self, f, name, i):
        a = np.abs(read_field(f, name, i))
        slant = f["/ENVSj"].attrs["slant_range_m"].ravel() if name == "ENVSj" else None
        return to_model(a, range_comp=self.rc, slant_m=slant)[None]

    def __getitem__(self, k):
        fi, i = self.index[k]
        f = self._file(fi)
        tgt = self._prep(f, self.target, i)
        inp = None if self.inputs is None else self._prep(f, self.inputs, i)
        flip = self.flip_aug and np.random.rand() < 0.5
        # rail centred in cross-range -> a left-right mirror is a physically valid scene.
        # (For ENVSj the mirror is the rail-position axis, which is axis 1 of the (61, 191) stack.)
        if flip:
            tgt = tgt[..., ::-1].copy()
            if inp is not None:
                inp = (inp[:, ::-1, :] if self.inputs == "ENVSj" else inp[..., ::-1]).copy()
        tt = targets_table(f, i)
        if flip and len(tt):
            tt = tt.copy(); tt[:, 2] *= -1; tt[:, 4] = 180 - tt[:, 4]
        meta = dict(scene=f["/scene"][i], targets=tt, acq=f["/acq"][i],
                    scr=f["/scr"][i][: len(tt)] if "/scr" in f else None,
                    flipped=flip, file=self.files[fi].name, idx=i)
        return (tgt, meta) if inp is None else (inp, tgt, meta)


def describe(folder):
    ds = P452BPDataset(folder)
    with h5py.File(ds.files[0], "r") as f:
        print("shards:", len(ds.files), " scenes:", len(ds))
        for k in ["/scene", "/targets", "/acq"]:
            print(k, "fields:", f[k].attrs["names"])
        if "/scr" in f:
            print("/scr:", f["/scr"].attrs["definition"])
            print("/ENVSj:", f["/ENVSj"].shape[1:][::-1], "(rail positions x slant bins)")
        print("uxo types:", f.attrs["uxo_types"])


if __name__ == "__main__":
    import sys
    describe(sys.argv[1] if len(sys.argv) > 1 else "data_bp_v3")
