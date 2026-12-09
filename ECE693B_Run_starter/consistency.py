#!/usr/bin/env python3
"""
consistency.py -- does a reconstructed BP image agree with the measured phaseless envelope stack?

A DOLPH-style measurement check that needs no retraining. For a candidate image x (a diffusion sample,
in the to_model domain of the cache), predict the envelope stack it implies and compare it with the
measured ENVSj of that scene:

    a(px)        = linear amplitude of x (to_model inverted: undo the dB window and R^2 range gain)
    P(k, r)      = sum_px a(px)^(2*gamma) * g(r - R_k(px))^2       incoherent (random-phase) power sum
    env_pred     = sqrt(P)                                          predicted envelope, rail pos k, slant r
    score(x, y)  = corr( env_pred , y )                             scale-free Pearson correlation in LINEAR
                                                                    amplitude; y = measured |ENVSj|
    (Correlation of log envelopes was tried first: it is dominated by clutter and barely notices an invented
    target, 58-67% in consistency_check.py; linear correlation weights the bright returns where targets live.)

g is the P452 pulse envelope (Gaussian, sigma_r = c / (4 pi sigma_f), sigma_f from the -10 dB band 4.0-4.5 GHz),
R_k(px) the slant range from rail position k at the nominal 5.25 ft height (as in envstack.AlignedStack).
gamma < 1 compensates for back-projection's coherent gain, which makes point targets ~15 dB brighter
relative to clutter in a BP image than in the raw envelopes. gamma and the width are fitted on training
shard 2 (fit_settings), and tested on validation shard 1 (__main__).

The operator is B (61*191 x 4096), sparse, applied to a^(2*gamma); it is the incoherent transpose of the
envelope back-projection that makes ENVj. It ignores interference between scatterers, so it is a check
on WHERE energy sits (which hyperbolas exist), not on exact amplitudes.

    from consistency import ConsistencyScorer
    cs = ConsistencyScorer()                      # builds B once (~1 s)
    s = cs.score(samples_model_domain, stack_linear)   # samples (N, K, 64, 64) or (N, 64, 64); stack (N, 61, 191)
"""
import numpy as np
from scipy import sparse

FT = 0.3048
C0 = 299792458.0
H_NOMINAL = 5.25 * FT
FC, BW10 = 4.25e9, 0.50e9                      # gen_p452_bp_scenes.m pulse
SIGMA_R = C0 / (4 * np.pi * (BW10 / 2) / np.sqrt(2 * np.log(10)))     # ~0.205 m (two-way envelope, range units)
FLOOR_DB = -50.0


def grid(n=64, scene_ft=20.0):
    w = scene_ft * FT
    dx = w / n
    return -w / 2 + dx / 2 + np.arange(n) * dx, dx / 2 + np.arange(n) * dx


def default_axes():
    """Slant-range axis and rail positions of /ENVSj (identical in every v3 shard)."""
    dr, cal, decim, lo, hi = 0.0091536, 3.0, 4, 0.9, 7.9
    i0 = int(np.ceil((lo + cal) / dr)); i1 = int(np.floor((hi + cal) / dr))
    nb = (i1 - i0 + 1) // decim
    slant = ((i0 + np.arange(nb) * decim) + (decim - 1) / 2) * dr - cal
    rail = (np.arange(61) - 30) * 0.02
    return slant, rail


def range_gain(p=2.0, h_ft=5.25, ref_ft=10.0, max_db=20.0, n=64):
    xs, ys = grid(n)
    X, Y = np.meshgrid(xs, ys)
    R = np.sqrt(X ** 2 + Y ** 2 + (h_ft * FT) ** 2)
    g_db = np.clip(20 * p * np.log10(R / np.hypot(ref_ft * FT, h_ft * FT)), -max_db, max_db)
    return 10 ** (g_db / 20)


def from_model(x, range_comp=2.0):
    """to_model domain [-1, 1] -> linear amplitude, up to one scale factor per image (exact inverse of
    p452_bp_dataset.to_model apart from the clipping at the -50 dB floor and +6 dB ceiling)."""
    d = (np.asarray(x, np.float64) + 1) / 2 * (6.0 - FLOOR_DB) + FLOOR_DB
    a = 10 ** (d / 20)
    return a / range_gain(range_comp) if range_comp else a


class ConsistencyScorer:
    def __init__(self, gamma=1.25, width=0.35, h=H_NOMINAL, slant=None, rail=None, n=64, kind="lin"):
        self.kind = kind
        slant, rail = (default_axes() if slant is None else (np.asarray(slant), np.asarray(rail)))
        self.slant, self.rail, self.gamma = slant, rail, gamma
        xs, ys = grid(n)
        X, Y = np.meshgrid(xs, ys)
        sig = SIGMA_R * width
        dr = slant[1] - slant[0]
        half = int(np.ceil(4 * sig / dr))
        rows, cols, vals = [], [], []
        px = np.arange(n * n)
        for k, u in enumerate(rail):
            R = np.sqrt((X.ravel() - u) ** 2 + Y.ravel() ** 2 + h ** 2)
            j0 = np.round((R - slant[0]) / dr).astype(int)
            for o in range(-half, half + 1):
                j = j0 + o
                ok = (j >= 0) & (j < len(slant))
                g2 = np.exp(-((slant[j[ok]] - R[ok]) ** 2) / sig ** 2)      # g^2, g = exp(-r^2 / 2 sig^2)
                rows.append(k * len(slant) + j[ok]); cols.append(px[ok]); vals.append(g2)
        self.B = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(len(rail) * len(slant), n * n))

    def predict(self, amp):
        """amp: (..., 64, 64) linear amplitude -> predicted envelope stack (..., 61, n_slant)."""
        a = np.asarray(amp, np.float64)
        lead = a.shape[:-2]
        p = a.reshape(-1, a.shape[-2] * a.shape[-1]) ** (2 * self.gamma)
        P = (self.B @ p.T).T
        return np.sqrt(np.maximum(P, 0)).reshape(*lead, len(self.rail), len(self.slant))

    @staticmethod
    def _corr_log(pred, obs, eps_rel=1e-3):
        """Pearson correlation of log envelopes per item, over the last two axes."""
        lp = np.log(pred + eps_rel * np.median(pred, axis=(-1, -2), keepdims=True) + 1e-30)
        lo = np.log(obs + eps_rel * np.median(obs, axis=(-1, -2), keepdims=True) + 1e-30)
        lp = lp - lp.mean(axis=(-1, -2), keepdims=True)
        lo = lo - lo.mean(axis=(-1, -2), keepdims=True)
        return (lp * lo).sum((-1, -2)) / np.sqrt((lp ** 2).sum((-1, -2)) * (lo ** 2).sum((-1, -2)) + 1e-30)

    def score_amp(self, amp, stack):
        """amp (N, [K,] 64, 64) linear; stack (N, 61, n_slant) measured linear |ENVSj| -> (N, [K])."""
        pred = self.predict(amp)
        obs = np.asarray(stack, np.float64)
        if pred.ndim == 4:                                  # (N, K, ...) samples
            obs = obs[:, None]
        return self._corr_log(pred, obs) if self.kind == "log" else self._corr_lin(pred, obs)

    @staticmethod
    def _corr_lin(pred, obs):
        """Pearson correlation of linear envelopes per item, over the last two axes."""
        p = pred - pred.mean(axis=(-1, -2), keepdims=True)
        o = obs - obs.mean(axis=(-1, -2), keepdims=True)
        return (p * o).sum((-1, -2)) / np.sqrt((p ** 2).sum((-1, -2)) * (o ** 2).sum((-1, -2)) + 1e-30)

    def score(self, x_model, stack, range_comp=2.0):
        """Samples in the cache's to_model domain (N, [K,] [1,] 64, 64) -> consistency (N, [K])."""
        x = np.asarray(x_model, np.float32)
        if x.shape[-3] == 1:
            x = x[..., 0, :, :]
        return self.score_amp(from_model(x, range_comp), stack)


def stack_from_model(stack_model, slant_m, range_comp=2.0):
    """Cached stack (prep_cache: to_model of |ENVSj| with slant-range compensation) -> linear |ENVSj| up to a
    per-scene scale (enough for the scale-free score)."""
    d = (np.asarray(stack_model, np.float64) + 1) / 2 * (6.0 - FLOOR_DB) + FLOOR_DB
    a = 10 ** (d / 20)
    if range_comp:
        ref = np.hypot(10 * FT, 5.25 * FT)
        a = a / np.clip((np.asarray(slant_m) / ref) ** range_comp, 0.1, 10)[None, None, :]
    return a


def reweight(samples, stack_lin, taus=(0.002, 0.005, 0.01), scorer=None, batch=50):
    """samples (N, K, [1,] H, W) in the to_model domain; stack_lin (N, 61, n_slant) linear.
    -> dict: "best" (N, [1,] H, W) the most consistent sample, "wmean_tau<t>" softmax-weighted means,
       "scores" (N, K) consistency of every sample."""
    cs = scorer or ConsistencyScorer()
    s = np.asarray(samples, np.float32)
    sc = np.concatenate([cs.score(s[i:i + batch], stack_lin[i:i + batch]) for i in range(0, len(s), batch)])
    out = {"scores": sc, "best": s[np.arange(len(s)), sc.argmax(1)]}
    for t in taus:
        w = weights(sc, t).astype(np.float32)
        out[f"wmean_tau{t:g}"] = (w.reshape(w.shape + (1,) * (s.ndim - 2)) * s).sum(1)
    return out


def weights(scores, tau):
    """Softmax over the K samples of each scene with temperature tau (scores are correlations, ~0.5-0.9).
    tau -> inf: plain mean; tau -> 0: keep only the most consistent sample."""
    z = (scores - scores.max(1, keepdims=True)) / tau
    w = np.exp(z)
    return w / w.sum(1, keepdims=True)
