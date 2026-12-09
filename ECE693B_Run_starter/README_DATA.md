# P452 back-projection training data (v3)

Simulated rail-SAR scenes for the phaseless / no-autofocus reconstruction project, processed through a
MATLAB port of `sar_processor_p452.run_backprojection`, and calibrated against a real on-ground P452 scan
(2026-11-08 13:20:47, 4.5 in x 12 in steel pipe on the ground, broadside, 10 ft out).

## Folders

| Folder | Contents | Use |
|---|---|---|
| `data_bp_v3/` | 40 shards x 500 = 20,000 scenes | training (hold out shard 1 for validation) |
| `data_bp_v3_test/` | 2 shards x 500 = 1,000 scenes, different random seed | final test only, never train on it |
| `data_bp_v2/`, `data_bp/` | earlier versions | superseded: more clutter, no SCR / target-only / stack fields |

## What changed in v3 (after Run's first training round)

- **Less clutter.** Clutter gain -15 to +8 dB (was -5 to +18) and raw SNR 8-30 dB (was 3-30). Measured on the
  first production shard: per-target SCR median 6.4 dB, 68% of targets above 0 dB, 52% above 6 dB, 40% above
  10 dB. The 11/08 real scan's image statistics are still inside the simulated range (these are per-image
  normalised and barely move with the clutter level).
- **True per-target SCR** (`/scr`) from a **target-only back-projection** (`BPT`), replacing the brightness proxy.
- **Phaseless envelope stack** (`ENVSj`, 61 rail positions x 191 range bins) - the full phaseless measurement.
  `ENVj` (its incoherent back-projection) throws away the cross-range information; the stack keeps it, because
  each target's hyperbola has its apex at the target's cross-range position.
- **Range compensation** in `to_model()` (default R^2 amplitude, i.e. 40 log10 R in power, capped +/-20 dB,
  referenced to 10 ft): this flattens the typical clutter level over 5-20 ft so far targets are not buried by
  the near-range fan. Far targets actually have *better* local SCR than near ones.
- `p452_metrics.py`: fan-masked PSNR, mean-image floor, sample averaging, per-target contrast, detection by SCR bin.

## Per scene (64 x 64 pixels = 20 ft x 20 ft, 9.5 cm pixels)

Rows = ground range 0 to 20 ft from directly below the rail; columns = cross-range -10 to +10 ft (rail centred).

| Field | Meaning |
|---|---|
| `X` | complex ground-truth reflectivity |
| `BP` | coherent back-projection, nominal rail positions (the "proper image") |
| `BPj` | coherent back-projection of data taken with platform position errors (what you get without autofocus) |
| `ENVj` | envelope-only (phaseless) back-projection of the same position-error data: the phase-retrieval input |
| `scene` | 14 per-scene parameters (moisture, roughness, height, clutter scale, counts of rocks, fragments, trees, targets...) |
| `targets` | up to 4 targets: present, type, x, y [m], yaw, tilt [deg], diameter, length [m], condition, lift [m] |
| `acq` | SNR [dB], position-error std along / range / vertical [m], true antenna height [m], beamwidths el / az [deg] |
| `BPT` | coherent back-projection of the UXO scatterers only (noise-free, nominal geometry) |
| `scr` | per-target signal-to-clutter ratio [dB] = 20log10(max BPT / rms(BP - BPT)) in the target footprint + 0.2 m; NaN = no target |
| `ENVSj` | phaseless envelope stack of the position-error data: 61 rail positions x 191 slant bins (0.9-7.9 m, 3.66 cm); attrs `slant_range_m`, `rail_x_m` |
| `raw`, `rawj` | raw 61 x 1344 impulse cubes (nominal / with errors) for every 50th scene, plus `rawj_err` (true errors) |

Load with `p452_bp_dataset.py` (handles MATLAB's reversed axes):

```python
from p452_bp_dataset import P452BPDataset
pairs = P452BPDataset("data_bp_v3", inputs="ENVj",  target="BP", shards=range(2, 41))  # conditional, image input
stack = P452BPDataset("data_bp_v3", inputs="ENVSj", target="BP", shards=range(2, 41))  # conditional, stack input (61x191)
prior = P452BPDataset("data_bp_v3", inputs=None,    target="BP", shards=range(2, 41))  # unconditional prior
val   = P452BPDataset("data_bp_v3", inputs="ENVj",  target="BP", shards=[1], flip_aug=False)
x, y, meta = val[0]      # meta["targets"] (nT x 10, mirrored with the image), meta["scr"] (nT,)
```

Use magnitudes only. The impulse BP keeps the carrier phase (period ~3.5 cm in range), which aliases on this grid.
`to_model()` maps |image| to [-1, 1]: R^2 range compensation, divide by the 99.5th percentile, 50 dB log window.
Apply the same function to real scans (`to_model(abs(out["bp"]))`, `to_model(abs(out["env_stack"]), slant_m=out["env_slant_m"])`).

## Real scans into the same format

```python
from p452_training_grid import load_scan, process_on_training_grid
cube, p = load_scan("sar_p452_YYYYmmdd_HHMMSS_raw.npz", h_radar_ft=5.25)   # override the sidecar height
out = process_on_training_grid(cube, p)   # out["bp"], out["env"], out["env_stack"] + out["env_slant_m"]
```

Verified: identical to `run_backprojection` on real scans (difference 0); matches the MATLAB port on the saved
simulated cubes to ~4e-8 for BP and ~7e-8 for the envelope stack (single-precision rounding).

## Simulation settings (v2)

- Geometry: 1.2 m rail, 61 positions at 2 cm, antenna 5.0-5.5 ft above the scene ground (processor assumes 5.25 ft),
  30 deg depression, HH. Range window 0-12.3 m at 0.915 cm/sample, 3.0 m hardware offset.
- Pulse: Gaussian spectrum at 4.25 GHz, -10 dB over 4.0-4.5 GHz (measured from real scans).
- Effective beam drawn per scene: elevation 25-45 deg, azimuth 60-80 deg. The datasheet says 50 / 80 deg; the
  real scan's range profile is fitted best by about 30 deg in elevation (range-profile error 1.9 dB vs 3.7 dB with the datasheet values).
- Ground: Oh (1992) HH backscatter with Topp permittivity, moisture 5-35 %, roughness 0.3-3 cm, slopes, undulation,
  vegetation patches, gamma texture; per-scene clutter gain -15 to +8 dB.
- Objects: 0-10 rocks, 0-5 metal fragments, trees (40 % of scenes, may stand outside the image), 0-4 targets
  (15 % empty) from: 40 mm grenade, 60 / 81 mm mortar, 105 / 155 mm projectile, 2.75 in rocket, and the lab's
  4.5 in x 12 in pipe (weighted 3x). 10 % of targets sit on a 0.25-0.40 m support (bucket experiments).
- Raw-data SNR 8-30 dB. The low end stands in for structured residuals seen in real data (impulse timing
  jitter on the antenna coupling, moving vegetation) that white noise alone does not reproduce.
- Platform errors (jittered copy): smooth random, std up to 1 cm along the rail, 2 cm in range, 2 cm vertical.

## Calibration evidence (v2; v3 lowered the clutter afterwards, see above)

Eight image statistics (percentiles, share of bright pixels, range fall-off, envelope-image floor and contrast).
Percentile rank of each real scan among 500 production scenes:

| Real scan | p10 | p50 | p90 | % > -10 dB | mid-near | far-near | env p10 | env CV |
|---|---|---|---|---|---|---|---|---|
| 11/08 pipe on ground | 60 | 90 | 93 | 96 | 27 | 8 | 46 | 37 |
| 08/04 lifted pipes (1) | 8 | 11 | 5 | 9 | 100* | 69 | 31 | 44 |
| 08/04 lifted pipes (2) | 8 | 8 | 3 | 8 | 100* | 72 | 29 | 47 |

\* driven by the nearby tree in the 10-15 ft band of that scene.

## Known gaps

- **Mean-removal ghosts.** The processor's slow-time mean removal (same as the lab code) leaves a negative copy
  of each strong target's average return, which back-projects to a blob on the centre line (cross-range 0) at that
  target's range. Visible in `BPT`; also present in real images. Expect false alarms on the centre line.
- The 11/08 scan's strongest return (about 12 ft, slant 4.0-4.3 m) is ~0.6 m beyond where a ground target at
  10 ft should appear; its source is unidentified. A corner-reflector scan at a taped position would settle the range offset.
- Real envelope-only images show sharper discrete range rings than the simulation.
- UXO scattering is a Tier-1 heuristic model; CAD physical-optics tables (`make_uxo_stl.m`, `cad/`) are the next upgrade.
