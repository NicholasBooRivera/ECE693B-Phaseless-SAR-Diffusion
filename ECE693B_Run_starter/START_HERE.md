# Start here (Run) - data v3

**The data comes in two zips (each under 4 GB). Unzip both into the same empty folder**; part 2 only adds
`data_bp_v3/` shards 21-40 next to part 1's shards 1-20.

Everything needed to start training the diffusion model for phaseless / no-autofocus P452 imaging.

## 1. Set up (5 min)

```bash
pip install -r requirements.txt      # numpy scipy h5py matplotlib (+ torch for training)
python quickstart_check.py           # loads the data, batches it, runs the real scans, writes quickstart_check.png
```

## 2. What's in this folder

| Path | What |
|---|---|
| `data_bp_v3/` | **Training data**: 40 shards x 500 = 20,000 simulated scenes (HDF5). Use shard 1 for validation. |
| `data_bp_v3_test/` | **Test data**: 1,000 scenes with a different seed. Final numbers only; never train or tune on it. |
| `p452_metrics.py` | Fan-masked PSNR, mean-image floor, sample averaging, per-target contrast, detection by SCR bin. |
| `p452_bp_dataset.py` | `P452BPDataset` loader + `to_model()` normalisation (fixes MATLAB's reversed axes). |
| `p452_training_grid.py` | Puts real P452 captures on the same 64x64 grid through the lab's exact back-projection chain. |
| `real_scans/` | Real captures: 11/08 pipe on the ground (10 ft, broadside); 08/04 two pipes on buckets (9 ft). |
| `quickstart_check.py` | Sanity check, run first. |
| `README_DATA.md` | Full data format, simulation settings, calibration evidence, known gaps. |
| `figures/` | Real vs simulated comparisons, example scenes. |
| `matlab/` | The generators, for reference or regenerating (Nick runs these). |

## 3. The data in one paragraph

Each scene is a 20 ft x 20 ft patch in front of the 1.2 m rail, 64x64 pixels (9.5 cm). Rows = ground range
0 to 20 ft, columns = cross-range -10 to +10 ft. Per scene: `BP` = coherent back-projection with perfect rail
positions (**the target image**), `BPj` = coherent BP with platform position errors (no autofocus),
`ENVj` = envelope-only BP of the same data, i.e. **no phase** (the phase-retrieval input), `X` = true
reflectivity, plus labels for every UXO (type, x, y, yaw, size...). New in v3: `BPT` = back-projection of the
UXO alone, `scr` = true per-target signal-to-clutter ratio, and `ENVSj` = the phaseless **envelope stack**
(61 rail positions x 191 range bins), which keeps the left-right information that `ENVj` loses.
Use magnitudes, mapped with `to_model()` (now with R^2 range compensation so far targets aren't buried).

## 4. Suggested first steps

1. **Unconditional prior** on `BP`: `P452BPDataset("data_bp_v3", inputs=None, target="BP", shards=range(2, 41))`,
   a U-Net DDPM (10-35M params) at 64x64. Check samples look like the training images.
2. **Conditional model** (the professor's "conditional model with a U-Net backbone"): `inputs="ENVj"`,
   `target="BP"`, concatenate the input as an extra channel. This is the fastest path to a demo.
   For the phaseless task, use `inputs="ENVSj"` (61 x 191 stack -> 64 x 64 image) instead of `ENVj`.
3. Baseline to beat: the input itself, the mean training image, and a plain supervised U-Net (MSE) on the same pairs.
4. Report with `p452_metrics.py`: fan-masked PSNR **minus the mean-image floor**, the mean of ~8 samples vs
   regression, and detection on targets with SCR > 6 dB separately from all targets.
5. Evaluate on shard 1 during development, `data_bp_v3_test` at the end, then on `real_scans/` through
   `p452_training_grid.py` with `h_radar_ft=5.25`.

The original plan, findings and work split are in the project doc "Phaseless SAR Diffusion: Status and Handoff".

## 5. Things to know

- Magnitudes only: the impulse back-projection keeps the carrier phase, which aliases on this grid.
- Left-right flips are physically valid (the rail is centred) and are on by default in the loader.
- Real sidecars say `h_radar_ft = 6.0`, but the antenna is actually 5.0-5.5 ft above the ground. Always pass `h_radar_ft=5.25`.
- Strong targets leave a mean-removal ghost on the centre line (cross-range 0) at their range; it's in the lab processor too.
- The 11/08 scan's brightest spot (~12 ft) is ~0.6 m farther than the pipe should appear; its source is unknown. Don't treat it as the pipe.
