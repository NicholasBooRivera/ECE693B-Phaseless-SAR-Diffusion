# Two-direction (N + W) model: what to do in the morning

## 1. Check the simulated data finished (on the PC)

- Folder `ECE693B_SAR\data_bp_v4ma` should hold 40 files, `p452_bp_shard001.h5` … `p452_bp_shard040.h5`, about 32 MB each.
- Folder `ECE693B_SAR\data_bp_v4ma_test` should hold 2 shards.
- Progress logs: `v4ma_log_1.txt`, `v4ma_log_2.txt`, `v4ma_log_3.txt`.
- If any shard is missing, run `launch_v4ma.bat` again. Shards that already exist are skipped.

Each scene is the same kind of random UXO scene as `data_bp_v3`, imaged twice:

- **Pass 1** (rail at (10, 0) ft looking north): fields BP, BPj, ENVj, BPT, ENVSj.
- **Pass 2** (rail at (20, 10) ft looking west): fields BPW, BPjW, ENVjW, BPTW, ENVSjW, each in pass 2's own frame.

The pass-2 data has its own platform errors and noise, freshly drawn ground speckle, and aspect-dependent target strength and shadows. In total there are 20,000 training scenes and 1,000 test scenes.

## 2. Copy to the A100 (into `rw_work/`)

- The two folders `data_bp_v4ma/` and `data_bp_v4ma_test/` (no zip needed).
- These scripts, which replace the old ones: `prep_cache.py`, `envstack.py`, `train_ddpm.py`, `common.py`, `eval_recon.py`.
- New scripts: `ma_common.py`, `ma_eval.py`, `real_ma.py`, `run_ma_a100.sh`.
- The folder `rw_work/real_scans_nov16/`, which is already on the PC and holds the 8 Nov 16 raw files:
  - N scans: `sar_p452_20261116_183250`, `_183820`, `_184744`, `_185910`.
  - W scans: `_194427`, `_194736`, `_194915`, `_195218`.
  - All have the suffix `_raw.npz`.

The changed old scripts still run the earlier v3 work exactly as before. The new parts only switch on with `P452_DATA=v4ma`.

## 3. Run

```
cd rw_work
nohup bash run_ma_a100.sh > ma.log 2>&1 &
tail -f ma.log
```

The script runs these steps:

1. Builds the cache.
2. Trains `ddpm_envsj2_v4ma`, with the same settings as `ddpm_envsj_v3`: 50k steps, batch 64, lr 2e-4, linear, eps, EMA 0.9999. The only change is that its condition is both passes' envelope stacks (122 channels).
3. Runs `ma_eval.py`, the simulation test at equal false alarms. It compares:
   - the true image, pass 1;
   - the true images from both passes;
   - the old one-direction model on pass 1;
   - the old one-direction model on each pass, then combined;
   - the new two-direction model.
4. Runs `real_ma.py`, the 4 real Nov 16 pairs.
5. Zips everything into `ma_results.zip`. Send that back.

Expect about the same time as the v3 training (roughly 3–4 h), plus about 1 h for the evaluation sampling.

## Notes

- Nov 16 scans use calibration offset 3.0 m (the default), not the 3.535 m that Nov 8 needed. This was checked on the coherent images against the drawing's ISO positions.
- The left-right mirror augmentation is off for this model, because mirroring one rail does not mirror the other.
