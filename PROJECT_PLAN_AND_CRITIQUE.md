# ECE 693B Final Project: Record, Plan and Critique

Conditional diffusion reconstruction of phaseless P452 SAR images for UXO detection (Nicholas Boo-Rivera and Run Xu).

This file is the project's single running record. It covers:
- where everything is;
- what was run, how, and what it gave;
- how the proposal holds up against the results;
- what is left to do;
- what went wrong along the way.

Last updated 2026-11-30. Earlier versions are in git history.

Unless stated otherwise, numbers are on data v3 validation: shard 1, 500 scenes, 965 targets, 497 of them with SCR > 6 dB, and 54 empty scenes. The test set is untouched.

**Contents**
1. Folder guide
2. Housekeeping: what can be deleted
3. Timeline
4. Experiment register
5. Results
6. The proposal against the evidence
7. Critique
8. Plan to finish
9. Problems and fixes
10. Settled points from the first critique
11. Open questions
12. How to reproduce

## 1. Folder guide

```
693B final project/
├── PROJECT_PLAN_AND_CRITIQUE.md      this file: the running record
├── _TO_DELETE/                        items gathered for deletion (git-ignored; section 2)
├── docs/
│   ├── proposals/
│   │   ├── 2026-10-16_proposal_token_pruning.pdf     first proposal (token pruning; superseded)
│   │   ├── 2026-11-27_proposal_token_pruning.pdf     the same proposal, later export (superseded)
│   │   ├── 2026-11-28_proposal_revised_diffusion.pdf the revised proposal answering the instructor's feedback
│   │   └── 2026-11-29_proposal_revised_v2.md         the revision rewritten against the v3 results (current)
│   └── references/                    papers (git-ignored, copyright): Shoushtari2022_DOLPH.pdf
├── ECE693B_Run_starter/               all code and data (one tree, runs unchanged on the laptop and Jetstream2)
│   ├── START_HERE.md, README_DATA.md  Nick's starter documentation for the dataset and loader
│   ├── data_bp_v3/, data_bp_v3_test/  raw v3 HDF5 shards from Nick (git-ignored)
│   ├── (data_bp_v2*/ moved to _TO_DELETE/, see section 2)
│   ├── cache_v3/, cache_v2/           preprocessed .npy caches that training reads (git-ignored)
│   ├── matlab/                        Nick's simulator and back-projection chain
│   ├── real_scans/                    three real P452 scans (.json tracked, raw .npz ignored)
│   ├── figures/                       data and quick-check figures
│   ├── runs/<run>/                    one folder per training run: config.json, train.csv, val/sample csv, figures;
│   │                                  checkpoints (*.pt) are git-ignored
│   ├── runs/eval/<data>_<split>/      one JSON per scored method (eval_recon.py); sample caches (.npy) ignored
│   ├── results/RESULTS_v3_val.md/.csv every method in one comparison table (results_table.py) -- for the report
│   ├── logs/                          console logs of laptop jobs, and of cloud jobs once fetched
│   └── *.py, *.sh, *.ps1              code and job scripts (below)
└── .venv/                             Python environment (git-ignored)
```

**Code**

| File | Purpose |
|---|---|
| `prep_cache.py`, `check_cache.py` | Build and verify `cache_<data>/` from the HDF5 shards |
| `prep_apparent.py` | Step A0: detector labels at each target's apparent position |
| `common.py` | Shared plumbing: runs, resume, logging, data loading, data-version guard |
| `envstack.py` | Step B: delay-aligned envelope stack (61 × 64 × 64) and the `Conditioner` input |
| `unet.py` | The shared U-Net backbone (about 18 M parameters) |
| `detector.py` | CNN heatmap detector, with a free-response evaluation |
| `train_regress.py` | Regression baseline (MSE) |
| `train_ddpm.py` | Conditional diffusion, all variants and samplers (section 5.5) |
| `eval_recon.py` | The scorecard: every reconstruction, scored by one detector |
| `results_table.py` | Collects every scored method into `results/RESULTS_<data>_<split>.md/.csv` |
| `p452_bp_dataset.py`, `p452_metrics.py`, `p452_training_grid.py`, `quickstart_check.py` | Nick's loader, metrics, real-scan chain and quick check |

**Job scripts**

| File | Purpose |
|---|---|
| `laptop_queue_v3.sh` | Step A queue on the laptop |
| `cloud_queue_all.sh` | Every diffusion variant and sampler on the A100 |
| `cloud_setup.sh`, `upload_to_cloud.ps1`, `fetch_runs.ps1` | Jetstream2 setup and file transfer |

**Data versions:**
- `P452_DATA` selects the data version; the default is v3.
- v2 runs keep their old names. Every v3 run name ends in `_v3`.
- A loader refuses a model trained on another data version.

**Cloud:**
- Jetstream2 instance `radarp452`: A100 40 GB, user `exouser`, an SSH key.
- The IP changes on every unshelve; it is <instance-ip> since 2026-11-30.
- Code lives in `~/p452`. `runs/` is on the volume `/media/volume/RadarFinal_p452`.
- The instance has no git checkout; code goes up by `scp`.

## 2. Housekeeping: what can be deleted

**Gathered for deletion on 2026-11-30.** Every recommended item was moved, keeping its relative path, into `_TO_DELETE/` at the project root (4.4 GB, git-ignored). Nothing there is tracked by git, and every number it produced is already recorded in this file and in `runs/eval/`.
- **To restore an item:** move it back to the same path.
- **To delete everything there:** `Remove-Item -Recurse -Force "_TO_DELETE"` from the project root.

| In `_TO_DELETE/ECE693B_Run_starter/` | Size | What you lose |
|---|---|---|
| `data_bp_v2/`, `data_bp_v2_test/` | 2.7 GB | Raw v2 shards. `cache_v2/` alone keeps every v2 result reproducible |
| `runs/{ddpm_bpj_cloud, ddpm_envj_cloud, reg_bpj, reg_envj, det_bp}/*.pt` | 1.4 GB | Re-scoring v2 models. The v2 numbers are in `runs/eval/v2_val/` and section 5.1; the csv, json and png stay in place |
| `runs/det_bp_v3/*.pt` | 0.28 GB | The nominal-label detector, superseded by `det_bp_v3a`. The comparison is recorded (5.2) |
| `runs/eval/v2_val/*.npy` | 63 MB | v2 sample caches |
| `quickstart_check.png`, `__pycache__/` | 0.4 MB | An old v2 quick-check figure (current ones are in `figures/`); the Python bytecode cache |

**Still in place, deletable later if space is needed:**
- `ckpt.pt` of the finished v3 regression and detector runs (`reg_*_v3`, `det_*_v3a`; 1.3 GB). It is only for resuming training, since scoring uses `best.pt`.
- `docs/proposals/2026-11-27_proposal_token_pruning.pdf`, a later export of the superseded first proposal. The two token-pruning PDFs differ, so check before deleting.

**Keep:**
- `data_bp_v3*`: needed to rebuild the caches and apparent labels, and for BPT;
- `cache_v3/`;
- `.venv/`;
- `real_scans/`;
- every `ddpm_*` `ckpt.pt`: scoring loads its EMA weights;
- `best.pt` of every v3 run;
- `runs/eval/v3_val/*.npy`: re-scoring without re-sampling.

## 3. Timeline

| Date | What happened |
|---|---|
| 10-16 | First proposal: token pruning for SAR detection plus generative reconstruction |
| 11-27/28 | Instructor feedback. Revised proposal: conditional diffusion on one sensor, three gated stages |
| 11-28 | Setup: venv (cu128 torch), loader bug fixes, data v2 cache, Jetstream2 A100, private GitHub repo. v2 detector, regressions and DDPMs. First critique |
| 11-28 | Nick's data v3: true SCR, the target-only image BPT, the envelope stack ENVSj, range compensation, a wider clutter range |
| 11-29 | Folder audit: two bugs fixed (wrong detector on v3 data; no data-version guard) |
| 11-29 | **A0:** apparent-position labels, detector `det_bp_v3a` |
| 11-29 | **B:** delay-aligned envelope stack |
| 11-29 | Laptop queue: baselines rescored; regressions on BPj, ENVj and ENVSj; detectors trained on BPj and ENVj |
| 11-29 | Cloud: DDPMs on BPj, ENVj and ENVSj (50k steps each), scored on the A100 |
| 11-29 | Proposal rewritten (v2); this file rewritten. Commits `65fb687`, `ee52cd3` |
| 11-30 | Deletable items (4.4 GB) gathered into `_TO_DELETE/` |
| 11-30 | New diffusion variants and samplers added and smoke-tested; results registry (`results_table.py`). Cloud queue `cloud_queue_all.sh` started 12:16. Folder reorganised (`docs/`, `logs/`). Commit `3cb7c0d` |
| 11-30 | Cloud queue done 23:20, no failures: 7 new models, 212 scored files. Results fetched; table regenerated (175 rows); 5.5 written |

## 4. Experiment register

Every training run, in order. "Time" is wall-clock training time.

| Run | Data | Kind | Input | Recipe | Steps | Machine | Time | Status |
|---|---|---|---|---|---|---|---|---|
| `det_bp` | v2 | detector | BP | CNN heatmap, nominal labels | 15k | laptop | 68 min | done (v2) |
| `reg_bpj` / `reg_envj` | v2 | regression | BPj / ENVj | MSE | 15k | laptop | 211 / 56 min | done (v2) |
| `ddpm_bpj_cloud` / `ddpm_envj_cloud` | v2 | diffusion | BPj / ENVj | eps-pred, linear | 100k | A100 | 256 / 252 min | done (v2) |
| `det_bp_v3` | v3 | detector | BP | nominal labels | 6k | laptop | 23 min | superseded |
| `det_bp_v3a` | v3 | detector | BP | apparent labels (A0); best at step 3000 | 6k | laptop | 22 min | **the scoring detector** |
| `det_bpj_v3a` / `det_envj_v3a` | v3 | detector on input | BPj / ENVj | apparent labels | 6k | laptop | 26 / 21 min | done |
| `reg_bpj_v3` / `reg_envj_v3` / `reg_envsj_v3` | v3 | regression | BPj / ENVj / ENVSj | MSE | 8k | laptop | 63 / 330* / 85 min | done |
| `ddpm_bpj_v3` / `ddpm_envj_v3` / `ddpm_envsj_v3` | v3 | diffusion | BPj / ENVj / ENVSj | eps-pred, linear, T = 1000 | 50k | A100 | 71 / 71 / 72 min | done (local copies `*_cloud`) |
| `ddpm_envsj_res_v3`, `ddpm_bpj_res_v3`, `ddpm_envj_res_v3` | v3 | residual diffusion | ENVSj, BPj, ENVj | eps-pred, learns x − regression output | 50k | A100 | 71–73 min each | done (local `*_cloud`) |
| `ddpm_envsj_vcfg_v3`, `ddpm_bpj_vcfg_v3`, `ddpm_envj_vcfg_v3` | v3 | diffusion, new recipe | ENVSj, BPj, ENVj | v-pred, cosine, Min-SNR 5, y dropped 10% | 50k | A100 | 71–73 min each | done (local `*_cloud`) |
| `ddpm_bpj_indi_v3` | v3 | bridge | BPj | InDI, noise 0.2 | 50k | A100 | 71 min | done (local `*_cloud`) |

\* `reg_envj_v3` should have taken about 1 h; the laptop slept or throttled during it.

Shared settings:
- **All v3 models:** U-Net base 64, about 18 M parameters, batch 64, lr 2e-4, bf16.
- **Diffusion:** EMA 0.9999.
- **Augmentation:** left-right mirror, which for the stack also reverses the rail order.

**Scoring jobs**, each written to `runs/eval/v3_val/`:
- baselines, regressions and inputs on the laptop;
- the three DDPMs with 8 samples on the A100 (11-29);
- the sampler variants and new models in `cloud_queue_all.sh` (11-30, A100, 212 files).

## 5. Results

### 5.1 Data v2 (historical, `runs/eval/v2_val/`)

- **Detector ceiling on BP:** cpm 0.14; visible targets 0.42.
- **Regression wins every image metric.** Image skill: BPj 0.41, ENVj 0.29. DDPM mean of 8: BPj 0.33, ENVj 0.19. The DDPMs did not improve after about 40k steps.
- **A single diffusion sample on BPj** kept false alarms near correct BP: 0.59 per scene, against 0.89 for the raw input and 0.51 for correct BP. But it found no more targets than the raw input.
- **ENVj recovered the range profile** (skill 0.67) **but not cross-range** (0.18).

v2's problems motivated v3: too much clutter, and no cross-range information in ENVj.

### 5.2 Step A0: detector labels at the apparent position

In the clean BPT image, a target's brightest return sits a median 2.6 px (25 cm) from its labelled centre, on average 1.5 px toward the rail. The causes are extended objects and layover of lifted targets.

`prep_apparent.py` moves each label to the range-compensated |BPT| peak inside the target's footprint, restricted to its Voronoi cell:
- median shift 2.1 px;
- 27–28% of labels move more than 3 px;
- maximum shift 8 px.

Each cell gives cpm / detection on SCR > 6 dB targets:

| Detector | Scored against | BP | BPj | ENVj | BPT |
|---|---|---|---|---|---|
| `det_bp_v3` | nominal labels | 0.29 / 0.53 | 0.13 / 0.25 | 0.03 / 0.05 | 0.64 / 0.72 |
| `det_bp_v3a` | nominal labels | 0.32 / **0.59** | 0.17 / 0.31 | 0.03 / 0.06 | 0.77 / **0.83** |
| `det_bp_v3a` | apparent labels | 0.32 / 0.59 | 0.17 / 0.32 | 0.03 / 0.05 | 0.71 / 0.77 |

The new detector is better under either label definition. Its localisation error is 4.6 cm, against 12.6 cm before.

### 5.3 v3 scorecard

The full table, with every row, its recipe, sampler and K, is generated: `ECE693B_Run_starter/results/RESULTS_v3_val.md` (and `.csv`). Rerun `python results_table.py` after any new scoring.

Columns:
- **Detection:** mean detection over 0.125–2 false alarms per scene, SCR > 6 dB targets.
- **FA@T:** false alarms per scene at the threshold giving correct BP 0.5.
- **Empty:** share of the 54 empty scenes where the detector fires, at the method's own 0.5-false-alarm threshold.
- **Unc. r:** correlation of the sample spread with the error.

| Input | Method | Skill | Target skill | Cross-range skill | Detection | FA@T | Empty | Unc. r |
|---|---|---|---|---|---|---|---|---|
| — | Correct BP | 1 | 1 | 1 | 0.59 | 0.51 | 0.54 | |
| — | `BPT` (no clutter; label ceiling) | n/a | n/a | n/a | 0.77 | 0.52 | 0.00 | |
| — | Mean image / shuffled scene | 0 / −0.97 | 0 / −0.79 | 0 / −1.01 | 0.01 / 0.02 | 0 / 1.07 | | |
| BPj | raw input | 0.16 | 0.50 | −0.29 | 0.32 | 1.11 | 0.31 | |
| BPj | detector trained on input | | | | **0.40** | | 0.30 | |
| BPj | regression | **0.66** | **0.68** | **0.55** | 0.30 | 1.29 | 0.41 | |
| BPj | DDPM, mean of 8 | 0.63 | 0.66 | 0.52 | 0.35 | 1.19 | 0.46 | 0.15 |
| BPj | DDPM, 1 sample | 0.38 | 0.45 | 0.20 | 0.33 | 1.02 | 0.39 | |
| ENVj | raw input | −1.57 | −0.20 | −2.44 | 0.05 | 0.03 | 0.06 | |
| ENVj | detector trained on input | | | | **0.27** | | 0.28 | |
| ENVj | regression | 0.58 | 0.46 | 0.30 | 0.23 | 0.29 | 0.30 | |
| ENVj | DDPM, mean of 8 | 0.51 | 0.42 | 0.22 | 0.22 | 0.63 | 0.30 | 0.16 |
| ENVj | DDPM, 1 sample | 0.18 | 0.10 | −0.34 | 0.15 | 1.07 | 0.26 | |
| ENVSj | regression | **0.60** | **0.53** | **0.34** | **0.29** | **0.28** | 0.32 | |
| ENVSj | DDPM, mean of 8 | 0.55 | 0.50 | 0.29 | **0.29** | 0.55 | 0.37 | 0.12 |
| ENVSj | DDPM, 1 sample | 0.25 | 0.23 | −0.22 | 0.24 | 1.08 | 0.33 | |

Notes on reading the table:
- **Resolution:** a detection rate carries about ±4.4 points (95%), and the empty-scene rate about ±13 points.
- **Detector-on-input rows** use their own detector, at their best validation checkpoint (BPj: step 4000; ENVj: step 5000). They have no image, so the other columns are blank.
- **Localisation:** the detector on ENVj localises to 18 cm; the one on BPj to 12.7 cm.
- **Sampling:** all DDPM rows use DDIM, 50 steps, η = 0.

### 5.4 What the results say

1. **The envelope stack is the main finding.** Regression on the phaseless stack detects visible targets about as well as regression on coherent `BPj` (0.29 against 0.30), with one-fifth of the false alarms (0.28 against 1.29). The proposal's fallback assumed the phaseless task would fail; it doesn't.
2. **Diffusion against regression depends on phase.**
   - On `BPj` the 8-sample mean detects 5 points more, at 0.03 less skill: the predicted trade-off, but at the edge of significance.
   - On `ENVj` and `ENVSj` diffusion detects no better and roughly doubles FA@T. The prior paints plausible target-like texture where the measurement doesn't constrain it.
3. **Phaseless recovery is mostly range, not cross-range.** Phaseless cross-range skill is at most 0.34, against 0.55 with phase. The stack lifts it from 0.30 to 0.34, and target skill from 0.46 to 0.53.
4. **A detector trained directly on the input beats reconstruct-then-detect on detection** (BPj 0.40 against 0.35; ENVj 0.27 against 0.23), though it localises worse. This is the most serious threat to the proposal's argument (7.1).
5. **The mean of samples beats a single sample on every metric**, and the uncertainty map does not track error (r = 0.12–0.16).
6. **Correct BP fires on 54% of empty scenes** at 0.5 false alarms per scene, so empty-scene firing mostly measures clutter (7.3).

### 5.5 Diffusion variants (cloud queue, 2026-11-30, done)

Motivation: the base model is a plain 2020-style DDPM (eps-prediction, linear schedule, y concatenated, deterministic DDIM). Its measured failure is added false alarms on phaseless inputs. Each variant targets that failure, at a different cost:

| Variant | What changes | Retrain? | What it tests | Expectation before the run |
|---|---|---|---|---|
| DDIM η = 0.5, 1 | Re-injects noise at each step (η = 1 is ancestral, SDE-like) instead of the deterministic ODE | no | Whether stochastic sampling corrects early errors | Quick check on 64 ENVSj scenes: PSNR 16.70 → **17.07** at η = 1 |
| DDIM 25 or 100 steps | Discretisation | no | Quality against cost | small effect |
| EDM Heun, 18 steps (35 evaluations), churn 0 or 40 | 2nd-order solver; churn adds noise back (Karras et al., 2022) | no | A modern stochastic sampler on the same network | quick check: 16.16 / 15.89 dB, slightly worse |
| K = 32 samples | Also scores the mean of 4, 8, 16 and 32 | no | How far averaging goes | small gains past 8 |
| Residual diffusion (`*_res_v3`) | Regression gives μ(y); diffusion learns x − μ (scaled by its std, 0.21 for ENVSj) and also sees μ (as CorrDiff, Mardani et al.) | yes | Keep regression's low false alarms, add sharpness only where needed | **most promising for phaseless** |
| New recipe (`*_vcfg_v3`) | v-prediction (Salimans & Ho, 2022), cosine schedule, Min-SNR 5 (Hang et al., 2023), y dropped in 10% of batches; scored at guidance w = 0, 1, 3 (Ho & Salimans, 2022) | yes | Better training; guidance makes samples follow y more closely | moderate gain; guidance may cut invented targets |
| InDI bridge (`ddpm_bpj_indi_v3`) | Starts from BPj + noise instead of pure noise; predicts x0; InDI update (Delbracio & Milanfar, 2023); 10, 50 or 100 steps | yes | Less invented content when the input is already close | good on BPj only |

**Fairness:**
- All variants use the same U-Net, data, augmentation and 50k steps, and the same scoring detector on the same 500 scenes.
- "New recipe at w = 0" changes two things at once (recipe and condition dropout). That is a documented confound, accepted to halve the cloud time.
- Picking the best variant on validation is a selection. The final comparison has to use the test set.

The queue ran 11-30 12:16 to 23:20 on the A100, with no failures. It trained 7 models (71–73 min each) and wrote 212 scored files, 175 table rows after removing duplicates.

#### Results

Detection carries about ±0.044 (95%). DDIM 50, η = 0, unless stated.

**(a) Samplers on the base ENVSj model.** BPj and ENVj order the samplers the same way.

| Sampler | 1 sample: skill / detection / FA@T | Mean of 8: skill / detection / FA@T | ms per sample |
|---|---|---|---|
| DDIM 50, η = 0 | 0.25 / 0.23 / 1.07 | 0.55 / 0.28 / 0.54 | 22.6 |
| DDIM 50, η = 0.5 | 0.27 / 0.23 / 1.01 | 0.56 / 0.28 / 0.52 | 22.6 |
| DDIM 50, η = 1 | **0.31** / 0.24 / **0.92** | **0.57** / **0.30** / **0.50** | 22.6 |
| DDIM 25, η = 0 | 0.29 / 0.25 / 1.01 | 0.56 / 0.29 / 0.50 | **11.3** |
| DDIM 100, η = 0 | 0.21 / 0.22 / 1.07 | 0.55 / 0.28 / 0.54 | 45.1 |
| Heun 18 (35 evaluations) | 0.16 / 0.25 / 1.12 | 0.54 / 0.27 / 0.57 | 15.8 |
| Heun 18, churn 40 | 0.11 / 0.24 / 1.17 | 0.54 / 0.28 / 0.59 | 15.8 |

**(b) Number of samples averaged** (base model, DDIM 50, η = 1):

| K | ENVSj: skill / detection / FA@T | ENVj | BPj |
|---|---|---|---|
| 1 | 0.31 / 0.24 / 0.92 | 0.24 / 0.16 / 1.01 | 0.45 / 0.33 / 0.98 |
| 4 | 0.53 / 0.29 / 0.60 | 0.49 / 0.20 / 0.71 | 0.62 / 0.34 / 1.12 |
| 8 | 0.57 / 0.30 / 0.50 | 0.53 / 0.22 / 0.60 | 0.64 / 0.32 / 1.17 |
| 16 | 0.59 / 0.29 / 0.43 | 0.55 / 0.23 / 0.49 | 0.66 / 0.30 / 1.17 |
| 32 | 0.59 / 0.30 / 0.37 | 0.56 / 0.24 / 0.38 | 0.66 / 0.29 / 1.17 |
| Regression | 0.60 / 0.28 / 0.28 | 0.58 / 0.23 / 0.29 | 0.66 / 0.30 / 1.29 |

**(c) Retrained models** (DDIM 50, η = 0; "CFG w" is the guidance weight):

| Input | Model | 1 sample: detection / FA@T | Mean of 8: skill / detection / FA@T | Mean of 32: skill / detection / FA@T |
|---|---|---|---|---|
| ENVSj | base | 0.23 / 1.07 | 0.55 / 0.28 / 0.54 | 0.59 / 0.29 / 0.39 |
| ENVSj | residual | 0.23 / 1.07 | 0.55 / 0.27 / 0.50 | 0.59 / 0.28 / **0.32** |
| ENVSj | new recipe, w = 0 | 0.27 / 0.95 | 0.56 / 0.31 / 0.55 | 0.59 / 0.30 / 0.40 |
| ENVSj | new recipe, CFG w = 1 | 0.30 / 0.99 | 0.55 / **0.33** / 0.70 | |
| ENVSj | new recipe, CFG w = 3 | 0.28 / 1.31 | 0.52 / 0.31 / 0.94 | |
| ENVj | base | 0.14 / 1.07 | 0.51 / 0.22 / 0.62 | 0.55 / 0.23 / 0.40 |
| ENVj | residual | 0.15 / 1.06 | 0.53 / 0.22 / 0.52 | 0.57 / 0.23 / **0.36** |
| ENVj | new recipe, w = 0 | 0.15 / 1.02 | 0.51 / 0.22 / 0.63 | 0.55 / 0.24 / 0.44 |
| ENVj | new recipe, CFG w = 1 | 0.21 / 1.03 | 0.52 / **0.26** / 0.73 | |
| ENVj | new recipe, CFG w = 3 | 0.19 / 1.20 | 0.50 / 0.24 / 0.86 | |
| BPj | base | 0.33 / 1.02 | 0.63 / 0.35 / 1.19 | 0.66 / 0.31 / 1.16 |
| BPj | residual | 0.35 / 0.93 | 0.63 / 0.34 / 1.07 | 0.66 / 0.31 / 1.16 |
| BPj | new recipe, w = 0 | 0.37 / 0.89 | 0.63 / 0.33 / 1.23 | 0.66 / 0.30 / 1.33 |
| BPj | new recipe, CFG w = 1 | **0.39** / 1.08 | 0.59 / 0.36 / 1.60 | |
| BPj | new recipe, CFG w = 3 | 0.37 / 1.12 | 0.50 / 0.35 / 1.67 | |
| BPj | InDI bridge, 10 steps | 0.38 / **0.81** | 0.64 / 0.33 / 1.14 | |
| BPj | InDI bridge, 50 steps | 0.38 / 0.91 | 0.64 / 0.34 / 1.11 | 0.66 / 0.32 / 1.23 |

For reference, on the same scenes:
- **Regression**, detection / FA@T: ENVSj 0.28 / 0.28; ENVj 0.23 / 0.29; BPj 0.30 / 1.29.
- **Detector trained on the input:** BPj 0.40; ENVj 0.27.
- **Raw BPj:** 0.32 / 1.11.

#### Evaluation

1. **No variant changes a conclusion of 5.4.** Within one input, the variants differ in detection by at most 0.05. That is at the ±0.044 resolution, and it is the best of about 20 variants chosen on validation, so it is optimistic.
2. **Averaging is what helps, and it converges to regression.**
   - At K = 32 the image skill equals regression on every input.
   - FA@T falls steadily with K (ENVSj 0.92 → 0.37) but stays above regression's.
   - A mean of samples estimates the posterior mean, which the MSE regression learns directly at one network pass instead of 32 × 50.
   - On BPj, detection peaks at K = 4–8 and falls by K = 32 (0.35 → 0.31): averaging blurs the sharp peaks that helped.
3. **Samplers.**
   - Stochastic DDIM (η = 1) is slightly better than deterministic everywhere, at no cost: single-sample skill +0.04 to +0.07, FA@T −0.04 to −0.15.
   - 25 steps match 50 and 100, so sampling cost can be halved.
   - The EDM Heun sampler is worse on all three inputs, and churn makes it worse still. It is designed for EDM-trained networks, not a linear-schedule DDPM.
   - The recommended default for the base models is **DDIM 25, η = 1**.
4. **Residual diffusion** gives the lowest false alarms of any diffusion model (K = 32: ENVSj 0.32, ENVj 0.36), but only 0.03–0.07 below the base model, with unchanged detection and lower uncertainty correlation. It behaves like regression plus small noise. The hoped-for "regression's false alarms with sharper targets" did not happen.
5. **New recipe and guidance.**
   - At w = 0, v-prediction, the cosine schedule and Min-SNR roughly match the base model. Single samples are slightly better (ENVSj detection 0.27 against 0.23, FA@T 0.95 against 1.07).
   - Guidance at w = 1 gives the **highest detection on every input**: ENVSj 0.33, ENVj 0.26, and BPj 0.39 for a single sample. It also gives the highest Pd@T (ENVSj 0.36 against regression's 0.26).
   - But guidance also raises FA@T (ENVSj 0.70 against 0.54; BPj 1.60) and lowers skill. w = 3 is worse on all three.
   - Guidance sharpens whatever the model believes, true targets and invented ones alike. It also costs two network passes per step.
6. **The InDI bridge** is the best cheap coherent option. On BPj a single sample at 10 steps (4.5 ms, 5× cheaper than DDIM 50) detects 0.38 with 0.81 false alarms per scene. Those are the fewest false alarms of any BPj method: the raw input has 1.11, regression 1.29, and the base DDPM 1.02. Steps beyond 10 don't help.
7. **Uncertainty still doesn't track error:** r = 0.08–0.21 across all variants. Guidance lowers it further (0.09 on ENVSj).
8. **Best per input** (validation-selected, so optimistic):

   | Input | Best non-diffusion | Best diffusion | Difference |
   |---|---|---|---|
   | BPj | detector on input 0.40 | CFG w = 1, single sample, 0.39 | inside the noise |
   | ENVj | detector on input 0.27 | CFG w = 1, mean of 8, 0.26 (FA@T 0.73) | inside the noise |
   | ENVSj | regression 0.28 (FA@T 0.28) | CFG w = 1, mean of 8, 0.33 (FA@T 0.70) | +0.04 at 2.5× the false alarms; needs the paired test |

**Consequences for the report:**
- 7.6 is closed: diffusion was tuned. The phaseless result for diffusion is a fair, documented negative on false alarms, with one possible detection gain (guided ENVSj) to confirm by paired bootstrap and on the test set.
- Headline diffusion settings:
  - base model with DDIM 25, η = 1;
  - guided ENVSj model at w = 1, the best detection;
  - InDI bridge on BPj, the fewest false alarms at a single sample.
- Residual and Heun go in the appendix as tried and not helpful.

## 6. The proposal against the evidence

Comparison of the 28 Nov proposal (`docs/proposals/2026-11-28_proposal_revised_diffusion.pdf`) with what the data shows. The v2 rewrite of the proposal (`docs/proposals/2026-11-29_proposal_revised_v2.md`) already incorporates these points.

| The proposal said | The evidence |
|---|---|
| ENVj is the phaseless input; if it fails, report a negative result | ENVj is a range profile (radial fit R² = 0.994). The envelope stack makes the phaseless task work |
| Diffusion: lower PSNR, higher detection than regression | Holds on BPj (+5 points, borderline). Fails on phaseless inputs (equal detection, double the false alarms) |
| Reconstruct, then a detector trained on clean images does best | A detector trained on the raw input wins on detection for BPj and ENVj |
| The uncertainty map flags doubtful targets | r = 0.12–0.16; the claim is dropped |
| Gate 1: beat the raw input; no more hallucination than regression | The first half is passed by everything. The second rests on 54 scenes (±13 points). Rewritten as diffusion against regression by paired test |
| 15% empty scenes, hit within 3 px, 7 × 7 target window | 11% empty; labels sit off-centre, so hits use apparent labels and footprint matching |
| DETR detector, trained on the laptop | DETR is optional and the ViT heatmap is preferred; diffusion trains on the A100 |

## 7. Critique

### 7.1 Reconstruction needs a different justification

A detector trained on the degraded image already finds more targets than any reconstruction scored by the BP detector: 0.40 against 0.35 on `BPj`, and 0.27 against 0.23 on `ENVj`. Three honest framings remain, and the report should use all three:
- **False alarms.** Phaseless regression gives 0.28 per scene at the oracle threshold. Every coherent pipeline gives more than 1.
- **An image an operator can read.** That is the real field use of the P452, and the inputs are unusable for it (skill 0.16 and −1.57).
- **The fair detection test.** A detector fine-tuned on reconstructions, against a detector trained on the raw input. The proposal allows for this; it is now required.

Also needed: a detector trained directly on `ENVSj`. `detector.py` needs the `Conditioner` input for this, about 1 h of code.

### 7.2 The gates as written don't decide anything

- Gate 1's "beat the raw input" is passed by everything. Its hallucination half rests on 54 scenes.
- The rewrite: diffusion at least equals regression on detection, and beats it on detection or false alarms, by paired test.
- On current numbers, diffusion passes on BPj (borderline). On the phaseless input, the tuned variants of 5.5 reach detection at least equal to regression (guided ENVSj 0.33 against 0.28) but never its false alarms, so the rewritten gate turns on the paired test.
- Gate 2 ties progress to "transformer ≥ CNN". Keep the comparison, but don't block on it.

### 7.3 Hallucination is measured with a confounded metric

Correct BP fires on 54% of empty scenes, so "fires on an empty scene" mostly measures clutter.
- The proposal's own definition, "fires on the reconstruction but not on BP", is right but not implemented.
- Use FA@T meanwhile. On it, diffusion on phaseless inputs is clearly worse than regression: 0.55–0.63 against 0.28–0.29.

### 7.4 Detection gaps are smaller than the error bars

The key comparisons are 3–5 points apart, against ±4.4-point intervals. A paired bootstrap over scenes (same scenes, same targets) is needed, about half a day.

Until then, only the large effects can be claimed:
- the stack's false-alarm advantage;
- diffusion's false-alarm penalty on phaseless inputs;
- every reconstruction ≫ the raw `ENVj` input.

### 7.5 Single seeds, best checkpoint on validation

- Every number comes from one seed.
- Detectors and regressions keep their best validation checkpoint.
- The test set, used once, removes the selection bias. One extra seed for the two headline models, if time allows; otherwise state it.

### 7.6 Diffusion was under-tuned

The baseline used one sampler, one schedule and one parameterisation. **Closed (11-30):** section 5.5 tried four samplers, step counts, K up to 32, residual diffusion, v-prediction with Min-SNR and guidance, and an InDI bridge. None changes a conclusion. The phaseless false-alarm penalty is robust to tuning; guidance buys a small, unconfirmed detection gain at more false alarms.

### 7.7 Scope

- **Calibrated uncertainty:** drop the claim; report the correlation.
- **ViT heatmap detector:** about 1 day. The instructor's feedback asked for it in this order.
- **Conditional GAN:** should-have only.
- **Stage 3:** future work; autoguidance is the most relevant item, since classifier-free guidance is already being tested.

### 7.8 What is right and should stay

- One backbone for every method.
- Skill against the mean image.
- Visible targets defined by SCR, with apparent labels and footprint matching.
- Chance baselines.
- An untouched test set.
- Data-version guards.
- Resumable runs on two machines.
- One generated results table.

## 8. Plan to finish

The due date is still unknown; the plan assumes about two weeks. Cut from the bottom.

**Must-have**

| # | Step | Where | Effort | Status |
|---|---|---|---|---|
| 1 | Diffusion variants and samplers (5.5) | A100 | 11 h of compute | done 11-30 |
| 2 | Fetch results, run `results_table.py`, update 5.5 and the proposal | laptop | 1 h | done 11-30 (proposal v2 not yet updated) |
| 3 | Paired bootstrap between methods in `eval_recon.py` | laptop (CPU) | 0.5 day | ready |
| 4 | Paired hallucination measure; centre-line false alarms reported separately | laptop | 0.5 day | ready |
| 5 | Detector trained on `ENVSj` (`det_envsj_v3a`, needs the `Conditioner` input in `detector.py`) | laptop | 1.5 h | ready |
| 6 | Detector fine-tuned on reconstructions: regression outputs first, then the guided ENVSj model and the BPj bridge (about 1 h of A100 sampling of the train set per model) | A100 + laptop | 1 day | ready |
| 7 | Breakdowns by SCR, position-error size and target type | laptop | 0.5 day | |
| 8 | Test set, once: every headline method (5.5 lists the diffusion settings) | A100 | 2 h | last |
| 9 | Real scans: the BPj model on real coherent BP; the ENVSj model on the real stack (qualitative) | laptop | 0.5 day | |
| 10 | Report and slides; tables from `results/` | | 2 days | |

**Should-have, in order:**
1. ViT heatmap detector against the CNN.
2. A second seed for the headline models.
3. Conditional GAN.

**Future work:** DETR, a DiT denoiser, cross-attention conditioning, autoguidance, DOLPH-style measurement guidance.

**Machines:**
- **Laptop:** one GPU job at a time; plugged in, with sleep off.
- **Cloud:** batch steps 6 and 8 into one unshelve, and shelve as soon as the jobs end.

## 9. Problems and fixes

| Date | Problem | Fix |
|---|---|---|
| 11-28 | Starter loader: flip augmentation mirrored images but not labels; targets transposed; names as one string; slow per-item HDF5 reads | Fixed in our loader; `.npy` cache. Nick's v3 loader includes the flip fix |
| 11-28 | Two GPU jobs on the 12 GB laptop spill into system RAM, more than 5× slower | One job at a time |
| 11-29 | The scorecard used the v2 detector on v3 data; nothing stopped a v2 model being scored on v3 | Detector chosen per data version; `run_config()` guard on every loader |
| 11-29 | Labels at the geometric centre: 27% of visible targets missed even on the clutter-free image | Apparent-position labels (A0) |
| 11-29 | Resuming an old run failed on the new `labels` option | Options absent from an old config are ignored on resume |
| 11-29 | Out of GPU memory scoring the 61-channel model | An edit had displaced `@torch.no_grad()` from `reconstruct()`. Restored; the stack is aligned per batch |
| 11-29 | SSH refused the instance after unshelving (new IP, host key) | Accept the new host key; the IP changes on every unshelve |
| 11-29 | `reg_envj_v3` took 5.5 h instead of about 1 h | The laptop slept or throttled. Keep it plugged in, with sleep off |
| 11-29 | Cloud scoring needed code that wasn't pushed yet | `scp` of code and models (the instance has no git checkout) |
| 11-30 | Bash heredocs with Python triple quotes fail in the tool shell | Patch scripts written to files |
| 11-30 | The scorecard table reader picked up the new timing files | Skips `*.time.json` |
| 11-30 | Instance unshelved at a new IP (<instance-ip>), SSH refused while booting | Waited for boot; queue started 12:16 |
| 11-30 | The table listed the old K = 8 scores and their K = 32 re-scores (same seed, same samples) as separate rows | `results_table.py` keeps one row per method, recipe, sampler and K, preferring the timed one |

## 10. Settled points from the first critique

| Point | Status |
|---|---|
| ENVj carries no cross-range | Confirmed. Answered by ENVSj |
| Targets weak in BP | Eased by v3 (52% above 6 dB). SCR-binned reporting built in |
| Loader bugs | Fixed |
| Circular gate | Detector built first; gate rewritten (7.2) |
| DETR risk; Stage 3 | DETR optional, ViT heatmap instead; Stage 3 is future work |
| Environment | Done |
| Envelope stack for every scene | Done by Nick in v3 |

## 11. Open questions

1. **Due date,** and is there a presentation?
2. **Instructor:** is "the envelope stack makes phaseless reconstruction work; diffusion, even tuned (5.5), adds false alarms without phase" an acceptable headline?
3. **Nick:**
   - Is a corner-reflector scan possible, to settle the 0.6 m range offset before the real-data demo?
   - Does the real P452 chain save the envelope stack?
   - His `detection_at_targets` also scores at the labelled centre.

## 12. How to reproduce

Run everything from `ECE693B_Run_starter/` with `../.venv/Scripts/python.exe` (laptop) or `.venv/bin/python` (cloud). The data is v3 unless `P452_DATA=v2`.

```bash
python prep_cache.py && python check_cache.py && python prep_apparent.py        # data
python detector.py --run det_bp_v3a --labels apparent --steps 6000              # scoring detector
bash laptop_queue_v3.sh                                                          # baselines, regressions, input detectors
python train_ddpm.py --run ddpm_envsj_v3 --cond ENVSj                            # one DDPM (A100: ~72 min)
bash cloud_queue_all.sh                                                          # all diffusion variants (A100: ~12 h)
python eval_recon.py --methods "ddpm:ddpm_envsj_v3@eta=1,k=32"                  # score one method and sampler
python results_table.py                                                          # results/RESULTS_v3_val.md
```

Cloud transfer, from PowerShell in `ECE693B_Run_starter/`:
- upload with `.\upload_to_cloud.ps1 -Ip <ip> -CodeOnly`;
- fetch with `.\fetch_runs.ps1 -Ip <ip> -Run <run,...>`.
- Copy `runs/eval/v3_val/*.json` and `*.time.json` back as well, then run `results_table.py`.
