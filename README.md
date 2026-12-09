# Phaseless P452 Rail-SAR Imaging of Surface-Laid UXO with Diffusion Models

ECE 693B (Generative AI), Fall 2026, University of Hawaiʻi at Mānoa.
Nicholas Boo-Rivera and Run Xu.

A conditional diffusion model forms the image that coherent (phase-using) back-projection would give, using only the echo **strengths** from the 61 rail stops of a P452 UWB radar (4.0–4.6 GHz). It is trained on 20,000 physics-based MATLAB scenes of surface-laid UXO in clutter. Every method is scored by one fixed target detector at an equal false-alarm rate (0.5 per scene).

| Result (held-out simulation, visible targets) | Detection rate |
| --- | --- |
| Envelope back-projection (no phase) | 0.04 |
| Coherent back-projection with 2 cm rail errors | 0.30 |
| **Diffusion model, strengths only, mean of 32 samples** | **0.32** |
| Coherent back-projection, error-free (ceiling) | 0.60 |

On 15 real scans from Nov 8, scored blind, the strength-only model found all 4 targets that are clearly visible in the coherent images and made 2 weak false guesses in the other 11 scans.

## Repository layout

| Folder | Contents |
| --- | --- |
| `ECE693B_Run_starter/` | Python code: data cache, envelope-stack conditioner, U-Net, DDPM / regression / detector training, evaluation, real-scan processing, A100 run scripts |
| `ECE693B_Run_starter/matlab/` | MATLAB scene and P452 radar simulator (`gen_uxo_scenes.m`, `gen_p452_bp_scenes.m`), batch runners, the two-direction versions (`*_2a.m`) and preview/animation scripts |
| `ECE693B_Run_starter/runs/` | Training logs, configs and final sample images for every run (checkpoints not included) |
| `ECE693B_Run_starter/results/` | Evaluation tables and figures |
| `results_a100/` | Result summaries returned from the A100 runs (CSV, JSON, PNG; arrays and checkpoints removed) |
| `report/` | NeurIPS-format final report: LaTeX source, bibliography, figure and PDF |
| `presentation/` | Final slide deck (PowerPoint), the two-slide implications summary, native-equation scripts, the deck generator and the three animations |
| `docs/` | Project proposals |
| `PROJECT_PLAN_AND_CRITIQUE.md` | Running project log and plan |

Start with `ECE693B_Run_starter/START_HERE.md` for the code, and `ECE693B_Run_starter/README_TWO_DIRECTION.md` for the two-direction experiment.

## Data and checkpoints (not in git)

The simulated datasets (about 7 GB of HDF5 shards), the preprocessed caches, the real P452 scans and the model checkpoints are too large for git and are not included.

- **Simulated data** can be regenerated in MATLAB: `run_bp_batch` (single direction, 40 + 2 shards of 500 scenes, about 0.45 s per scene) and `run_bp_batch_2a` (two directions, about 1 s per scene). Seeds are fixed per shard, so the data is reproducible.
- **Real scans** and **checkpoints** are available from the authors on request.

## Reproducing the main model

```bash
pip install -r ECE693B_Run_starter/requirements.txt
cd ECE693B_Run_starter
# put data_bp_v3/ and data_bp_v3_test/ (from MATLAB) here, then:
python prep_cache.py            # builds cache_v3
python train_ddpm.py --run ddpm_envsj_v3 --cond ENVSj --steps 50000    # ~75 min on one A100
python detector.py --run det_bp_v3a --labels apparent --steps 6000   # the detector that scores everything
python eval_recon.py --methods "ddpm:ddpm_envsj_v3@eta=1,k=32"      # detection scores on the validation set
```

Main model settings: U-Net (18.57 M parameters, widths 64·(1, 2, 2, 4), attention at 16² and 8²); ε-prediction, linear schedule (T = 1000); AdamW at 2 × 10⁻⁴, batch 64, 50k steps, bf16, EMA 0.9999; sampling with DDIM, 50 steps, η = 1, mean of 32 samples.

## Dataset versions

The report and slides number the datasets v1–v3; the code and folder names use older labels.

| Report / slides | Code and folders | Contents |
| --- | --- | --- |
| v1 | `data_bp_v2` | First set; clutter hid most targets |
| v2 | `data_bp_v3` | Main set: 19,500 train / 500 val / 1,000 test, median SCR 5 dB |
| v3 | `data_bp_v4ma` | Two viewing directions (second rail at 90°) |

## Acknowledgments

Writing, code and figures were developed with the assistance of Claude (Anthropic). All reported numbers come from our own runs.
