# Envelope-stack consistency re-weighting (DOLPH-style check, no retraining)

**Question:** can the measured envelope stack (ENVSj) pick out which diffusion samples invented targets, and does
keeping or up-weighting the consistent samples cut false alarms without losing detection?

## How it works (`consistency.py`)

1. Convert each cached sample back to linear amplitude: undo `to_model`'s dB window and R² range gain.
2. Predict the envelope stack the sample implies, with an incoherent forward operator B. B is sparse,
   61·191 × 4096, built once in about 1 s.
   - Each pixel's power, raised to gamma, is spread along range with the P452 pulse envelope.
   - It lands at that pixel's slant range from every rail position.
   - B is the transpose of the envelope back-projection that produces ENVj.
3. Score each sample: the Pearson correlation between its predicted stack and the measured stack, both in linear
   amplitude. The score is scale-free.
4. Per scene, keep the most consistent sample (`/best`) or a softmax-weighted mean over the K samples
   (`/wmean_tau<t>`).
   - Temperatures: 0.002, 0.005 and 0.01. Very large t gives back the plain mean.

The free settings, gamma = 1.25 and width = 0.35 × the pulse envelope, were fitted on **training shard 2**. Validation
(shard 1) was not used for any choice.

## Evidence so far (`consistency_check.py`, no diffusion samples needed)

On validation shard 1 (500 scenes), the true BP image competes with a wrong image of the same scene:

| Wrong image | True image scores higher |
|---|---|
| another scene's BP | 99.2% of 500 scenes |
| its own UXO removed (`|BP − BPT|`, a "missed target") | 78.9% of 308 scenes with a visible UXO |
| a visible UXO from another scene added (`|BP + BPT_other|`, an "invented target") | 80.4% of 474 scenes |

A version scored on log envelopes caught invented targets only 58–67% of the time, because clutter dominates it.
The linear version weights the bright returns where targets live.

Synthetic re-weighting test: 8 candidates per scene (2 correct, 3 with an invented UXO, 3 with UXO removed).
- The excess brightness at invented-target pixels falls from 0.174 (plain mean) to 0.019 (`/best`) and
  0.053 (`/wmean_tau0.002`), in `to_model` units.
- The best sample has an invented target 8% of the time, against 37.5% for a random pick.

These are edits of true images, not real samples. Your cached samples are the real test.

## Run it (CPU is fine: about 4 min per 500 scenes × 32 samples)

It needs the sample cache that `ddpm:<spec>` scoring wrote: `runs/eval/v3_val/ddpm_<spec>_k<K>.npy`. Those were
sampled on the A100, so either run the commands there, or fetch the `.npy` files first (about 130 MB each for K = 32).

```bash
python eval_recon.py --methods "rw:ddpm_envsj_v3@eta=1,k=32" "rw:ddpm_envj_v3@eta=1,k=32" "rw:ddpm_bpj_v3@eta=1,k=32"
python eval_recon.py --methods "rw:ddpm_envsj_vcfg_v3@w=1" "rw:ddpm_envsj_res_v3@eta=1,k=32"   # if those caches exist
python results_table.py        # new family "diffusion+consistency", right under each input's diffusion rows
```

The console prints the mean score and the **within-scene spread** of the scores.
- If the spread is much larger than 0.01, the weighted means behave like `/best`.
- If it is much smaller than 0.002, they behave like the plain mean.
- In either case the temperatures can be changed in `consistency.reweight(taus=...)`.

## What counts as success (decide before looking)

For ENVSj, against `ddpm_envsj_v3 / mean32` (DDIM 50, η = 1) on the same 500 scenes:
- **lower FA@T at equal or higher Detection** means consistency removes invented targets;
- **beating regression** (`reg_envsj_v3`: Detection 0.28, FA@T 0.28) on detection at similar FA@T is the positive
  phaseless diffusion result.

Confirm any gain with the paired bootstrap (plan step 3), then on the test set once.

## Limits

- B ignores interference between scatterers, the processor's slow-time mean removal and position errors. It checks
  *where* energy sits, not exact amplitudes.
- Cross-range information in envelopes is weak at this geometry (1.2 m rail, ~25 cm pulse), so the score can only
  separate what the stack can.
- If re-weighting helps, the next step is the gradient version (DOLPH step during sampling, on the A100): ∇ of
  this score is a sparse transpose product, cheap next to the U-Net.
