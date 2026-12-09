# ECE 693B Project Proposal (Revised, v2): Conditional Diffusion Reconstruction of Phaseless P452 SAR Images for UXO Detection

Nicholas Boo-Rivera and Run Xu · 29 November 2026 · replaces the revision of 28 November 2026

## Changes since the 28 November revision

The 28 November revision answered the instructor's feedback: one problem, three gated stages, algorithm × backbone
baselines, and claims tied to the data and code. Those decisions stand. This version changes what one day of
results showed to be wrong or out of date, and adds the validation results so far (Section 8).

| What the 28 Nov version said | What changed, and why |
|---|---|
| Phaseless input = `ENVj`, the envelope back-projection image | `ENVj` is a range profile: a radial-only fit explains 99.4% of it, so cross-range position is lost. The phaseless input is now the **envelope stack** `ENVSj` (61 rail positions × 191 range bins), delay-aligned into a 61-channel image (Section 3). `ENVj` stays as a baseline |
| 20,000 scenes, clutter gain −5 to +18 dB, 15% empty | Data v3 (Nick, 28 Nov): clutter gain −15 to +8 dB, true per-target signal-to-clutter ratio (SCR), a target-only image `BPT`, the envelope stack for every scene, and range compensation. Empty scenes are 11%, not 15% (54 of 500 in validation) |
| Detection hit = within 3 px of the labelled centre | A target's brightest return sits a median 25 cm from its labelled centre (ends of long objects, layover of lifted targets). Detector labels now sit at that apparent position, and a hit is anywhere inside the target's footprint (Section 7) |
| Stage 1 gate: beat the raw input on every metric | Trivially true for `ENVj` (it looks nothing like BP). New gate: beat **regression** on detection or on false alarms, with paired confidence intervals (Section 4) |
| Stage 2: DETR detector | DETR's Hungarian matching converges slowly. Stage 2 uses a ViT encoder over the same 256 patch tokens with a heatmap head, so it compares one-to-one with the CNN heatmap detector. DETR is optional |
| Trained on the laptop RTX 5070 Ti | Diffusion models train on a Jetstream2 A100 (about 75 min per model); the laptop does regression, detectors and scoring |
| No detector trained on the raw input | Added: a detector trained directly on each degraded input. It is the baseline a reconstruct-then-detect pipeline has to beat, and it currently wins on `BPj` (Section 8) |

## 1. Problem and goal

The P452 is the lab's ultra-wideband rail radar: 61 impulse responses at 2 cm spacing along a 1.2 m rail.
Back-projection (BP) sums, for every pixel, the complex returns at the round-trip delay to that pixel. Coherent
BP needs the antenna position to a small fraction of the 7.1 cm centre wavelength; a 2 cm error shifts the
round-trip phase by about 3.5 rad and defocuses the image. The field system has no autofocus.

Summing envelopes instead of complex values tolerates position error but discards phase. Summed into one image
(`ENVj`), the envelopes collapse into range rings, and where a target sits along the rail is close to lost. Kept
apart (`ENVSj`), the 61 envelopes still record each target's range hyperbola, which pins down its cross-range
position without any phase.

**Goal:** from a phaseless, position-error-corrupted measurement, reconstruct the image a perfectly calibrated
coherent system would produce, so that unexploded ordnance (UXO) can be found in it, and measure whether a
conditional diffusion model does this better than a deterministic network.

Success on held-out simulated data means:
1. **Detection:** a detector finds targets in the reconstruction at a rate close to what it finds in correct BP;
2. **False alarms:** the reconstruction adds few false alarms, including on scenes with no target;
3. **The image itself:** the reconstruction is closer to correct BP than the input, as measured by skill against the mean image.

## 2. Data (v3)

Simulated scenes come from a MATLAB port of the lab's P452 back-projection processor, calibrated against a real
on-ground scan from 8 November 2026. Each scene is a 20 ft × 20 ft patch imaged on a 64 × 64 grid (9.5 cm
pixels). Scenes vary:
- soil moisture (5–35%), roughness, rocks, metal fragments and trees;
- clutter gain (−15 to +8 dB), raw-data SNR (3–30 dB) and position-error standard deviation (up to 2 cm);
- targets: up to 4 per scene, from seven ordnance types (a 40 mm grenade up to a 155 mm projectile) plus the lab's 4.5 in × 12 in steel pipe.

| Field | Meaning | Role |
|---|---|---|
| `BP` | Coherent BP, exact rail positions | Reconstruction target x |
| `BPj` | Coherent BP of position-error data | Input y, easier task (learned autofocus) |
| `ENVj` | Envelope BP of position-error data | Input y, phaseless baseline |
| `ENVSj` | Envelope stack of position-error data, 61 × 191 | Input y, **phaseless main task** |
| `BPT` | Coherent BP of the targets alone, no clutter | Detection ceiling; apparent label positions |
| `targets`, `scr` | Type, position, yaw, size; true per-target SCR | Labels; "visible" means SCR > 6 dB |
| `scene`, `acq` | Soil, clutter, SNR, position-error statistics | Error analysis by condition |

Images are magnitudes, range-compensated (R²) and mapped to [−1, 1] by the shared `to_model()`.

**Splits:**
- **Validation:** shard 1, 500 scenes, 965 targets, 497 of them with SCR > 6 dB, 54 empty scenes.
- **Training:** shards 2–40, 19,500 scenes.
- **Test:** a separate 1,000-scene set generated with another seed. It is used once, for the final numbers, and has not been touched.

Three real P452 scans go through the same chain (`p452_training_grid.py`). Three scans are too few for statistics, so they are reported qualitatively.

## 3. Method: conditional diffusion reconstruction

**Model.** A denoising diffusion probabilistic model (DDPM; Ho et al., 2020) learns p(x | y). The forward process is

x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε,  ε ~ N(0, I),

with a linear β schedule and T = 1000 steps. The noise predictor ε_θ(x_t, y, t) is a U-Net (Ronneberger et al.,
2015; about 18 M parameters, base width 64). It is trained with ‖ε − ε_θ(x_t, y, t)‖² for 50,000 steps at
batch 64, with bf16 precision and an EMA of the weights. The condition y is concatenated with x_t as extra input
channels. In score terms, ε_θ ≈ −√(1 − ᾱ_t) ∇ log p_t(x_t | y), so sampling is noisy descent on a learned
conditional energy, and the U-Net is only the backbone that parameterises it. This keeps the algorithm and the
backbone separate choices, which Section 4 relies on.

**Sampling.** DDIM with 50 reverse steps, 8 independent samples per input. The pixel-wise mean of the samples is the point estimate; their standard deviation is a candidate uncertainty map.

**Three inputs, one model:**

| y | Channels | What it tests |
|---|---|---|
| `BPj` | 1 | Learned autofocus: phase present, positions wrong |
| `ENVj` | 1 | Phaseless, cross-range collapsed (expected to fail on cross-range) |
| `ENVSj`, delay-aligned | 61 | Phaseless, cross-range kept |

**Delay alignment.** For every output pixel (x, y) and rail position k, the slant range is
R_k = √((x − x_k)² + y² + h²), with antenna height h = 5.25 ft. Reading position k's envelope at R_k (linear
interpolation) gives a (61, 64, 64) tensor whose channel k is that position's view of the scene.
- **Check:** its Hann-weighted sum reproduces `ENVj`, with correlation 0.9999 on validation scenes.
- **Why keep the channels apart:** separately, they preserve whether the 61 positions agree, which is what `ENVj` throws away.
- **Cost:** the alignment is one fixed gather on the GPU, so no new data files are needed. A left-right mirror flips both the columns and the order of the rail positions.

## 4. Baselines

Every learned method uses the same U-Net backbone, the same y, the same training pairs and the same
normalisation, so differences come from the training algorithm.

| Method | Algorithm | Output | Status |
|---|---|---|---|
| Input only | the corrupted image itself | one image | done |
| Mean image, shuffled scene | chance levels for the metrics | one image | done |
| Regression | MSE, learns E[x \| y] | one image | done (BPj, ENVj, ENVSj) |
| **Conditional diffusion** | denoising score matching on p(x \| y) | 8 samples; mean, s.d. | done (BPj, ENVj, ENVSj) |
| Detector on the input | the detector trained directly on y, no reconstruction | detections | BPj and ENVj done; ENVSj to do |
| Conditional GAN (pix2pix) | L1 + patch adversarial loss | one image | should-have |

The detector-on-input row is new. If a detector trained directly on `BPj` finds more targets than any
reconstruct-then-detect pipeline, the case for reconstruction has to rest on false alarms, on a usable image for
an operator, or on a detector fine-tuned on reconstructions (Section 5). It cannot rest on detection alone.

Classical imaging baselines are dropped. The range migration algorithm (RMA) and sparse recovery need phase and
raw data, and raw cubes are stored for only every 50th scene.

**Gate 1 (Stage 1 → Stage 2).** On validation, for `BPj` and for the phaseless input:
- diffusion is at least as good as regression on detection of SCR > 6 dB targets;
- **and** diffusion is better than regression on either detection or false alarms per scene, judged by a paired bootstrap confidence interval.

If diffusion fails on the phaseless input but passes on `BPj`, that is reported as the result. It is not a reason to stop.

## 5. Stage 2: detection on reconstructions

**Detectors.** All detectors are trained on correct `BP` with apparent-position labels, then scored unchanged on
every reconstruction:
- **CNN heatmap** (done): the shared U-Net outputs one map whose peaks are target centres.
- **ViT heatmap:** 4 × 4 patches give 256 tokens. A small transformer encoder works on them and an upsampling head outputs the same heatmap, so it is trained and scored exactly like the CNN.
- **DETR** (Carion et al., 2020): optional.

At 256 tokens, attention cost is negligible, so attention efficiency is not a question here; token pruning is out of scope.

**Protocol.** Each detector is scored on the following inputs from the same validation scenes:

| Input | Role |
|---|---|
| `BPT` | Label ceiling: no clutter |
| `BP` | Upper bound for any reconstruction |
| y (`BPj`, `ENVj`, `ENVSj`) | Lower bound |
| Regression output | Deterministic reconstruction |
| Diffusion mean and single sample | The proposed method |
| Detector trained on y | Detection without reconstruction |

**Fine-tuning.** If detection on reconstructions stays well below the detector-on-input baseline, the detector is fine-tuned on reconstructed training images, first regression outputs, then diffusion outputs. Sampling the training set on the A100 takes about 1 h per model. That is the fair test of "the diffusion prior helps the detector."

**Gate 2 (Stage 2 → Stage 3).** The ViT detector matches the CNN on BP within the confidence interval, and the diffusion pipeline beats the regression pipeline on detection or false alarms. If the CNN wins, it is used downstream and that is reported; the diffusion results do not depend on it.

## 6. Stage 3: architecture changes (future work unless time allows)

Stage 3 changes one component at a time, chosen by the failure seen in Stage 2, with the algorithm and data held fixed. Choices:
- a transformer denoiser over the 256 patch tokens (DiT; Peebles and Xie, 2023);
- cross-attention conditioning on the 61 stack channels instead of concatenation;
- autoguidance (Karras et al., 2024).

The validation results so far point at the third. On the phaseless inputs, diffusion samples are sharp but add false alarms, and guidance against a weaker model targets exactly that error. Stage 3 runs only if both gates pass with time left. Stages 1 and 2 alone are a complete project.

## 7. Evaluation

All metrics are computed in the [−1, 1] model domain on validation during development and once on the test set.

| Metric | Definition | What it catches |
|---|---|---|
| Skill | 1 − MSE / MSE(mean training image); also inside target footprints, and for the range and cross-range profiles separately | Pixel error relative to a trivial guess; whether cross-range is recovered |
| PSNR, SSIM | Against `BP` | Reported for completeness. In the log domain they mostly score clutter texture |
| Detection | Free-response curve: detection rate against false alarms per scene. Hit = inside the footprint, max(3 px, (length/2 + 0.2 m)/pixel). Summary: mean detection over 0.125–2 false alarms per scene, for SCR > 6 dB targets | Detection across thresholds |
| False alarms at a fixed threshold | Detection rate and false alarms per scene at the threshold that gives correct `BP` 0.5 false alarms per scene | Artifacts the reconstruction adds; the hallucination measure |
| Empty-scene firing | Share of the 54 empty scenes where the detector fires, with its confidence interval (about ±13 points) | Targets invented by the prior |
| Centre-line false alarms | False alarms near cross-range 0, reported separately | The mean-removal ghost that the real processor also produces |
| Localisation error | Matched detection to apparent position, in cm | Position accuracy |
| Uncertainty check | Correlation of the sample standard deviation with the actual error | Whether the uncertainty map can be trusted |
| Time | Seconds per image for 8 samples × 50 steps | Practicality |

With 497 visible validation targets, a detection rate carries about ±4.4 points (95%). Differences between methods are therefore tested with a paired bootstrap over scenes, not by comparing separate intervals. Results are also broken down by SCR, position-error size and target type.

## 8. Results so far (validation, 500 scenes)

The detector is the CNN heatmap trained on `BP` with apparent labels. "Detection" is mean detection over 0.125–2
false alarms per scene, for SCR > 6 dB targets. "False alarms" are per scene at the correct-BP threshold.

| Method | Skill | Cross-range skill | Detection | False alarms |
|---|---|---|---|---|
| Correct `BP` (upper bound) | 1 | 1 | 0.59 | 0.51 |
| `BPT`, no clutter (label ceiling) | n/a | n/a | 0.77 | 0.52 |
| `BPj` input | 0.16 | −0.29 | 0.32 | 1.11 |
| Regression, `BPj` | **0.66** | **0.55** | 0.30 | 1.29 |
| Diffusion mean of 8, `BPj` | 0.63 | 0.52 | **0.35** | 1.19 |
| Diffusion single sample, `BPj` | 0.38 | 0.20 | 0.33 | 1.02 |
| Detector trained on `BPj` (no reconstruction) | n/a | n/a | **0.38–0.40** | n/a |
| `ENVj` input | −1.57 | −2.44 | 0.05 | 0.03 |
| Detector trained on `ENVj` (no reconstruction) | n/a | n/a | **0.27** | n/a |
| Regression, `ENVj` | 0.58 | 0.30 | 0.23 | 0.29 |
| Diffusion mean of 8, `ENVj` | 0.51 | 0.22 | 0.22 | 0.63 |
| Regression, `ENVSj` (stack) | **0.60** | **0.34** | **0.29** | **0.28** |
| Diffusion mean of 8, `ENVSj` | 0.55 | 0.29 | **0.29** | 0.55 |
| Diffusion single sample, `ENVSj` | 0.25 | −0.22 | 0.24 | 1.08 |

1. **The envelope stack makes the phaseless task work.** Regression on `ENVSj` finds visible targets at 0.29, about the same as regression on coherent but defocused `BPj` (0.30), with one-fifth of its false alarms (0.28 against 1.29). Without phase and without the stack, `ENVj` gives 0.05 raw and 0.23 after regression.
2. **Diffusion helps detection only when phase is present.** On `BPj` the diffusion mean beats regression on detection by 5 points, at slightly lower skill: the predicted trade-off, but at the edge of significance. On `ENVSj` the two detect equally, and diffusion doubles the false alarms.
3. **The 8-sample mean beats a single sample on every metric**, so it is the reported operating point. A single sample is sharper but noisier.
4. **The uncertainty map does not track error** (correlation 0.12–0.16), so calibrated uncertainty is not claimed.
5. **A detector trained directly on the input outperforms reconstruct-then-detect on detection**: 0.38–0.40 on `BPj` against 0.35, and 0.27 on `ENVj` against 0.23 for the `ENVj` reconstructions. Only the stack reconstruction (0.29) edges past the `ENVj` detector, and not significantly. Reconstruction has to earn its place through false alarms, an interpretable image, or a fine-tuned detector (Section 5).

Gate 1 is not yet passed for the phaseless input: diffusion matches regression on detection but adds false
alarms. For `BPj` it is borderline and needs the paired test.

## 9. Risks, scope and plan

| Risk | Status and mitigation |
|---|---|
| Phaseless reconstruction invents targets | Measured: diffusion adds false alarms on the phaseless inputs. Report it; try autoguidance only if time allows |
| Reconstruction does not beat a detector on the raw input | Measured on `BPj`. Fine-tune the detector on reconstructions, and report false alarms and image quality as the case for reconstruction |
| Differences are within noise | Paired bootstrap over scenes; test set once at the end |
| Simulation does not match real scans | Real scans qualitative only. The bright return about 0.6 m beyond the pipe in the 8 November scan is treated as unexplained. A real coherent image is already a `BPj`, so the `BPj` model is the most meaningful real-data demonstration |
| Transformer detector loses to the CNN | Reported as a finding; the CNN is used downstream |

**Remaining work, in order:**
1. Paired bootstrap tests between methods.
2. Detectors trained on `ENVj` and `ENVSj`.
3. Detector fine-tuned on reconstructions.
4. ViT heatmap detector.
5. Breakdowns by SCR, error size and type; centre-line false alarms; timing.
6. Test set, once.
7. Real scans.
8. Report and slides.

The conditional GAN is a should-have. Stage 3 is future work.

**Out of scope:** the RFbeam V-MD3 sensor, token pruning, target-aware tuning, kernel design, embedded deployment, and DOLPH-style posterior sampling with an explicit measurement model (Shoushtari et al., 2022), which needs raw data that exists for only 400 of the 20,000 scenes.

## References

- Ho, J., Jain, A., and Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS.
- Song, J., Meng, C., and Ermon, S. (2021). Denoising Diffusion Implicit Models. ICLR.
- Shoushtari, S., Liu, J., and Kamilov, U. S. (2022). DOLPH: Diffusion Models for Phase Retrieval. arXiv:2211.00529.
- Karras, T., et al. (2024). Guiding a Diffusion Model with a Bad Version of Itself. NeurIPS.
- Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
- Isola, P., Zhu, J.-Y., Zhou, T., and Efros, A. A. (2017). Image-to-Image Translation with Conditional Adversarial Networks. CVPR.
- Carion, N., et al. (2020). End-to-End Object Detection with Transformers. ECCV.
- Dosovitskiy, A., et al. (2021). An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR.
- Peebles, W., and Xie, S. (2023). Scalable Diffusion Models with Transformers. ICCV.

The DDIM and ViT references are new in this version. Check that you have read them before submitting.

## AI usage disclosure

Claude helped restructure this proposal, wrote and ran parts of the training and evaluation code, and drafted text from the authors' dataset documentation, code, notes and validation results. The simulated dataset, the real P452 scans, the MATLAB simulator and the back-projection chain are the authors' own work (Nicholas Boo-Rivera and Run Xu). The authors have checked every technical claim and kept only references they have read.
