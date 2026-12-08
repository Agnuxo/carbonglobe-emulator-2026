# CarbonGlobe year-40 emulation — IEEE BigData Cup 2026

Research entry for the [IEEE BigData Cup 2026 AI Emulation Challenge](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge), by Francisco Angulo de Lafuente. The task predicts canopy height and aboveground biomass after 40 years at 6,171 sites, 15 initial forest ages and two future-climate scenarios. Competition data are not redistributed.

## Verified status — November 13, 2026

| Candidate | Official public MSE | Submission ID | Status |
|---|---:|---:|---|
| S1109 historical ensemble | 0.060 | 58145080 | Selected final submission; historical weight equivalence not established |
| CUP0000, original inference | 0.118 | 58275326 | Historical reference |
| CUP0000, frozen community affine decoder | 0.106 | 58311173 | Complete; same trained weights, no retraining |
| curve2, two-seed affine ensemble | 0.108 | 58311797 | Complete; reference-GPU replay is byte-exact |
| full, two-seed affine ensemble | 0.113 | 58311811 | Complete; reference-GPU replay is byte-exact |
| aux_shape, two-seed affine ensemble | 0.096 | 58311826 | Complete; reference-GPU replay is byte-exact |

The scores above are confirmed public-leaderboard results. S1109 remains the selected submission. The new candidates do not improve its public MSE, and no private-leaderboard superiority has been established.

The first controlled diagnostic reduced the same model's official MSE by 0.012, approximately 10.2%, but did not improve the selected 0.060 submission. Its raw GPU replay matched the historical CSV to a maximum absolute difference of 2.384e-7.

Kaggle submissions close **November 16, 2026 at 05:00 UTC**. The supplementary report, code and weights are separately required by the end of November 15 AoE. See the [official overview](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/overview).

## What changed in this investigation

The historical source-domain search generated many similar models, while its best local validation scores did not translate into competitive SSP scores. The investigation now separates input representation from model capacity.

The source initial states have nonnegative height and biomass. Both test scenarios contain minima near -0.900947 and -0.401412. The old direct-regression pipeline passed these values into both model features and its age-curve anchor. The empirical decoder published by [Lucas Bruzzone](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060) is now tested explicitly:

- physical height = (stored height + 0.900947) / 0.876341;
- physical AGB = (stored AGB + 0.401412) / 0.876.

These coefficients are an empirical community hypothesis, not an organizer-certified transformation. Matching offsets does not establish the slopes. The other five initial-state channels are not silently recalibrated.

The earlier README's assertion that a scaling problem had been ruled out is withdrawn. The [historical README](docs/history/README_20261031.md) remains available as a dated record; its interpretations and leaderboard positions must not be treated as current findings.

## Frozen transfer experiment

The complete implementation is [src/transfer_experiment_20261113.py](src/transfer_experiment_20261113.py). The [specification](research/transfer_20261113/SPECIFICATION.md) fixes the hypotheses, features, split, training rules, audit, candidate policy and resource handover before evaluation.

Two arms use the same residual MLP and two fixed seeds:

| Arm | Inputs | Features |
|---|---|---:|
| curve2 | All 15 initial height/AGB states, current state, age-shifted anchor and two age terms | 36 |
| full | All seven initial-state curves, current states, anchor, age terms and eight summaries of 136 forcing channels | 1,209 |

The anchor interpolates the supplied age curve in log age at initial age + 40, capped at age 500. A learned residual corrects this reference. Both inference and evaluation clamp final predictions nonnegative.

Architecture and optimization: width 512, depth 3, LayerNorm, GELU, dropout 0.20, AdamW, learning rate 0.0003, weight decay 0.04, cosine schedule, batch size 2,048, at most 30 epochs and patience 5. Seeds are 20261113 and 20261114.

Geographic blocks define five folds. Folds 2–4 train, fold 0 selects the epoch, and fold 1 was evaluated after all four parent fits. Fold 1 had been used in earlier project work and was reused for the auxiliary-shape comparison. Its audit is descriptive, not an independent holdout result, and cannot choose new blend coefficients, decoder constants or hyperparameters.

Both raw and affine-decoded test variants are exported. Each arm's two-seed ensemble is a fixed equal mean. The program saves every checkpoint, feature scaler, configuration, data/code/partition hash and inference receipt. It cannot submit to Kaggle or change final selection.

## Auxiliary shapes and source-domain audit

The follow-up [auxiliary-shape experiment](src/aux_shape_experiment_20261113.py) extends curve2 with 75 normalized profile values and five constant-profile flags, for 116 features. Each of the five remaining state channels contributes its 15-age profile. Profile minima and maxima are computed in float64; the final features are float32. Profiles whose ranges are within eight float32 spacings are flagged and represented by zeros. The original auxiliary values are not physically clipped or assigned an unverified decoder.

For a nondegenerate profile, min–max normalization removes a positive affine scale and offset algebraically. This does not establish the actual SSP encoding, and the numerical degeneracy flag is not universally invariant under translation. This experiment uses the same two seeds, residual architecture and source split as curve2; its two-seed mean is fixed.

| Two-seed ensemble | Source fold-1 audit MSE | Official public SSP MSE |
|---|---:|---:|
| curve2 | 0.053829443692071065 | 0.108 |
| full | 0.055177558296482916 | 0.113 |
| aux_shape | 0.05772661890904988 | 0.096 |

The source audit and SSP scores measure different domains. The reused source split supports a descriptive comparison only. The auxiliary-shape model has the lowest public MSE among these three candidates, but this does not establish superior private performance.

## Completed age-specific CPU study

[src/age_specialists_20261113.py](src/age_specialists_20261113.py) completed all 60 boosters at 14:54:54 UTC, with a successful service exit. Its cumulative experimental budget was 944.59 seconds and peak process RSS was approximately 1.26 GiB. Two fixed arms use 116 state-and-shape features, or those same features plus 519 generic forcing summaries, respectively. The additional summaries comprise 111 retained-channel means, 136 standard deviations, 136 temporal slopes and 136 last-decade-minus-first-decade differences. They are not assigned unverified physical labels.

Each arm fits one LightGBM model per initial age and target: 15 ages × two targets × two arms, for 60 boosters. This study uses CPU resources and does not use the GPU. The descriptive source-audit MSE is 0.056078480877586406 for state_shape and 0.04358086365965929 for state_shape_climate_delta. The paired climate-minus-state delta is -0.012497617217927127, with a 95% geographic-block bootstrap interval of [-0.0243641690802644, -0.003995152073853174]. This reused-fold result describes the source comparison; neither candidate has an official SSP score yet. A separate inference-only CPU replay reproduced both affine candidate CSVs byte for byte from the saved boosters. Complete metrics and candidate hashes are in [descriptive_report.json](research/age_specialists_20261113_v1/descriptive_report.json). The age-specialist idea is credited to [Robina Mirbahar's EcoPhysNet notebook](https://www.kaggle.com/code/robinamirbahar/ecophysnet-physics-guided-carbon-cycle-emulator); this project's implementation is new and independent.

## Data and numerical checks

A complete comparison against the original glob_Y files covers **all 54,152 sites and all 15 ages**, for initial and year-40 height/AGB. The December index-11 caches match exactly; maximum absolute difference is zero. The corresponding Windows and Linux cache hashes also match.

The [encoding-provenance audit](research/transfer_20261113/data_encoding_provenance.md) found byte-identical SSP initial-state caches on Windows and Linux and a byte-copy extraction path in the project's unpacker. That initial audit did not verify the official-archive-to-cache chain. A follow-up comparison against the subsequently located test NPZ archives passed: both scenarios' initial-state members, all four regenerated model-input caches and the official sample template agree byte for byte. The authenticated file list confirms the archive names and sizes but does not provide a remote checksum; the measured archive hashes identify the local copies. The supplied data statistics do not establish the SSP affine transformation. These observations do not establish whether the encoding difference originated with the organizer or elsewhere.

The official export contract is exactly 185,130 unique IDs in sample order, with columns id,height,agb. The evaluation scales for height and AGB are 10.90645 and 3.39567 respectively. Every prediction must be finite and nonnegative.

The CPU smoke suite checks representation round trips, geographic isolation, feature contracts, exact checkpoint reload, finite predictions, duplicate-ID rejection and output ordering. The CUP0000 historical replay restored TF32 and its original 256-site chunks. Its CPU replay differed numerically and was recorded as a failed reproduction check.

The curve2, full and aux_shape affine ensembles each passed a separate replay from saved checkpoints on the reference GPU, with TF32 enabled and 128-site chunks. All three regenerated CSVs match their recorded SHA-256 hashes byte-for-byte. The independent portable entrypoint has passed synthetic CPU parity and failure-path checks and all three real-checkpoint GPU gates. Each regenerated affine CSV matches its recorded submission hash exactly; see [portable_gpu_gates.json](research/transfer_20261113/portable_gpu_gates.json). These checks do not certify the complete historical S1109 package.

## Reproduction commands

The new experiment expects the derived data directory already used by this project:

| File | Shape or purpose |
|---|---|
| train_y0.npy | 54,152 × 15 × 7 initial states |
| train_ydec.npy | 54,152 × 15 × 41 × 7 December states |
| train_xann.npy | 54,152 × 40 × 136 annual forcing |
| mask2d.npy | Geographic site-mask ordering |
| ssp126_test_y0.npy, ssp585_test_y0.npy | 6,171 × 15 × 7 initial test states |
| test_xann_ssp126.npy, test_xann_ssp585.npy | 6,171 × 40 × 136 forcing |
| sample_submission.csv | Exact official ID template |

The machine-readable target audit must pass before preparation. Training and model selection follow the frozen [specification](research/transfer_20261113/SPECIFICATION.md); the inference tools below read saved checkpoints and test inputs without retraining.

[src/reproduce_transfer_predictions.py](src/reproduce_transfer_predictions.py) is the mission replay helper used for the three successful GPU checks. It calls the hash-verified frozen engines and enforces the reserved GPU and exclusive lock. Its inherited mission deadline makes it unsuitable as the only final reproduction entrypoint.

The independent [src/predict_submission.py](src/predict_submission.py) and [src/carbon_inference.py](src/carbon_inference.py) extract the same inference operations without a calendar cutoff. Portable mode accepts an organizer's CPU or CUDA device; mission mode preserves the reserved-device and exclusive-lock requirements. Both use elapsed-time and signal checks. The [portable inference guide](research/transfer_20261113/PORTABLE_INFERENCE.md) records the supported families, gates and current limitations.

For example, the following generates a fresh CPU prediction file from the saved curve2 checkpoints:

```bash
python src/predict_submission.py \
  --root /srv/ai-data-250-a/ieee-carbon \
  --family transfer \
  --checkpoints /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/run/curve2_seed20261113/checkpoint.pt \
                /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/run/curve2_seed20261114/checkpoint.pt \
  --transform community_affine \
  --mode portable \
  --device cpu \
  --output-file /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/portable_curve2_cpu.csv
```

The output path must be new. A reference-GPU check additionally supplies `--expected-sha256`; a mismatch fails the gate and retains the CSV and difference report for inspection. GPU execution on the research machine must use mission mode and its lock, after the current GPU owner releases it.

Exact software versions and code/data fingerprints are stored with each prepared run. CPU and GPU inference can differ numerically; a CPU output is not certified by the reference GPU hash. No claim of byte-exact cross-hardware reproduction is made.

## Historical S1109 and final delivery

S1109 is a signed linear combination of 24 historical prediction files. Its coefficients were adjusted using public leaderboard scores. Consequently, its public score is not an independent validation estimate of the ensemble. Subsequent experiments exclude reconstruction of hidden labels from leaderboard feedback and exclude fitting new blend coefficients to public scores.

The S1109 CSV can already be reconstructed byte-for-byte from its saved prediction components. That alone does not meet the organizer's requirement to provide all trained component weights. Recovery from weights has the following confirmed status:

- All eight historical boosters passed their recovery checks.
- Restored neural seed 2 failed agreement with its historical outputs: maximum absolute differences were 8.0381 for the raw variant and 9.4916 for the stat variant.
- Restored neural seed 3 also failed historical agreement: the maximum absolute difference across its raw/stat variants was 12.204374127.
- Restored seed 4 fails historical agreement (maximum normalized raw/stat differences 10.31641005/10.29640720). The recovered reservoir also fails the 1e-6 historical tolerance (maximum 0.000271090575). All recovered weights are saved.
- A single controlled seed-2 retry is running in a verified private replica of the original software runtime. The original data and imported numerical-source hashes match; the remaining cause has not been established.

A matching training recipe does not establish matching predictions. The recovered neural and reservoir components are not treated as equivalents of their historical versions.

Recovered models are compared against both their historical components and the final composition. A recovered pipeline that differs is recorded as a new candidate, even when its training recipe matches. A final reproducibility package is complete only when its saved weights generate the selected prediction file without retraining. The complete package is not yet certified, and the supplementary submission form is not reported as submitted.

## Attribution and research record

- Dataset and benchmark: [CarbonGlobe](https://zhwang0.github.io/carbon-globe-website/) and [official source code](https://github.com/zhwang0/carbon-globe), Wang et al., NeurIPS 2025.
- Empirical decoder reference: [Lucas Bruzzone's public notebook](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060), released under Apache 2.0.
- Age-specialist motivation only: [Robina Mirbahar's EcoPhysNet notebook](https://www.kaggle.com/code/robinamirbahar/ecophysnet-physics-guided-carbon-cycle-emulator), version 14, released under Apache 2.0. No notebook code was copied into the new age-specific runner.
- Existing project code license: MIT. Dataset and external-code terms are separate; see [ATTRIBUTION.md](ATTRIBUTION.md).
- Current experimental protocol: [SPECIFICATION.md](research/transfer_20261113/SPECIFICATION.md).
- Historical research report: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md); it predates the November 13 recovery and is not the final competition report.
