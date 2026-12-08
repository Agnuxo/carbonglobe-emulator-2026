# Age-specific LightGBM specialists

## Status

Implementation and the final synthetic CPU smoke test are complete. The climate summaries, residual objective, stopping metric, and resource controls received an independent review. No plan has been prepared and no model has been fitted to real competition data by the implementation agent.

This experiment tests one LightGBM regressor for each age and target, using two predeclared feature sets. There is no parameter search, neural-network sweep, fitted blend, or leaderboard optimization.

## Attribution and scientific question

The methodological motivation is the age-specific design in [EcoPhysNet: Physics-Guided Carbon Cycle Emulator](https://www.kaggle.com/code/robinamirbahar/ecophysnet-physics-guided-carbon-cycle-emulator), by **Robina Mirbahar**. The research agent inspected public version 14 and its Apache 2.0 license on 13 November 2026. This code is independently implemented. No notebook source code is copied.

The study asks whether age-specific tree models improve transfer from the initial age profile, and whether generic summaries of annual forcing add useful information. The notebook's validation numbers are not treated as verified leaderboard results. Unverified physical channel labels and ad hoc physical quantities from that notebook are not adopted.

## Two fixed arms

| Arm | Frozen state/shape inputs | Forcing summaries | Total inputs | Boosters |
|---|---:|---:|---:|---:|
| `state_shape` | 116 | 0 | 116 | 30 |
| `state_shape_climate_delta` | 116 | 519 | 635 | 30 |

Each arm contains 15 ages × 2 targets. The 116 inputs are calculated by the frozen auxiliary engine: its exact 36-feature curve2 prefix, 75 auxiliary-profile shape values, and 5 degeneracy flags. They are taken before the MLP's fitted standardization and clipping. LightGBM receives no additional fitted scaler.

Age-related columns that are constant within one specialist remain in the schema to preserve the exact feature contract. LightGBM may filter them internally. The frozen auxiliary normalization, age+40 anchor, and raw/community-affine target decoder remain unchanged.

## Forcing representation: 519 dimensions

The input is the existing annual-mean array, with shape `(sites, 40, 136)`. Monthly values are not reconstructed. The feature order is:

1. Means of the 111 channels outside `BAD = [8, ..., 31, 135]`, in ascending channel order.
2. Population standard deviations of all 136 channels, with `ddof=0`.
3. Ordinary least-squares slopes of all 136 channels over indices 0 through 39.
4. Means over indices 30 through 39 minus means over indices 0 through 9, for all 136 channels.

The slope is `sum((t - 19.5) * x[t]) / sum((t - 19.5)^2)`, for `t=0,...,39`.

All reductions use float64 and one final float32 cast. Nonfinite inputs, nonfinite results, and overflow are rejected. No physical units, names, bounds, or derived physical quantities are invented.

BAD is a frozen empirical index set, not an official physical mapping. SSP forcing normalization remains unresolved. Variation, slope, and decade differences reduce sensitivity to additive offsets, but the full representation is not generally invariant to scaling or distribution shift.

## Targets and partition

Each booster predicts:

`residual = December_year40_target / frozen_scale - normalized_age40_anchor`

The scored output is:

`prediction = max(residual_prediction + normalized_age40_anchor, 0)`

The scalers, anchor, decoder, and December year-40 target audit are inherited from the frozen parent. Preparation requires that audit to identify the exact current target-cache bytes.

Training uses geographic folds 2, 3, and 4. Fold 0 selects the boosting iteration. The existing partition contains 32,490 training sites, 10,831 tuning sites, and 10,831 audit sites. Site membership and the complete site-to-block-to-fold mapping are hashed; geographic blocks must be disjoint.

Early stopping uses MSE of the final normalized, nonnegative output on fold 0. The default LightGBM metric is disabled so it cannot control stopping.

Fold 1 was already used in previous studies. It is read only after all 60 boosters have verified completion receipts. Scores, comparisons, and intervals on that fold are descriptive. They do not select a model, decoder, parameter, or blending weight. Both arms and both decoder variants are retained.

## Fixed LightGBM configuration

| Setting | Value |
|---|---|
| Objective | `regression`, L2 loss |
| Device / threads | CPU / 4 |
| Determinism | `deterministic=True`, `force_col_wise=True` |
| Leaves / depth | 31 / unlimited |
| Minimum samples per leaf | 128 |
| Learning rate | 0.04 |
| Maximum boosting iterations | 1200 |
| Early-stopping patience / minimum improvement | 80 / 0 |
| Feature fraction | 0.9 |
| Bagging fraction / frequency | 0.8 / every iteration |
| L1 / L2 regularization | 0.0 / 1.0 |
| Histogram bins / cache limit | 255 / 256 MB |
| Seed | `20261113 + 2 * age_index + target_index` |

A given age and target use the same seed in both arms. Data, bagging, feature-fraction, and extra-tree seeds are set explicitly. There are 30 seed assignments, not repeated fits for ensembling.

L2 regularization 1.0 is a fixed implementation decision made before seeing results. Every booster records requested and effective parameters. The [LightGBM parameter documentation](https://lightgbm.readthedocs.io/en/stable/Parameters.html) describes the deterministic CPU settings and parameter aliases.

## Resources and interruption

Only one age's feature matrix is materialized at a time. The 519 forcing summaries are cached once per site and are not replicated across 15 ages. Raw arrays are opened read-only and released between stages.

The runner uses 4 CPU threads and a hard 6 GiB virtual-address-space limit. That cap is stricter than the same resident-memory cap. The synthetic smoke used approximately 216 MiB of resident memory; that measurement does not estimate full-data peak memory.

The cumulative `run`/`finalize` budget is 45 minutes of elapsed time across clean resumes. Checks run before boosting iterations and during feature construction and inference. Completed boosters are preserved on interruption. An unfinished booster is not accepted. An incomplete arm is not audited or exported.

The execution order is ascending age, then declared arm order, then height and AGB. Completing all 60 models within 45 minutes is not guaranteed. The synthetic smoke is too small to estimate training duration.

An uncleanly terminated resource receipt blocks a silent budget reset. Saved-weight `predict` retains CPU time and memory limits but remains usable after the competition deadline.

## Artifacts and reproduction

Preparation copies and hashes the parent plan, geographic partition, forcing regimes, completed parent summary, and frozen curve2 audit predictions. It records every input dataset hash and both frozen helper hashes.

Each age/target pair produces a native LightGBM model restricted to the selected iteration and a JSON completion receipt. The receipt includes parameters, software, feature schema, best iteration, model hash, tuning history, timing, feature gains, and reload verification. The fixed reload tolerance is `atol=1e-12, rtol=1e-12`.

The descriptive report includes target, age, and forcing-regime metrics; the unchanged anchor and frozen curve2 reference; a paired comparison between specialist arms; and paired comparisons with curve2. Block bootstraps use 2000 replicates, seed 20261113, and row-count weighting for sampled geographic blocks.

Standalone `predict` reads saved boosters, preprocessing metadata, public test inputs, and the submission template. It does not read training data or cached predictions, fit a transformation, or contact Kaggle. Exact reproduction requires the pinned numerical environment.

No submission is made by this program. The coordinating agent manages any future official evaluation separately.

## Frozen code and final smoke

Repository:

`D:/PROJECTS/carbonglobe-emulator-2026/src/age_specialists_20261113.py`

Clone:

`/srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/age_specialists_20261113.py`

Source SHA256, verified on Windows and the clone:

`186f462a8f36eed4d644098613fddb6faaeeddf7a98672c85c8fb3ab0f075fe7`

Parent SHA256:

`230680807f1ec9a3ccd89c8739ac149284cb5c1b5eaa5b11707fcbd213fa2905`

Auxiliary SHA256:

`5684f74e7254d045249b68bcec4d0fa889caf4ad50867c7b48e690f16483350c`

Final smoke: PASS on Python 3.13.5, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, and LightGBM 4.7.0. Two synthetic fits ran for at most 12 iterations each. Reload changed predictions by exactly zero. Four invalid forcing cases were rejected. The 519-feature order and formulas were checked against known linear series, and the 116 state features matched the frozen helper exactly.

The smoke body took 0.077 seconds, excluding imports and process startup. This is not a full-data runtime estimate. Detailed evidence is in `CPU_SMOKE.json`.

## Commands for the coordinating agent

The following commands have not been executed on real training data.

### Prepare

```bash
/srv/ai-data-250-a/ieee-carbon/.venv/bin/python -B \
  /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/age_specialists_20261113.py \
  prepare --root /srv/ai-data-250-a/ieee-carbon \
  --output /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/run \
  --controls /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/run \
  --parent-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/transfer_experiment_20261113.py \
  --auxiliary-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py
```

### Run within the 45-minute external limit

The timeout requests termination after 44 minutes 55 seconds and forces exit 5 seconds later if necessary.

```bash
/usr/bin/timeout --signal=TERM --kill-after=5s 2695s \
  /srv/ai-data-250-a/ieee-carbon/.venv/bin/python -u -B \
  /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/age_specialists_20261113.py \
  run --root /srv/ai-data-250-a/ieee-carbon \
  --output /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/run \
  --parent-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/transfer_experiment_20261113.py \
  --auxiliary-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py
```

### Reproduce the state/shape candidate from saved boosters

```bash
/srv/ai-data-250-a/ieee-carbon/.venv/bin/python -B \
  /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/age_specialists_20261113.py \
  predict --root /srv/ai-data-250-a/ieee-carbon \
  --output /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/run \
  --arm state_shape --test-transform community_affine \
  --prediction-file /srv/ai-data-250-a/ieee-carbon/research/age_specialists_20261113_v1/reproduced_state_shape_affine.csv \
  --parent-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/transfer_experiment_20261113.py \
  --auxiliary-script /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py
```

The climate-arm command uses `--arm state_shape_climate_delta` and a distinct output filename. The raw variant uses `--test-transform raw`. Each inference receipt records the generated CSV hash for direct comparison with its original candidate.
