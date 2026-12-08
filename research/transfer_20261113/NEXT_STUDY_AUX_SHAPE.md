# Proposed follow-up: curve2 plus auxiliary age-profile shape

Status at handoff: implementation and synthetic CPU verification are complete. The researcher reviewed the transformation against the agreed numerical contract. No plan preparation, dataset transformation, GPU fit, or Kaggle submission has been performed for this follow-up by the implementation agent.

## Scientific question

Do the shapes of the soil, LAI, GPP, NPP, and RH age profiles add useful information beyond the initial height/AGB curve, while reducing dependence on unknown positive affine encoding of those auxiliary variables?

The experiment introduces one new arm and exactly two new fits. The completed curve2 models, their receipts, and their audit predictions are frozen controls, reused without retraining.

## Frozen proposed representation

The input dimension is 116: the exact 36-feature parent curve2 prefix, followed by 75 shape values and 5 degeneracy flags.

The variable order is soil, LAI, GPP, NPP, and RH, corresponding to official channels `2:7`. Shape values are stored in variable-major order: all 15 ascending ages for soil, then all 15 ages for LAI, and so on. The 5 flags follow in the same variable order.

For each site and auxiliary variable, calculate the minimum, range, and division in float64:

`range = max(x) - min(x)`

`threshold = 8 * max_age(spacing(abs(float32(x))))`

The spacing is converted to float64 before multiplication by 8. If `range <= threshold`, all 15 shape values are zero and the flag is 1. Otherwise, calculate `q = (x - min(x)) / range` with no epsilon, clip q to [0, 1] after normalization, and set the flag to zero. No physical clamp is applied before this transformation.

Zero and subnormal spacing are retained. If and only if float32 spacing is infinite at the maximum representable magnitude, substitute the backward representable spacing. Calculate that subtraction in float64. Reject original nonfinite values and values whose float32 cast is nonfinite.

Positive affine changes shared across the 15 ages preserve an active profile algebraically in exact arithmetic. The 8-ULP degeneracy flag is not universally affine invariant: changing the offset changes numerical resolution. Tests therefore distinguish active-profile invariance from expected changes to a boundary flag. This representation intentionally discards each auxiliary profile's absolute level and range.

The two target channels retain the parent's raw and frozen community-affine variants. Auxiliary channels are neither decoded nor physically clamped. The existing target decoder remains an empirical community hypothesis; it has not been certified by the organizer.

## Controlled comparison

- New models: `curve2_aux_shape`, with seeds 20261113 and 20261114.
- Frozen controls: `curve2`, with the same two seeds.
- Training: geographic folds 2, 3, and 4. Epoch selection: fold 0.
- Architecture and configuration copied from the completed parent plan: width 512, 3 hidden layers, GELU, LayerNorm, dropout 0.20, AdamW learning rate 0.0003, weight decay 0.04, batch size 2048, at most 30 epochs, and patience 5.
- Feature normalization uses only the original training sites and the original fixed scaling sample. The 36-feature prefix and its scaler are checked against the control.
- Fold 1 is used for descriptive reporting only. It was already used in the parent study. Neither models, weights, nor transforms are selected using it.
- Report individual seeds, the fixed equal-weight seed ensemble, target/age/forcing-regime metrics, and a paired bootstrap with 2000 replicates over 10-degree geographic blocks, using seed 20261113.
- The larger input layer adds 40,960 parameters. Matching configuration and seeds does not imply identical stochastic optimization trajectories. The comparison measures the practical value of the added representation and does not isolate capacity from information.
- No blending weights are fitted with the control. No public leaderboard values enter training, transformation constants, or model selection.

## Implementation and provenance

New source:

`D:/PROJECTS/carbonglobe-emulator-2026/src/aux_shape_experiment_20261113.py`

Clone mirror:

`/srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py`

Frozen source SHA256, verified on both Windows and the clone:

`5684f74e7254d045249b68bcec4d0fa889caf4ad50867c7b48e690f16483350c`

Immutable parent engine SHA256:

`230680807f1ec9a3ccd89c8739ac149284cb5c1b5eaa5b11707fcbd213fa2905`

The new program imports verified parent helpers without replacing functions or editing the parent file. Preparation copies and hashes the frozen control artifacts and partition. Input datasets remain read-only. The new feature cache has its own SHA receipt. Checkpoints include the code version, feature schema, configuration, seed, scalers, and input provenance. They support inference without cached test predictions.

Inference processes 128 sites per chunk. The target decoder validates each complete scenario before chunking. CPU and GPU arithmetic may differ; reproduction of GPU-generated submission files should use the same GPU backend and TF32 settings as the generating run.

## Synthetic CPU verification

The final smoke test passed on the clone, without using the GPU or preparing a plan. The associated process completed successfully.

- Active positive-affine shape invariance: maximum absolute difference 0.0.
- Deliberate resolution-induced flag changes: 5, as expected.
- Invalid cases rejected: 5, covering NaN, positive infinity, negative infinity, float32 overflow, and the wrong input shape.
- Decoder preservation: all 5 auxiliary channels retained their exact float32 bits, including negative values and values above 1e6. Auxiliary shapes were identical before and after decoding. The input array was not mutated.
- Target decoder roundtrip: maximum absolute error 3.814697265625e-6; all values passed the tolerance `atol=1e-6, rtol=1e-6`.
- Other successful checks: variable-major ordering, output range, constant profiles, 8-ULP and 9-ULP boundaries, zero/subnormal spacing, the maximum-float32 fallback, the exact parent 36-feature prefix, and exact CPU checkpoint reload.

Detailed smoke evidence is recorded in `AUX_SHAPE_CPU_SMOKE.json`.

## Commands after review of the completed parent results

Preparation requires the completed parent ensemble summary and valid receipts:

```bash
/srv/ai-data-250-a/ieee-carbon/.venv/bin/python -B \
  /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py \
  prepare --root /srv/ai-data-250-a/ieee-carbon \
  --controls /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/run \
  --output /srv/ai-data-250-a/ieee-carbon/research/curve2_aux_shape_20261113_v1/run
```

After the previous GPU job exits and releases the shared IEEE lock:

```bash
env CUDA_VISIBLE_DEVICES=GPU-d60d12af-82b8-9913-7a5e-1177e774dafa \
  /srv/ai-data-250-a/ieee-carbon/.venv/bin/python -B \
  /srv/ai-data-250-a/ieee-carbon/research/transfer_20261113/aux_shape_experiment_20261113.py \
  run --root /srv/ai-data-250-a/ieee-carbon \
  --output /srv/ai-data-250-a/ieee-carbon/research/curve2_aux_shape_20261113_v1/run
```

The process has a 2-hour hard runtime limit and retains the existing deadline margin. It uses no more than 4 CPU threads and takes the same exclusive IEEE GPU lock.

The observed parent curve2 training rate was approximately 1 second per epoch. At that rate, the two new fits would spend roughly one minute in epoch loops if both reach the 30-epoch limit. Preparation, hashing, data transfer, checkpoint validation, inference, and bootstrap reporting add overhead that has not yet been measured for this new arm. The earlier 15–30 minute figure was a conservative scheduling allowance, not a measured runtime. No further timing claim is made before execution.
