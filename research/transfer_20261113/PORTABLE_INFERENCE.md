# Portable inference for the frozen transfer studies

## What is ready

The final-package entrypoint is `src/predict_submission.py`, backed by `src/carbon_inference.py`. It reproduces either the transfer family (curve2 or full, identified by the checkpoints) or the auxiliary-shape family. It performs inference only: no training arrays, labels, refitting, leaderboard queries, or Kaggle uploads are used.

The earlier `src/reproduce_transfer_predictions.py` remains the frozen mission replay helper. It imports the original engines and therefore retains their historical calendar cutoff and reserved-device checks. Do not distribute that helper as the only organizer-facing inference entrypoint.

## Runtime dependencies and inputs

The portable entrypoint needs Python, NumPy, PyTorch, the two selected checkpoints, and these prepared public inputs under `ROOT/data/`:

- `ssp126_test_y0.npy` and `ssp585_test_y0.npy`, each (6171, 15, 7).
- `sample_submission.csv`, with the official 185130-row ID order.
- For the transfer family, `test_xann_ssp126.npy` and `test_xann_ssp585.npy`, each (6171, 40, 136), matching the original engine's input contract.

The source training engines do not need to be present. Checkpoint provenance still identifies their exact training-source hashes. The entrypoint verifies its separate inference module before import and verifies all effective public input files against the checkpoint source hashes.

The source NPZ-to-cache provenance limitation recorded in `data_encoding_provenance.md` still applies. This portable entrypoint does not resolve or conceal that separate data-preparation question.

## Arguments

| Argument | Meaning |
|---|---|
| `--root` | Directory containing the prepared `data/` folder. |
| `--family transfer` | Reproduce two curve2 checkpoints or two full checkpoints from the same frozen plan. |
| `--family aux_shape` | Reproduce the two frozen auxiliary-shape checkpoints. |
| `--checkpoints FILE1 FILE2` | Exactly seeds 20261113 and 20261114, with the same arm and plan. |
| `--transform raw` | Preserve the raw initial-state interpretation. |
| `--transform community_affine` | Apply the frozen community hypothesis to height and AGB only. This is not organizer-certified preprocessing. |
| `--output-file FILE.csv` | A new CSV path, outside the input data directory. Existing files are preserved. |
| `--mode portable` | Default: run without the old competition date restriction, on the organizer's CPU or CUDA device. |
| `--mode mission` | On the research machine, preserve the reserved GPU UUID and `gpu1_ieee.lock`. |
| `--device cpu` | Default backend. |
| `--device cuda:0` | CUDA backend; portable mode also accepts another explicit logical CUDA index. |
| `--max-runtime-seconds 7200` | Monotonic execution budget, independent of calendar date. |
| `--expected-sha256 HASH` | Require exact CSV byte identity with the expected artifact. |
| `--reference-csv FILE.csv` | Supply a reference artifact for hash comparison and numerical differences on failure. |

The reserved research GPU must be used in explicit mission mode. Portable mode does not import or monkey-patch the original engines. Its independent runtime guard handles elapsed time, SIGINT and SIGTERM. Mission mode uses the same lock file as the current research jobs.

## Numerical contract and result gates

Both backends use the same 128-site chunks, 8192-row inner batch bound, nonnegative prediction clamp, and CSV formatting as the frozen engines. TF32 is explicitly enabled for CUDA matmul; inference does not use autocast. The ensemble is exactly a float64 mean of the two prediction arrays followed by one float32 conversion.

Without a supplied reference, the result is `GENERATED_UNCHECKED` with exit status 0. With a matching reference hash, the result is `PASS` with exit status 0. A mismatch yields `FAIL` and exit status 2, preserves the newly generated CSV, and writes `.sha256_diff.json`. Other errors return status 1. Every completed generation writes a `.reproduction.json` receipt.

Exact-byte reproduction is a check against a particular numerical environment. Portability does not promise identical last digits across CPU and GPU, different GPU architectures, or changed library versions. The hash gate is never relaxed silently. When reference bytes are available, a mismatch report also provides per-target maximum absolute differences, RMSE between predictions, and counts of differing values. Those are prediction-to-prediction diagnostics, not validation against hidden labels.

## Verification performed

`portable_inference_parity.json` records the completed CPU checks:

- 21 extracted pure function definitions are AST-identical to their audited sources.
- Predictions are bit-identical for curve2, full and auxiliary-shape models, with raw and affine input variants.
- The parity population has 259 sites, exercising two complete 128-site chunks and a partial final chunk.
- A standalone temporary bundle containing only the two portable Python files reproduced a complete 185130-row CSV exactly against the frozen engines.
- No training arrays were present in that bundle and no GPU was initialized.
- Timeout and signal cancellation work independently of calendar dates.
- A wrong reference hash returns exit status 2 while preserving the generated CSV.
- Mission mode rejects CUDA access when the reserved UUID is absent.

This verification used synthetic weights and public-format synthetic inputs. It is an implementation-parity result, not a competition performance result. The separate real-checkpoint GPU gate subsequently passed on November 13 at 15:02:51 UTC: curve2, full and auxiliary-shape affine predictions all match their submitted CSV hashes byte for byte. See portable_gpu_gates.json. The reference GPU was used in mission mode; the portable computation path is the same, with different resource ownership checks.

## Frozen file hashes

- Mission helper: `07a22ba119892bd7197a5402a3f955ff68b85330450271d28852a86e27a8291a`.
- Portable inference module: `8d03ba50841828ca27e20661b9a02aa6aaeb034409defd6db3245a03f4b6fe5f`.
- Portable entrypoint: `595a3382548b770019842249028c7254e642af83cc6c4dfe3934ba64aff5ead9`.
- Parent training source: `230680807f1ec9a3ccd89c8739ac149284cb5c1b5eaa5b11707fcbd213fa2905`.
- Auxiliary training source: `5684f74e7254d045249b68bcec4d0fa889caf4ad50867c7b48e690f16483350c`.
