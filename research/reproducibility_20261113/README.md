# S1109 reproducibility and saved-weight inference

## Current verified status

The historical S1109 component-CSV composition has been recovered byte for byte:
SHA-256 58e4123e893837374f81c3a7b14e0bd85c9e18fbe294c9f491ea24ef7271f15a.
That composition-only result is separate from model reproduction.

All eight LightGBM boosters have now been exported. Independent inference using
only their model files and frozen preprocessing reproduces the archived arrays:

| Output | Maximum normalized difference |
|---|---:|
| H2 L_map | 2.6156205393931836e-16 |
| H3 L2_map | 0 |
| H4 L3_aff | 0 |
| H4 L3_nc | 0 |

The newly written composition formulas were separately tested using historical
primitive predictions as explicit test fixtures. Their final difference from
S1109 was 4.440892098500626e-15. This arithmetic audit is not a claim that neural
and HRC weight recovery has already passed.

The neural seeds 2/3/4 and the full-site HRC400 readout have completed restoration.
Every saved model passes an exact tensor save/reload check. Their predictions in
the current runtime do not reproduce the historical predictions at tolerance 1e-6:

| Primitive | Maximum normalized difference | Mean squared difference |
|---|---:|---:|
| Seed 2 raw | 8.038077651163343 | 0.08081206912102491 |
| Seed 2 stationary | 9.491598333298837 | 0.08458953282834626 |
| Seed 3 raw | 12.204374127044142 | 0.10899496133322498 |
| Seed 3 stationary | 12.204374127044142 | 0.1038422286730052 |
| Seed 4 raw | 10.31641005014923 | 0.05634483672640965 |
| Seed 4 stationary | 10.296407202699317 | 0.0759452112342741 |
| HRC400 | 0.00027109057532420655 | 6.204931508090514e-10 |

These are differences between predictions, not errors against ground truth.
The seed1 S06 checkpoint already exists. The current complete weight inventory
therefore defines a restored candidate with frozen historical coefficients;
it must not be described as an exact S1109 model restoration. Its final prediction
still requires independent saved-weight inference and comparison.

An isolated copy of the original PyTorch 2.14.1+cu130 / NumPy 2.5.2 runtime has
passed CPU import and arithmetic checks. A single seed 2 diagnostic is planned
after the current verification queue. The runtime discrepancy is a hypothesis
to test, not an established explanation for the neural differences.

## Release layout

The external release directory contains code, weights and configuration.
Large model files are deliberately kept outside this source repository.

- models/boosters/: eight LightGBM text models, quantile_map.npz,
  dynamics_preprocessing.npz, C01_affine_coefficients.npy, and model metadata.
- models/S06_nn_clamp.pt: the existing seed1 residual-network checkpoint.
- models/dynamics/neural/: restored checkpoints ens_s2.pt, ens_s3.pt, ens_s4.pt.
- models/dynamics/reservoir/S03_hrc_n400.npz: input weights, recurrent weights,
  leak vector and fitted readout; inference does not regenerate the reservoir.
- configuration/S1109_composition_manifest.json: the frozen 24 outer coefficients.
- configuration/frozen_booster_recipes.json: per-model statistical parameters,
  CPU thread counts and the H2 AGB histogram-construction override.
- dependencies/lightgbm/: the original LightGBM 4.6.0 package.
- training_source/ and reservoir_source/: preserved numerical sources for optional
  retraining, with source fingerprints recorded in the restoration receipt.

No archived prediction CSV or primitive prediction NPY belongs in models/.
Inference computes all primitive predictions afresh.

## Prepare official input files

Place test_ssp126.npz, test_ssp585.npz and sample_submission.csv in one directory.
The official download stores these under public/; point --competition directly at
the directory containing the NPZ files, usually public/:

    python prepare_official_data.py \
      --competition /path/to/official_competition_files \
      --output /path/to/new_test_cache

The preprocessing command extracts only the expected NPZ members, preserves the
float32 initial states, and computes float32 annual means over month axis 2.
For optional retraining, also supply --training-source with the original
CarbonGlobe glob_X_fea.npy, glob_Y001.npy through glob_Y500.npy and data_stats.npz.
It selects December (month index 11), all years 0..40, in the documented age order.

The unmodified preprocessing command was independently run on both official NPZ
archives. All four generated test arrays and the copied template are byte
identical to the historical caches and the restoration host. The separate receipt
is official_npz_audit_20261113/npz_to_cache_audit.json.

The original training cache was independently audited against every source site and age
for the scored year and initial state. That audit is preserved separately in the
project's transfer_20261113/target_month_audit.json.

## Install the portable environment

The reference host uses Python 3.13.5, NumPy 2.5.4, PyTorch 2.15.0+cu132
(CUDA 13.2), and the bundled LightGBM 4.6.0 Linux x86_64 library.
Python 3.11 or later is required by the file-hashing API; Python 3.13.5 is the
recommended version for this release.

Keep the extracted release directory unchanged; create the environment beside it.
From the extracted release directory, on Linux:

    python3.13 -m venv ../carbonglobe-env
    ../carbonglobe-env/bin/python -m pip install --upgrade pip
    ../carbonglobe-env/bin/python -m pip install -r requirements.txt

On Windows PowerShell with Python 3.13 installed:

    py -3.13 -m venv ../carbonglobe-env
    ../carbonglobe-env/Scripts/python.exe -m pip install --upgrade pip
    ../carbonglobe-env/Scripts/python.exe -m pip install -r requirements.txt

Use that environment's Python for all subsequent commands. The requirement
torch==2.15.0 fixes the package release while permitting platform-specific builds;
the recorded reference CUDA build is 2.15.0+cu132. Check the installed build and
CUDA availability before selecting --device cuda:

    python -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

CPU execution is supported when a compatible CUDA device is unavailable.
A different build or device is not a promise of bitwise numerical equivalence.

## Regenerate a prediction without retraining

    python reproduce_champion.py \
      --data /path/to/new_test_cache \
      --bundle /path/to/release_bundle \
      --output /path/to/new_inference_run \
      --device cuda --execution-mode portable --cuda-index 0

This CUDA command preserves the device policy used to generate the reference
candidate. Its recorded runtime and final CSV fingerprint are the reproduction
reference; comparison with the historical S1109 is a separate test.

The entry point verifies every file in release_manifest.json before launching:
relative paths, byte sizes and SHA-256 hashes. Missing, changed, extra or escaping
assets fail before numerical execution. Its own manifest is excluded from self-hashing.
It runs the boosters, the four neural seeds, the HRC, and the frozen composition.
It never fits a model or accesses Kaggle. It writes:

    new_inference_run/final/S1109_restored_candidate.csv

The CSV has 185130 unique IDs, columns id,height,agb, and official template order.
The name deliberately avoids asserting historical identity before comparison.

Portable mode is the default and respects CUDA_VISIBLE_DEVICES and never opens the workspace lock or
requires a specific GPU UUID. On other platforms, install the pinned dependencies;
the bundled original LightGBM binary is selected only on Linux x86_64.

Our shared workspace uses --execution-mode mission instead. Mission mode requires
the agreed UUID, visible index zero and the canonical nonblocking GPU lock.
All workspace CUDA launches must explicitly select mission mode.

Both modes preserve the historical hybrid policy: raw/stationary neural rollouts
and HRC use the requested device; quantile-mapped and affine-decoded S06 variants
always use CPU, as the original H2/H4 scripts did. With --device cpu, all components
run on CPU. This is a portable alternative, not a claim of exact equivalence.
In a 96-site seed1 check, CPU raw/stationary outputs differed from the archived
GPU outputs by maxima 4.984154884e-6 and 4.212751753e-6; decoded outputs matched.
The full CPU final CSV has not been measured. Numerical agreement across
CPU/GPU kernels and hardware must be measured rather than assumed.

## Compare with the historical final submission

Comparison is a separate operation; the historical CSV is not an inference input:

    python verify_champion.py \
      --generated /path/to/new_inference_run/final/S1109_restored_candidate.csv \
      --reference /path/to/protected_S1109.csv \
      --output /path/to/final_comparison.json \
      --tolerance 1e-6

The verifier reports byte identity, numeric identity, ID order, target-wise
maximum differences, and the aggregate difference. It classifies the result as
historical_numerical_reproduction only when the final normalized maximum is
within the requested tolerance. Otherwise it is a new_restored_candidate.

The difference from a historical prediction is not predictive MSE against truth.
The frozen mixture coefficients were selected using historical public leaderboard
scores; their estimated score is not an independent validation measurement.

## Repeat training when needed

Boosters:

    python restore_champion_boosters.py --deps /path/to/release_bundle/dependencies \
      recover --data /path/to/full_training_cache \
      --model-config /path/to/release_bundle/configuration/frozen_booster_recipes.json \
      --output /path/to/new_booster_training

An optional --references directory enables separate comparison with archived
primitive arrays. No reference arrays are required to fit or save the models.
The source defaults to two CPU threads unless the frozen model configuration or
the explicitly authorized --historical-threads mode is supplied.

The exact recovered configuration uses H2=6 threads, H3=3, H4 climate=3.
The already exact H4 no-climate models used two threads.
H2 AGB explicitly fixes force_col_wise=True. Changing thread counts or relying on
automatic histogram selection was experimentally shown to change some historical
predictions; these settings are part of the reproduction recipe.

Portable neural and HRC training for organizers:

    python train_champion_dynamics.py \
      --data /path/to/full_training_cache \
      --output /path/to/new_dynamics_training \
      --components all --seeds 2 3 4 --device cuda --cuda-index 0 --execute

The default source paths resolve to training_source/ and reservoir_source/ beside
the entry point. They can be overridden with --legacy-source and
--reservoir-source. No specific GPU UUID, workspace lock or date is required.
Portable CUDA respects CUDA_VISIBLE_DEVICES. Use --device cpu for CPU execution,
which can be much slower. Inputs are linked read-only by convention; the trainer
does not write through these links. If linking is unavailable, it copies inputs.
Use --copy-inputs to require separate copies.

The portable entry point calls the exact same save_preprocessing, recover_neural
and recover_reservoir functions as the preserved restoration runner. It changes
only environment, paths and device selection; all fitting loops and checkpoint
operations are shared. It loads common, dataset, hrc_onestep and nn_onestep from
their explicit frozen file paths so an unrelated cwd/src cannot shadow them.

The default seeds 2/3/4 align with the restoration bundle assembler, which retains
the supplied seed1 checkpoint at models/S06_nn_clamp.pt. To repeat seed1 training
separately, use --components neural --seeds 1 with another new output directory;
the resulting checkpoint is neural/ens_s1.pt. Seed1 uses the same full-site recipe.

The separately preserved restore_champion_dynamics.py is the original mission
runner and deliberately retains the research workspace GPU UUID and lock. It is
evidence of the restoration execution, not the organizer training entry point.

Without --execute, either runner prints a plan and does not train. Optional
--references enables separate post-training comparison with archived arrays.
Each neural checkpoint is saved atomically before prediction and reloaded with
exact tensor equality. HRC stores and verifies all fixed and fitted tensors.

The neural recipe uses 24 epochs, 512x3 GELU residual MLPs, AdamW, OneCycleLR,
scheduled teacher forcing, state bounds and gradient clipping exactly as in the
frozen original source. HRC400 accumulates its full-site ridge equations in
float64, uses ridge 10, and stores the float32 readout used for inference.

## Numerical runtime provenance

The original neural ensemble log records PyTorch 2.14.1+cu130 / CUDA 13.0.
The restoration host currently uses PyTorch 2.15.0+cu132 / CUDA 13.2.
The observed default flags match: TF32 matmul disabled, TF32 cuDNN enabled,
float32 matmul precision highest, deterministic algorithms disabled,
cuDNN deterministic false, and cuDNN benchmark false.
No CUBLAS_WORKSPACE_CONFIG override is present.

Matching a recipe and its seeds does not guarantee identical neural weights
across library versions or hardware. Every restored output is compared explicitly.
The original HRC runtime version has not been independently confirmed.

## Audit artifacts

The source repository preserves the following audit records; the release's
models/dynamics/ directory also includes its complete recovery report.

- audit_composition.md: independent formula, scaling and clipping review.
- composition_arithmetic_audit.json: explicit historical-fixture arithmetic check.
- cpu_exact_comparison.json: separate saved-weight booster verification.
- precision_runtime_audit.json: observed runtime flags and versions.
- dynamics_recovery_report.json: completed current-runtime model recovery and measured differences.
- private_runtime_import.json and private_runtime_transfer.json: isolated original-runtime preparation.
- original_training_data_identity.json: original-host and restoration-host input fingerprints.
- official_npz_audit_20261113/npz_to_cache_audit.json: official NPZ preprocessing audit.
- S1109_composition_manifest.json: exact historical coefficients and provenance.
- The release model metadata records individual weight hashes and training settings.

The complete reproduction gate is the final CSV generated from saved weights.
Passing individual component checks is insufficient because the affine mixture
can amplify component errors.
