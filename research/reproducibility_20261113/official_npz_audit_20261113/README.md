# Official scenario archives to model-cache provenance

Audit date: 2026-11-13 UTC. Result: **PASS** for both SSP126 and SSP585.

## What was checked

1. The authenticated Kaggle CLI listed the current five public competition files. Both scenario archives were listed with 1,613,963,852 bytes.
2. Both archives were located in the historical competition `datos` directory with the listed size. No new download was required.
3. All four ZIP members were read fully. Their CRCs were validated, and their SHA-256 hashes matched the historical extracted NPY files.
4. The release's unchanged `prepare_official_data.py` was executed against the two located archives in a new empty directory.
5. The two initial-state arrays, two annual-forcing arrays, and sample submission produced by that execution matched the current Windows and clone files byte for byte.

The script completed in 138.72 seconds with NumPy 2.5.4. The preparer source SHA-256 was `6fa16bf73ff1239fc9b034556c51d127c9271c315d925c2fe29fd9d44655425a`.

## Archive hashes measured locally

| Archive | Bytes | SHA-256 |
|---|---:|---|
| test_ssp126.npz | 1,613,963,852 | `e892a384be0fca069501d9f3907084e83659e16afabe6106efb8ba5f58bfb6c8` |
| test_ssp585.npz | 1,613,963,852 | `6d5e9c1c85bfa872f0e6078c85720f240126c1cdf8a77b9d8e2601e195b35417` |

The file-list API returned names, sizes, and creation dates but no publisher checksum. These are measured hashes of the located archives, not claimed official remote SHA-256 values.

## Evidence files

- `npz_to_cache_audit.json`: official file-list snapshot, archive/member hashes, fresh-output comparisons, relocation checks, and clone comparisons.
- `preparer_execution_manifest.json`: output manifest emitted by the unchanged preparer.
- `clone_public_cache_hashes.json`: independently measured hashes of the actual clone inputs.
- `audit_npz_to_cache.py`: the local verification procedure.

Newly generated arrays are outside the Git repository:

`E:/ai-emulation-work/official_npz_audit_20261113/prepared/`

Only those new copies were moved. Their hashes were verified before and after the move. Original archives and existing model inputs were not changed. No GPU, training, or submission was used for this audit.

## Organizer-facing preparation

The Kaggle file names have a `public/` prefix. Point `--competition` at the directory that directly contains `test_ssp126.npz`, `test_ssp585.npz`, and `sample_submission.csv`; this is normally the extracted `public` directory. The output directory must be new and empty.

The initial-state arrays are copied without an affine correction. Forcing is reduced using the float32 mean over the 12-month axis, in bounded site chunks. Decoding, when a model explicitly requests it, belongs to later inference.

This audit establishes cache reproducibility from the located published-format archives. It does not validate a community affine decoder, certify the physical interpretation of SSP encoding, or identify historical training records corresponding to test sites.
