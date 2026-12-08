# Initial-state site identity audit

Completed at 2026-11-13T15:05:17.469826+00:00. Fixed normalized-shape tolerance: **1e-5**.

Only the three initial-state arrays were used. No targets, year-40 values, forcing, geographic masks, model weights or leaderboard feedback were read.

## Exhaustive nearest-neighbor results

| Search | Unique verified | Ambiguous | Unmatched | Median first distance | Median second distance | Median maximum shape error |
|---|---:|---:|---:|---:|---:|---:|
| ssp126_to_historical | 0 | 0 | 6171 | 0.352431098 | 0.377347698 | 0.143973931 |
| ssp585_to_historical | 0 | 0 | 6171 | 0.346587233 | 0.370772826 | 0.144574075 |
| ssp126_to_ssp585 | 0 | 12 | 6159 | 0.176231345 | 0.330648177 | 0.0743622877 |
| ssp585_to_ssp126 | 0 | 12 | 6159 | 0.167609086 | 0.327142768 | 0.0725158 |

A verified match requires identical degeneracy flags and maximum absolute error no greater than 1e-5 across all 105 normalized shape coordinates. Every candidate capable of passing this rule was checked directly. Unique matches are candidate input correspondences; they are not independent proof of biological site identity.

## Duplicate fingerprints and repeated assignments

- historical: 54064 distinct exact fingerprints; 1 duplicate groups containing 89 rows; largest group 89.
- ssp126: 6162 distinct exact fingerprints; 3 duplicate groups containing 12 rows; largest group 5.
- ssp585: 6162 distinct exact fingerprints; 3 duplicate groups containing 12 rows; largest group 5.
- ssp126_to_historical: 0 distinct uniquely verified historical rows; 0 historical rows receive repeated unique assignments, involving 0 query rows.
- ssp585_to_historical: 0 distinct uniquely verified historical rows; 0 historical rows receive repeated unique assignments, involving 0 query rows.

## SSP correspondence

- same_row_equal_raw_state_values: 0.
- same_row_verified_shape_matches: 12.
- same_row_shape_max_error: median 0.096282532; maximum 1.
- unique_ssp126_to_ssp585_pairs: 0.
- mutual_unique_pairs: 0.
- unique_cross_scenario_pairs_at_same_row_index: 0.
- mutual_unique_pairs_at_different_row_indices: 0.
- same_row_both_unique_historical_matches: 0.
- same_row_equal_unique_historical_matches: 0.
- shared_unique_historical_reference_rows: 0.
- cross_scenario_unique_pairs_with_two_historical_matches: 0.
- cross_scenario_unique_pairs_with_agreeing_historical_matches: 0.

## Interpretation

This run tests the strict seven-profile positive-affine fingerprint hypothesis at a threshold fixed before seeing results. A failed match does not distinguish a different underlying state from quantization, degeneracy-flag changes or another encoding. The threshold was not relaxed and no other representation was selected using these results. No competition predictions were generated.

The earlier historical experiment used static forcing channels and is recorded in SPECIFICATION.md; its zero-match result is not reused as evidence for this distinct state-profile test.

## Reproduction and resources

- Elapsed time: 8.085 seconds; maximum resident memory: 334.27 MiB.
- Address-space cap: 4294967296 bytes; numerical thread limit: 2; elapsed-time limit: 600 seconds.
- Script SHA-256: `7f3dae785d6cd954da9a90285e446c7bd36d612c336e2a5c8f56da5b621f573d`.
- Specification SHA-256: `7327a3093232eab8237a49b99c1ffa2d3743dde9dd24db11bd91ae48487bb8db`.
- Full distributions, input hashes, environment details and correspondence counts are in receipt.json. Per-query diagnostic CSVs retain the first and second neighbor, direct distances, shape errors, flags and verified-match counts.

Run the script's smoke command first, then its run command with the three-input data directory, this specification and a new output directory. Existing output directories are rejected.
