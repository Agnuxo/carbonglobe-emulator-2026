# Input-only site identity experiment

Frozen on November 13, 2026, before loading or calculating the new matching results.

## Question and historical review

Can a test site's 15-age initial-state profiles identify a unique row among the 54,152 historical sites if the test encoding is a positive affine transformation within each channel? This is an input correspondence experiment, not a target prediction or a leaderboard experiment.

The reviewed historical `src/locate_test_sites.py` used a cKDTree on seven standardized forcing channels, indices 129–135. Its saved `E:/ai-emulation-work/site_match.json` reported zero matches at distance <1e-6 and 5,530 distinct nearest historical rows among 6,171 test rows in each SSP. That test used different inputs and a different representation. A bounded search of 96 source/research/documentation/test files, plus the top-level research documents, found no previous seven-profile state-shape identity test. The existing auxiliary-shape experiment normalizes five profiles but does not search for site identities. Historical results are not results of the experiment specified here.

## Inputs and exclusions

Read only `train_y0.npy` (54,152 × 15 × 7), `ssp126_test_y0.npy` and `ssp585_test_y0.npy` (each 6,171 × 15 × 7) from the existing data directory. Verify shape, floating dtype and finite values, and record each file's SHA-256. Use zero-based row indices, not inferred geographic coordinates. Do not load year-40 states, target arrays, forcing, masks, coordinates, model weights, submissions or leaderboard values. Do not modify input caches or generate a competition prediction file.

## Frozen representation

For each site and each of seven channels, compute the 15-age minimum and range in float64. Compute the maximum positive float32 spacing of the absolute original values. If forward spacing at the maximum finite float32 value is infinite, use the float64 difference to the next representable value toward zero. Reject nonfinite originals and float32 overflow.

A profile is degenerate when its range is at most eight times that maximum spacing. Represent it by 15 zeros and flag 1. Otherwise use `(x - min) / (max - min)` and flag 0. Apply only the numerical [0,1] clamp after division; use no physical clamp, absolute epsilon or learned scaling. Retain float64 shapes for this diagnostic. The fingerprint is 105 shapes in channel-major order, ascending age within each channel, followed by seven flags: 112 dimensions. The degeneracy rule is the rule in the frozen auxiliary-shape engine, SHA-256 `5684f74e7254d045249b68bcec4d0fa889caf4ad50867c7b48e690f16483350c`.

Active profiles are algebraically invariant to positive affine changes in exact arithmetic. Quantization can perturb them, and the precision-based degeneracy flag is not universally invariant under translation. A negative scale, age permutation, channel permutation or different underlying initial state is outside this hypothesis.

## Exact searches and fixed verification threshold

Run four exhaustive searches: SSP126 → historical, SSP585 → historical, SSP126 → SSP585, and SSP585 → SSP126. Use unweighted Euclidean distance in the 112-dimensional fingerprint and retain the first two neighbors. Resolve equal direct distances by the lower reference row index. Compute distances in blocks of 128 query sites with float64 matrix multiplication; directly recompute candidate distances from feature differences near the first/second boundary to avoid cancellation. Use the predetermined squared-distance numerical guard `64 * float64_epsilon * 112**2`, independently of any observed matching result.

A **verified shape match** requires equal seven-bit degeneracy flags and maximum absolute difference across all 105 normalized shape coordinates **at most 1e-5**. This is a normalized shape error, not an error in physical target units. Exhaustively verify every candidate that can pass this criterion: its squared Euclidean distance cannot exceed `105 * (1e-5)**2`; include the numerical guard before direct verification. Report no match, exactly one verified match, or multiple verified matches. Do not relax the threshold after seeing results. Verification establishes an input fingerprint match, not independently proved biological site identity.

## Reports fixed in advance

- For every query, save first/second reference indices and direct Euclidean distances, their distance gap, first-neighbor maximum shape error, the number of verified matches, and the unique verified reference index when present.
- Summarize distance/error distributions, zero/one/multiple verified matches, distinct assigned historical rows, repeated assignments, and exact duplicate fingerprints within each input population.
- Report correspondence between SSP126 and SSP585: direct unique/mutual shape matches, same-row matches, and agreement of their unique historical assignments. Keep unmatched and ambiguous rows explicit.
- Record script/specification/input hashes, package and thread-pool metadata, elapsed time, maximum resident memory, completion status and the fixed threshold. Save an English Markdown report, JSON receipt and per-query diagnostic CSVs. These CSVs are correspondence diagnostics, not competition submissions.
- If no unique matches pass, report that result under this representation and threshold. Do not use targets or leaderboard feedback to select another representation or threshold in this run.

## Resource and execution contract

Use at most two numerical CPU threads and no GPU imports or calls. Set numerical-library thread limits before importing NumPy and enforce them with threadpoolctl. Set Linux address-space limit to 4 GiB. Limit the complete real-data run to 600 elapsed seconds, with deadline checks between blocks and a termination signal. If a limit or check fails, retain a failure receipt and any completed diagnostics and mark the study incomplete; do not silently resume with a different method. Run a small synthetic CPU smoke check before the real-data run.

All new files belong under `research/site_identity_20261113`; existing scripts, documentation outside that directory, caches, models and submissions remain unchanged. The specification is frozen before the new input-only results are calculated.
