# Initial-state site identity audit — November 13, 2026

## Result

The frozen seven-profile fingerprint did **not** recover a verified historical-site correspondence for either SSP scenario. The run used only the three initial-state input arrays, with no target or leaderboard access.

| Search | Unique verified matches | Ambiguous queries | Unmatched queries | Minimum nearest L2 distance | Median nearest L2 distance | Median second L2 distance |
|---|---:|---:|---:|---:|---:|---:|
| SSP126 → historical | 0 | 0 | 6,171 | 0.0386385981 | 0.3524310981 | 0.3773476978 |
| SSP585 → historical | 0 | 0 | 6,171 | 0.0378591207 | 0.3465872325 | 0.3707728260 |
| SSP126 → SSP585 | 0 | 12 | 6,159 | 0 | 0.1762313452 | 0.3306481768 |
| SSP585 → SSP126 | 0 | 12 | 6,159 | 0 | 0.1676090858 | 0.3271427677 |

Verification required equal degeneracy flags and maximum absolute normalized shape error no greater than **1e-5** across all 105 shape coordinates. A passing pair must have Euclidean distance at most sqrt(105) × 1e-5, approximately 0.00010247. The closest historical pairs are well outside that bound.

The 12 ambiguous cross-scenario queries belong to three duplicate-fingerprint groups of sizes **3, 5 and 4** in each SSP. They do not provide unique identities. Historical inputs contain one exact duplicate-fingerprint group of 89 rows. The fingerprints have 54,064 distinct historical values and 6,162 distinct values in each SSP.

This result applies to the fixed representation and threshold. It does not independently establish that the biological sites differ: quantization, degeneracy changes or a different input encoding can break the proposed fingerprint. No threshold was relaxed, no alternative representation was selected from these results, and no competition predictions were generated.

## Protocol and artifacts

- [SPECIFICATION.md](SPECIFICATION.md): protocol saved before the new matching results, including the historical static-forcing search and all fixed decisions.
- [site_identity.py](site_identity.py): complete input-only CPU implementation.
- [run/REPORT.md](run/REPORT.md): generated report.
- [run/receipt.json](run/receipt.json): full distributions, duplicates, correspondence checks, input/source/specification hashes and environment.
- [SMOKE.log](SMOKE.log): passing synthetic checks, including ties, all threshold candidates, precision degeneracy and direct exhaustive-neighbor agreement.
- [run/ssp126_to_historical.csv](run/ssp126_to_historical.csv) and [run/ssp585_to_historical.csv](run/ssp585_to_historical.csv): first/second neighbors and verification diagnostics for all 6,171 queries per scenario.
- [run/ssp126_to_ssp585.csv](run/ssp126_to_ssp585.csv) and [run/ssp585_to_ssp126.csv](run/ssp585_to_ssp126.csv): corresponding cross-scenario diagnostics.

The previous `src/locate_test_sites.py` experiment used seven static forcing channels, not these state profiles. Its saved result was zero exact matches and 5,530 distinct nearest historical rows per SSP. That historical test was reviewed before this distinct experiment.

## Reproduction

The completed run used Python 3.13, NumPy 2.5.4 and threadpoolctl 3.8.0 on the existing Linux research environment. From `/srv/ai-data-250-a/ieee-carbon`:

```bash
.venv/bin/python research/site_identity_20261113/site_identity.py smoke

.venv/bin/python research/site_identity_20261113/site_identity.py run \
  --data-dir data \
  --specification research/site_identity_20261113/SPECIFICATION.md \
  --output-dir research/site_identity_20261113/reproduction
```

The output directory must be new. The script reads exactly `train_y0.npy`, `ssp126_test_y0.npy` and `ssp585_test_y0.npy`; it does not load year-40 arrays, forcing, masks, coordinates or model weights.

The real-data run completed in **8.084945 seconds**, with **334.27 MiB** maximum resident memory and **two OpenBLAS threads**. The enforced limits were 600 elapsed seconds and 4 GiB address space. No GPU package was imported or GPU computation used.

Frozen script SHA-256: `7f3dae785d6cd954da9a90285e446c7bd36d612c336e2a5c8f56da5b621f573d`.

Frozen specification SHA-256: `7327a3093232eab8237a49b99c1ffa2d3743dde9dd24db11bd91ae48487bb8db`.
