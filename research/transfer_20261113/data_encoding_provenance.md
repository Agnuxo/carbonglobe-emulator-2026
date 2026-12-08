# SSP initial-state encoding: data provenance audit

Inspection date: 2026-11-13 UTC. This inspection read the actual clone files using the clone's existing Python environment. No cache arrays were changed, no models were trained, and no data were downloaded.

## Conclusion

The statistics file and both SSP initial-state caches on the clone are byte-identical to their corresponding Windows copies. The inspected extraction script copies NPY member bytes without numerical preprocessing. Therefore the Windows-to-clone transfer did not introduce the observed initial-state discrepancy.

The historical statistics do not explain the community-published affine coefficients as an ordinary historical z-score or division by the historical global mean. However, the original downloaded scenario NPZ files were not located during this bounded audit, so their embedded NPY payloads were not compared directly with the caches. The complete original-NPZ-to-cache chain remains unverified. This evidence must not be presented as conclusive proof that the organizers introduced the discrepancy.

## Actual statistics file

Clone: `/srv/ai-data-250-a/ieee-carbon/data/data_stats.npz`

Windows: `E:/carbonglobe/data_stats.npz`

Both files have SHA-256 `184d155ed87b3e2a4f9a8b3980f2dd6e3646cb84d84f8221f5fa4374915134d2`.

The archive contains exactly `x_mean`, `x_std`, `y_mean`, and `y_std`. All four arrays are float64. The two input arrays have shape (136,); the two output arrays have shape (7,).

Output order: height, agb, soil, lai, gpp, npp, rh.

| Variable | y_mean | y_std |
|---|---:|---:|
| height | 10.90644536259053 | 10.370706094764643 |
| agb | 3.395674394279066 | 5.240911803357623 |
| soil | 6.242139948557089 | 6.250173511784996 |
| lai | 1.8826917351588512 | 2.172708253548341 |
| gpp | 1.081002577360941 | 1.483502092489242 |
| npp | 0.5233871730399599 | 0.7245950328567522 |
| rh | 0.48900014023500743 | 0.6250753432850354 |

## Numerical comparison

The official historical loader implements `z = (physical - mean) / (std + 1e-10)`. Its coefficients are not the community coefficients:

| Physical-to-stored mapping | Height slope | Height offset | AGB slope | AGB offset |
|---|---:|---:|---:|---:|
| Historical z-score | 0.09642544980569637 | -1.051658899869043 | 0.19080649274430894 | -0.6479167216740442 |
| Division by historical mean | 0.09168890199826547 | 0 | 0.2944923110663293 | 0 |
| Community affine hypothesis | 0.876341 | -0.900947 | 0.876 | -0.401412 |

The community hypothesis is `physical = (stored - offset) / slope`; it operates on the initial state. Final-submission division by the competition means is a separate operation. The two must not be conflated.

The community offsets differ from historical z-score offsets by +0.150711899869043 for height and +0.24650472167404425 for AGB. The supplied historical statistics therefore do not derive or certify these community coefficients.

References: [official historical data loader](https://github.com/zhwang0/carbon-globe/blob/a99036367b76a2a7c738bc0e8530a5e57415c2dc/Informer-Transformer/data/data_loader.py); [community notebook](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060).

## Cache identity

Both cached arrays have shape (6171, 15, 7), dtype float32, and file size 2,591,948 bytes.

| Scenario | SHA-256, equal on Windows and clone |
|---|---|
| SSP126 | `05eed0cd1703ba1ab764e62288d94067c9403b1e58b53b7060ad1af2770229ad` |
| SSP585 | `d36eb73b00816575e0b110747e6eaa41955efd023865109cecf868cd0f6fe790` |

Windows cache paths are `E:/ai-emulation-work/ssp126_test_y0.npy` and `E:/ai-emulation-work/ssp585_test_y0.npy`. Clone paths have the same filenames under `/srv/ai-data-250-a/ieee-carbon/data/`.

For both scenarios, the observed minima are -0.9009469747543335 for height and -0.40141212940216064 for AGB. The maximum height is 29.77055549621582. Matching the two minimum offsets is an observation; it does not validate the decoder slopes.

The companion JSON records all seven per-channel minima and maxima. In particular, the five auxiliary channels must not all be assumed to have zero physical minima merely from their observed minima.

## Preparation code inspected

- `src/unpack_test.py` opens `COMP/test_<scenario>.npz` as a ZIP archive and uses `shutil.copyfileobj` to copy each member into `WORK/<scenario>_<member>`. There is no affine transformation or normalization. Existing files are skipped without validating their contents against the source.
- `src/build_features.py`, in the alternative `build_test()` path, reads `z["test_y0"]` and saves a float32 cast. It writes `test_y0_<scenario>.npy`, a different filename convention from the audited `<scenario>_test_y0.npy` files.
- `src/build_test_features.py` aggregates environmental forcing; it does not modify initial-state caches.
- `src/dataset.py` constructs age, state, and full-profile features from supplied states. It neither decodes SSP inputs nor writes the cache.
- `servidor/preparar_datos.py` extracts previously prepared files from a TAR and checks expected file sizes. It performs no initial-state normalization.
- The inspected clone `src/mission.py` inference path loads the scenario state read-only and passes it directly to `features_for_sites`. It does not apply the community affine decoder.
- The separate `src/transfer_experiment_20261113.py` explicitly implements raw and community-affine inference branches. Its decoder changes a copied in-memory state, not the source cache.

These are observations about the code currently inspected. They are not a historical execution trace proving which commands originally created every file.

## Original NPZ limitation

The archive `E:/ai-emulation-work/ieee-bigdata-cup-2026-ai-emulation-challenge.zip` contains only a public-leaderboard CSV dated 2026-10-30. It is not the competition data archive.

The original `test_ssp126.npz` and `test_ssp585.npz` were not found in the bounded locations inspected. No whole-computer search was performed. Consequently:

- Windows-to-clone byte identity: verified.
- Actual historical statistics and ordinary normalization coefficients: verified.
- Byte-copy behavior of the extraction code: verified.
- Direct equality to the original NPZ member: not verified.
- Organizer-certified SSP encoding: unresolved.
- Correspondence between SSP year-zero states and a historical year-40 record: not established.

See `data_encoding_provenance.json` for machine-readable values and verification flags.


## Follow-up — 2026-11-13 UTC: original NPZ members and fresh preparation verified

This follow-up preserves the historical inspection above and updates its specific original-NPZ-to-cache limitation.

Both scenario archives were located in `D:/PROJECTS/.cognition/concursos-24h/nuevos-20261028/trabajo/ai-emulation/datos/`. An authenticated Kaggle CLI query of the current competition file list reported `public/test_ssp126.npz` and `public/test_ssp585.npz`, each with 1,613,963,852 bytes. Both located files have that exact size. Their measured local SHA-256 values are:

| Archive | Measured SHA-256 |
|---|---|
| test_ssp126.npz | `e892a384be0fca069501d9f3907084e83659e16afabe6106efb8ba5f58bfb6c8` |
| test_ssp585.npz | `6d5e9c1c85bfa872f0e6078c85720f240126c1cdf8a77b9d8e2601e195b35417` |

Every member of both archives was read completely, verifying its ZIP CRC. In both scenarios, the `test_x.npy` and `test_y0.npy` members have exactly the same SHA-256 as the corresponding historical extracted files in `E:/ai-emulation-work/`. The located archives therefore reproduce those extracted cache bytes directly.

The final `prepare_official_data.py` was then executed unchanged against both archives, using a new empty output directory. Its source SHA-256 was `6fa16bf73ff1239fc9b034556c51d127c9271c315d925c2fe29fd9d44655425a`. It completed successfully with NumPy 2.5.4 in 138.72 seconds.

All four regenerated NPY files and the copied submission template are byte-identical to the current clone inputs, as well as to the corresponding Windows inputs. This includes the annual forcing arrays produced by the float32 monthly mean. The initial-state arrays were preserved without an affine transformation.

The newly generated copies were subsequently moved, with all five hashes rechecked, to `E:/ai-emulation-work/official_npz_audit_20261113/prepared/`. The original archives and existing caches were not changed. Research directories retain only the audit script and evidence records; no official input arrays are included in this follow-up's publication.

Evidence:

- [Full NPZ/member/cache audit](../reproducibility_20261113/official_npz_audit_20261113/npz_to_cache_audit.json).
- [Preparer execution manifest](../reproducibility_20261113/official_npz_audit_20261113/preparer_execution_manifest.json).
- [Independent clone cache hashes](../reproducibility_20261113/official_npz_audit_20261113/clone_public_cache_hashes.json).
- [Audit scope and reproduction notes](../reproducibility_20261113/official_npz_audit_20261113/README.md).

The authenticated file-list response supplied names, sizes, and creation dates, but no official remote checksum. The archive SHA-256 values above were measured locally; they are not described as publisher-certified hashes. No fresh archive download was necessary.

This closes the reproducibility link from the located original scenario archives to the actual caches used by the models. It does **not** certify the community decoder, establish the physical meaning of the SSP encoding, or establish correspondence with a historical year-40 record. The observed initial-state values are already present in the located NPZ payloads; extracting and transferring those payloads did not create them.
