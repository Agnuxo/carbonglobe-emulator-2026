# PROCEDENCIA / Provenance (clean-room statement)

Author: Francisco Angulo de Lafuente (ORCID 0009-0001-1634-7063), independent researcher.

## English
- All code under `src/`, `tests/`, `servidor/`, `experiments/` and `research/` was written by the author for this project (IEEE BigData Cup 2026, AI Emulation Challenge). No third-party notebook or repository code was copied; community notebooks are credited as *ideas* only in `ATTRIBUTION.md` (Lucas Bruzzone, Robina Mirbahar; both Apache-2.0 notebooks).
- `research/reproducibility_20261113/frozen_numerical_source/` is a byte-identical frozen copy of this project's own `src/common.py`, `dataset.py`, `hrc_onestep.py` and `nn_onestep.py` (author's original code, MIT). It depends on the author's own `holographic-reservoir` library (Apache-2.0, PyPI).
- The official CarbonGlobe benchmark (Wang et al., NeurIPS 2025, CC BY 4.0) and the competition data (non-commercial academic use only) are **not** redistributed; see `README.md` to download them.
- Third-party software (NumPy, pandas, SciPy, PyTorch, LightGBM, Kaggle CLI) keeps its own licences. The LightGBM licence text is included with its provenance record.
- Intentionally **not** published: private runtime payloads (isolated original PyTorch/LightGBM runtime bundles and their transfer records, `private_runtime_*.json`), model/prediction binaries, data caches, systemd unit files and host-specific backup verification records (they only reference private machine paths). Files that mention them keep working as documentation; reproduction instructions in `README.md` do not need them.
- No credentials, tokens or personal data are included (grep-audited before publication).

## Español
Todo el código es original del autor (escrito desde cero, sin copiar código de terceros); las ideas de la comunidad se acreditan en `ATTRIBUTION.md`. Los datos oficiales y de la competición no se redistribuyen. No se publican los paquetes de entorno privados, binarios, cachés de datos ni ficheros específicos de las máquinas del autor.
