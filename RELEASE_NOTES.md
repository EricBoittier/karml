# karml 0.3.0a2

A pre-release that makes hybrid ML/MM molecular dynamics fast without extra flags. See `CHANGELOG.md` for the full history.

## Highlights
- **Fast path by default.** `karml md-system --backend jaxmd` uses the molecule-pair MM path for periodic NVT and NVE runs without
  `--jaxmd-molpair-mm`. A run that is not eligible prints the reason and keeps the atom-pair lists. `--no-jaxmd-molpair-mm` opts out;
  `--jaxmd-molpair-mm` makes an ineligible run an error and is still needed for NpT.
- **ML dimers in chunks of 256 rows by default** (`KARML_ML_DENSE_CHUNK=0` restores the single call).
- **`vesin` is a core dependency** (`vesin>=0.6.1`). Without it the MM pair list was built by a pure-Python loop, with nothing in the log.
  That fallback now warns at every system size.
- **vesin 0.7 is supported.** It returns half-list rows with `i > j`; the CPU pair-list builders dropped those pairs. With vesin 0.7 and an
  earlier karml, MM pair lists built on the CPU are incomplete: upgrade, or stay on vesin 0.6.
- JAX-MD runs are no longer left on one CPU core by MPI start-up in `libcharmm`.

Speed of one test system (500 NH3, 2,000 atoms, 128-feature 3-iteration PhysNet, RTX 4060 Ti, NVT, 0.5 fs):

| Setup | ns/day |
|---|---|
| 0.3.0a1 without vesin | 0.04 |
| 0.3.0a1 with vesin (atom-pair lists) | 0.81 |
| 0.3.0a2, molecule-pair path | 1.5 |
| 0.3.0a2, molecule-pair path and chunked dimers (the default) | 3.7 |

## Why this is a pre-release
- The speed numbers are from one system, one model and one card. The chunk size of 256 was not timed on other GPUs or models.
- The default covers NVT and NVE. NpT keeps the atom-pair path unless `--jaxmd-molpair-mm` is given.
- `--ml-dimer-cap-auto` is not a default: its cap is static, and a start whose density rises stops with `SparseDimerCapOverflow`.
- `vesin` 0.7 is used only where the `metatomic` extra is not installed (`metatomic-ase` requires `vesin<0.7`).

Everything else is as in 0.3.0a1.

## Licences
karml's own code is MIT (`LICENSE`), except `karml/vpt2/algebra.py`, which is derived from pyVPT2 (BSD-3-Clause; licence text shipped with the
package). pyCHARMM is GPL-3.0-or-later and is not part of the karml wheel or sdist. The CHARMM sources under `setup/` keep their own terms; see
`THIRD_PARTY_NOTICES.md`.

## Citation, models and data
See `CITATION.cff`. No DOI exists for this release.

- Trained models: <https://huggingface.co/EricBoi/mlmm-twobody-models>
- Figures, data and data supplement: <https://github.com/EricBoittier/mlmm-twobody-figures>
