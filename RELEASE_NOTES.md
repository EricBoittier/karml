# karml 0.3.0a3

A pre-release with one fix on top of 0.3.0a2. See `CHANGELOG.md` for the full history.

## Fixed
- **metatomic models (PET-MAD and others) no longer run on the CPU without saying so.** With neither `device=` nor
  `KARML_METATOMIC_DEVICE` given, the loader used the CPU even when a GPU was free. It now uses CUDA when torch reports it as
  usable, otherwise the CPU, and prints the choice once (`[metatomic] device: ...`).

## What changes for existing runs
- Commands that relied on the CPU default now use the GPU when one is present: `pet-box-dataset`, `pet-physnet-distill`,
  `pet-interaction-pes`, dimer and internal-coordinate scans, and the metatomic MLpot in CHARMM (not run on the GPU for this release).
- A model that fitted in host memory can stop with CUDA out of memory (PET-MAD M with conservative forces: 8.6 GiB for 1,024
  atoms, more than 16 GiB for 2,000). `KARML_METATOMIC_DEVICE=cpu` restores the old behaviour.

Everything else is as in 0.3.0a2: fast hybrid MD by default, `vesin` as a core dependency, vesin 0.7 supported.

## Licences
karml's own code is MIT (`LICENSE`), except `karml/vpt2/algebra.py`, which is derived from pyVPT2 (BSD-3-Clause; licence text shipped with the
package). pyCHARMM is GPL-3.0-or-later and is not part of the karml wheel or sdist. The CHARMM sources under `setup/` keep their own terms; see
`THIRD_PARTY_NOTICES.md`.

## Citation, models and data
See `CITATION.cff`. No DOI exists for this release.

- Trained models: <https://huggingface.co/EricBoi/mlmm-twobody-models>
- Figures, data and data supplement: <https://github.com/EricBoittier/mlmm-twobody-figures>
