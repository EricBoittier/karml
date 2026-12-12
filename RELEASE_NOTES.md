# karml 0.2.0

This release adds the code that trained and analysed the final RI-MP2 models for liquid dichloromethane and acetone. See `CHANGELOG.md` for the full history.

## Highlights
- Step-based PhysNet training with a fixed cosine learning-rate schedule (`karml physnet-train`, `max_steps`), rotation augmentation and
  rotated validation. The training and evaluation scripts are in `examples/mp2_acodcm/`.
- `karml vpt2`: harmonic and VPT2 anharmonic frequencies from exact derivatives of a karml potential.
- `karml sample bond-scan` and `karml sample pimd-beads`: scans and ring-polymer sampling that look for false wells and other holes in a trained potential.
- `--ml-pair-criterion dmin` (opt-in): skips ML dimers that lie outside the model cutoff.

Defaults of the v0.1.0 simulation engines are unchanged.

## Not in this release
- The i-PI client used for path-integral simulations (PR #11), the learned-charges work and the Ewald-tail variants.
- The analytic lattice virial in the CHARMM CPT path stays experimental and not validated (`KARML_CHARMM_LATTICE_VIRIAL=1`).

## Licences
karml's own code is MIT (`LICENSE`), except `karml/vpt2/algebra.py`, which is derived from pyVPT2 (BSD-3-Clause; licence text shipped with the
package). pyCHARMM is GPL-3.0-or-later and is not part of the karml wheel or sdist. The CHARMM sources under `setup/` keep their own terms; see
`THIRD_PARTY_NOTICES.md`.

## Citation, models and data
See `CITATION.cff`. No DOI exists for this release.

- Trained models: <https://huggingface.co/EricBoi/mlmm-twobody-models>
- Figures, data and data supplement: <https://github.com/EricBoittier/mlmm-twobody-figures>
