# karml 0.3.0a1

A pre-release that adds residues for molecules CGenFF does not have. See `CHANGELOG.md` for the full history.

## Highlights
- `karml make-res --smiles '<SMILES>' --name NAME [--out DIR] [--build]`: writes a CHARMM topology, the bonded parameters CGenFF lacks, a start
  geometry and a report for a molecule given as SMILES. Atom types come from a rule-based typer, charges from a lookup among CGenFF residues, and
  missing parameters are copied from the closest existing ones with a penalty. `--build` builds and minimises the residue through PyCHARMM.
  Needs RDKit (`pip install 'karml[custom-residue]'`).
- `karml make-res --res NAME` reads `KARML_CGENFF_EXTRA_RTF` / `KARML_CGENFF_EXTRA_PRM`, so a residue made this way can be built by name.
- A worked example for LSD: `docs/examples/own-residue-and-pair-potential.md` and `examples/lsd_dimer/`.

## Why this is a pre-release
- The residues are assigned **by analogy** and are not output of the CGenFF program: validate types, charges and the copied parameters against
  the CGenFF program and QM before production use. The command prints this on every run and writes it into `report.json`.
- Re-typing CGenFF's own 940 residues from their connectivity gives 803 exactly, 54 with at least one different atom type and 83 that the rules
  do not cover. Supported elements: H, C, N, O, S, P, F, Cl, Br, I.
- `make-box` and `md-system` were not run with a residue made by `--smiles` for this release.

Everything else is as in 0.2.0.

## Licences
karml's own code is MIT (`LICENSE`), except `karml/vpt2/algebra.py`, which is derived from pyVPT2 (BSD-3-Clause; licence text shipped with the
package). pyCHARMM is GPL-3.0-or-later and is not part of the karml wheel or sdist. The CHARMM sources under `setup/` keep their own terms; see
`THIRD_PARTY_NOTICES.md`.

## Citation, models and data
See `CITATION.cff`. No DOI exists for this release.

- Trained models: <https://huggingface.co/EricBoi/mlmm-twobody-models>
- Figures, data and data supplement: <https://github.com/EricBoittier/mlmm-twobody-figures>
