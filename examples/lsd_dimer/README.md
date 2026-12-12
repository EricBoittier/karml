# LSD: own residue, dimer, reference data

Input files and scripts for the documentation page
`docs/examples/own-residue-and-pair-potential.md`. Run the commands from this directory.

Neutral (5R,8R)-LSD, C20H25N3O, 49 atoms, from
`CCN(CC)C(=O)[C@H]1CN([C@@H]2CC3=CNC4=CC=CC(=C34)C2=C1)C`.

**The residue is not CGenFF program output.** Atom types and charges were assigned by hand from
CGenFF model compounds (EIND, DMPR, TMAM, STYR, CHXE); 2 bonds, 13 angles and 39 dihedrals that
`par_all36_cgenff.prm` does not have were copied from similar atom types (each line names its
source and a penalty; highest 18). The torsions around the tertiary amine and the ring alkene are
the least certain. Compare with the CGenFF server and with QM scans before production use.
The SMILES is the neutral amine; in water at pH 7 most LSD is protonated (pKa near 7.8), and
that form needs NG3P1 types and other charges.

| File | Content | Status |
|---|---|---|
| `lsd.str` | topology (RESI LSD) and the 74 bonded parameter lines CGenFF lacks (2 bond, 13 angle and 39 dihedral parameters; a dihedral can have several multiplicity lines), as one CHARMM stream file | prototype output |
| `lsd.rtf` | topology only | prototype output |
| `lsd_append.rtf`, `lsd_append.prm` | the two halves of `lsd.str`, as read with `append` | prototype output |
| `lsd.pdb`, `lsd.xyz` | starting geometry (RDKit ETKDG + MMFF94) | prototype output |
| `lsd.psf`, `lsd_min.pdb`, `lsd_min.xyz` | built and minimised with CGenFF in CHARMM | prototype output |
| `build_lsd.py`, `analogy_params.py`, `check_charmm.py` | how the files above were made | run when the prototype was made; need RDKit and pyCHARMM |
| `dimer/build_dimer.py` | stacked antiparallel dimer, CGenFF minimisation | run when the prototype was made; needs pyCHARMM |
| `dimer/lsd_dimer.{xyz,pdb,psf}`, `dimer/mono1.xyz`, `dimer/mono2.xyz` | the dimer and its two monomers at the dimer geometry | prototype output |
| `qm/monomer/job.inp`, `qm/monomer/job.engrad`, `qm/lsd_orca.extxyz` | ORCA PBE0-D3BJ/def2-SVP energy and gradient of the monomer | real ORCA 7.0.0 output |
| `qm/dimer/job.inp`, `qm/dimer/job.engrad`, `qm/lsd_dimer_orca.extxyz` | ORCA energy and gradient of the dimer, same level, on CPU (the GPU gradient failed) | real ORCA 7.0.0 output |
| `qm/mono1/job.inp`, `qm/mono2/job.inp` | ORCA inputs of the two monomers at the dimer geometry (energy only: −1014.811559915 and −1014.811225974 Eh) | inputs; energies quoted from the runs |
| `env.sh` | sets `KARML_CGENFF_EXTRA_RTF` and `KARML_CGENFF_EXTRA_PRM` | |
| `merge_rtf.py` | stock CGenFF topology + RESI LSD in one file, for `karml prepare-mm-dataset --rtf-path` | runnable, tested |
| `make_dimers.py` | rigid dimer poses in the training-npz layout, with ORCA inputs | runnable, tested |
| `collect_orca.py` | ORCA `.engrad` files to a training npz (eV, eV/Å, forces) | runnable, tested on `qm/monomer/job.engrad` and `qm/dimer/job.engrad` |
| `train_lsd_pair.yaml` | `karml physnet-train` config | template, not run |

How the prototype files were made (paths to the CGenFF files of your karml checkout):

```bash
TOP=../../karml/data/charmm/top_all36_cgenff.rtf
PAR=../../karml/data/charmm/par_all36_cgenff.prm
python analogy_params.py $PAR .       # calls build_lsd.py; writes lsd.rtf, lsd.pdb, lsd.xyz, lsd.str
python check_charmm.py $TOP $PAR .    # writes lsd_append.rtf/.prm, lsd.psf, lsd_min.pdb, lsd_min.crd
python dimer/build_dimer.py $TOP $PAR .
```

`build_dimer.py` reads `lsd_min.xyz`. No script here writes that file: it is `lsd_min.pdb`
converted to xyz, and it is included.

`qm/dimer/job.inp` starts from the orbitals of an earlier run (`MORead`, `%moinp "start.gbw"`);
that file is not included. Remove both to run it from scratch.

CHARMM check of the residue: 52 bonds, 96 angles, 142 dihedrals, 1 improper, total charge 0;
energy 85.5 to 76.6 kcal/mol on minimisation; RMSD to the MMFF geometry 0.21 Å; chirality kept.
