# Worked example: your own residue and a pair potential for it (LSD)

karml builds a machine-learned potential for monomers and dimers (a PhysNet trained on
energies and forces) and leaves the rest to CHARMM/CGenFF. Every stock workflow starts from a
residue name that CGenFF already has. This page follows one molecule that CGenFF does not
have, LSD (lysergic acid diethylamide, C20H25N3O, 49 atoms), through the four steps:

1. make a residue,
2. make dimers and label them,
3. train the pair potential,
4. register residue and model so the simulation commands find them.

The input files and scripts are in
[`examples/lsd_dimer/`](https://github.com/EricBoittier/karml/tree/main/examples/lsd_dimer).
Commands are run from that directory unless a line says otherwise.

## What is verified

Read this before you rely on any step.

| Status | What |
|---|---|
| **Run for this page** | `--help` of `make-res`, `make-box`, `sample bond-scan`, `sample pimd-beads`, `prepare-mm-dataset`, `dimer-scan`, `tune-mm-nonbonded label` and `fit`, `md-system --help-all`, `normal-mode-sample`, `physnet-evaluate`, `env`. `karml sample bond-scan` on the LSD dimer without a model. The scripts `merge_rtf.py`, `make_dimers.py`, `collect_orca.py`. The residue lookup with `KARML_CGENFF_EXTRA_RTF` set. The CGenFF assignment of the LSD dimer (`karml.data.cgenff_dataset.assign_frame_cgenff`). |
| **Real output of a hand-made prototype** | The residue files, the CHARMM build and minimisation of monomer and dimer, the ORCA energies and gradients of monomer and dimer. These were produced before this page with the scripts in `examples/lsd_dimer/` and are quoted, not re-run. |
| **Read from the code, not run** | `karml physnet-train` (its `--help` imports JAX, which the Python used to write this page did not have; flags are from `build_parser` in `karml/cli/make/make_training.py`). Everything in step 4 that touches CHARMM or MD. No training and no MD were run for this page. |
| **Run after this page was written** | `karml make-res --smiles ... --name LSD` (step 1): the residue files, with the atom types compared one by one with the hand-made prototype (all 49 agree). `--build` was run for LSD, ethanol and caffeine. |

The DFT numbers in step 2 are single points at one CGenFF-minimised dimer geometry, in a
small basis and without counterpoise correction. They show that the workflow runs and how far
CGenFF and DFT are apart for this contact; they are not a benchmark.

## 1. Make your own residue

`karml make-res --smiles` needs RDKit (`pip install 'karml[custom-residue]'`); `--build` needs
PyCHARMM as `make-res --res` does.

```bash
karml make-res \
  --smiles 'CCN(CC)C(=O)[C@H]1CN([C@@H]2CC3=CNC4=CC=CC(=C34)C2=C1)C' \
  --name LSD --out lsd --build
```

Files written:

| File | Content |
|---|---|
| `lsd/lsd.rtf` | topology: `RESI LSD`, atom names, CGenFF atom types, charges, bonds, impropers |
| `lsd/lsd.prm` | bonded parameters that `par_all36_cgenff.prm` lacks, filled by analogy |
| `lsd/lsd.str` | both of the above as one CHARMM stream file |
| `lsd/lsd.pdb`, `lsd/lsd.xyz` | starting geometry |
| `lsd/report.json` | atom types, charges, where each came from, and every parameter filled by analogy with its penalty |
| `lsd/lsd.psf`, `lsd/lsd_min.pdb` | with `--build`: built and minimised through pyCHARMM |

The command ends by printing the two `export KARML_CGENFF_EXTRA_RTF=...` / `KARML_CGENFF_EXTRA_PRM=...`
lines that make the residue known to `make-box` and `md-system` (step 4).

The numbers below are those of the hand-made prototype in `examples/lsd_dimer/`. `make-res --smiles`
gives the same 49 atoms with the same atom type on every atom, the same counts of bonds, angles,
dihedrals and impropers, and the same 2 bonds, 13 angles and 39 dihedrals missing from CGenFF. It
differs in two ways: the charges come from a lookup among CGenFF residues, not from the hand
assignment (26 of the 49 differ, by up to about 0.1 e), and its penalties are karml's own scale, described in `report.json`
(highest 12, where the prototype's is 18; 81 copied parameter lines, where the prototype has 74).
For LSD the looked-up charges sum to +0.40 before they are shifted to a total of 0, which the
command reports as a large correction: treat these charges as a rough guess. With `--build` the
CHARMM energy is 89.2 kcal/mol at the start geometry and 80.7 kcal/mol after minimisation.

- 49 atoms, 21 CGenFF atom types, total charge 0;
- 52 bonds, 96 angles, 142 dihedrals, 1 improper;
- CGenFF has no parameter for 2 bonds, 13 angles and 39 dihedrals of this molecule. They are
  copied from similar atom types (74 lines in `lsd_append.prm`; a dihedral can have several
  multiplicity lines). Each line names its source and a penalty; the highest is 18.
- CHARMM energy 85.5 kcal/mol at the start geometry, 76.6 kcal/mol after minimisation.

The first lines of the topology and of the parameters:

```text
RESI LSD           0.00 ! C20H25N3O, (5R,8R)-LSD, types by analogy to EIND, DMPR, TMAM, STYR, CHXE
GROUP
ATOM C1   CG331    -0.27 ! ethyl CH3 (DMPR C4)
ATOM C2   CG321     0.00 ! N-CH2 of amide (DMPR C2 methyl -0.09, +0.09 for H->C)
ATOM N1   NG2S0    -0.35 ! N,N-disubstituted amide N (DMPR N)
```

```text
BONDS
CG2DC1  CG311   365.00 1.5020                ! LSD, from CG2DC1 CG321, penalty 3
CG311   NG301   200.00 1.4500                ! LSD, from CG321 NG301, penalty 3
```

### This is not CGenFF program output

Atom types and charges are assigned by analogy with CGenFF model compounds (EIND, DMPR, TMAM,
STYR, CHXE for LSD). The CGenFF program does its own typing, charge increments and
parameter analogy, and its result can differ. Before production use:

- compare types, charges and penalties with the CGenFF server output for the same molecule;
- scan the torsions around the tertiary amine and around the ring alkene with QM and compare
  with the force field. These carry the highest penalties and are the least certain;
- check the charges against a QM dipole or electrostatic potential.

The SMILES above is the **neutral** amine. The amine of LSD has a pKa near 7.8, so in water at
pH 7 most of it is protonated. The protonated form is a different residue: other atom types
(NG3P1), other charges, net charge +1.

## 2. Make dimers and label them

### One dimer, by hand

`dimer/build_dimer.py` puts a second LSD antiparallel on top of the indole ring, 3.7 Å along
the ring normal, and minimises the pair with CGenFF in CHARMM. Its output is in
`examples/lsd_dimer/dimer/`: `lsd_dimer.xyz`, `.pdb`, `.psf`, and `mono1.xyz`, `mono2.xyz`
(the two molecules at the dimer geometry).

Two CGenFF numbers for this geometry, which are not the same quantity:

| Quantity | Value | Source |
|---|---|---|
| E(dimer) − 2 E(relaxed monomer), CHARMM | 137.2 − 2 × 76.6 = **−16.0 kcal/mol** | prototype CHARMM run; includes the deformation of the monomers |
| Lennard-Jones + Coulomb between the two molecules, no cutoff | **−17.7 kcal/mol** (−0.769 eV) | `assign_frame_cgenff` on `dimer/lsd_dimer.xyz`, run for this page |

### Reference level and cost

The monomer was labelled with ORCA 7.0.0, PBE0-D3BJ/def2-SVP with RI-JK, on a GPU
(`qm/monomer/job.inp`):

```text
! PBE0 D3BJ def2-SVP RI-JK def2/JK TightSCF EnGrad
%pal nprocs 4 end
%method
  UseGPU true
end
* xyz 0 1
```

Energy and gradient of the 49-atom monomer took 2 minutes with 4 MPI processes. The result,
in training units, is `qm/lsd_orca.extxyz`:

```text
49
Properties=species:S:1:pos:R:3:forces:R:3 energy=-27614.467427 method="PBE0-D3BJ/def2-SVP RI-JK, ORCA 7.0.0 GPU" units="eV, eV/A"
```

That is −1014.812969 Eh. The geometry is the CGenFF minimum, not a DFT minimum: the largest
force component is 1.57 eV/Å.

The dimer and its two monomers at the dimer geometry, same level (`qm/dimer/job.inp`,
`qm/mono1/job.inp`, `qm/mono2/job.inp`; dimer result in `qm/lsd_dimer_orca.extxyz`):

| Calculation | Energy (Eh) |
|---|---|
| dimer, 98 atoms | −2029.660558103 |
| monomer 1 at the dimer geometry | −1014.811559915 |
| monomer 2 at the dimer geometry | −1014.811225974 |
| monomer at its CGenFF minimum (above) | −1014.812969348 |

| Quantity | PBE0-D3BJ/def2-SVP | CGenFF |
|---|---|---|
| E(dimer) − E(mono1) − E(mono2), rigid monomers | **−23.7 kcal/mol** | −17.7 kcal/mol (LJ + Coulomb between the molecules) |
| E(dimer) − 2 E(monomer at its CGenFF minimum) | −21.7 kcal/mol | −16.0 kcal/mol |

In DFT each monomer is 0.9 and 1.1 kcal/mol above the monomer at the CGenFF minimum; that
is the difference between the two rows. DFT binds this stacked dimer about 6 kcal/mol more
strongly than CGenFF with analogy charges. Part of that is basis-set superposition error:
def2-SVP without counterpoise correction overbinds a contact of this size, so the true gap
at this functional is smaller. The comparison is one geometry, and that geometry is CGenFF's
minimum, not the DFT one.

The dimer gradient failed three times on the GPU (error in the RI-JK gradient step after a
converged SCF, with 8, 2 and 1 MPI processes). It ran on 12 CPU cores in 3 minutes 15
seconds, starting from the converged orbitals (`MORead`). The monomer jobs at the dimer
geometry are energy-only.

def2-SVP is a level for trying the workflow. Choose the level you want the liquid to have
before you label thousands of dimers; the acetone and dichloromethane models in
[the RI-MP2 tutorial](../tutorials/mp2-acetone-dcm.md) use RI-MP2/def2-TZVP.

### Many dimers

A pair potential needs monomers away from their minimum, and dimers over the distances and
orientations the liquid visits, built from such monomers.

karml's stock route to such a set starts from a trajectory of the liquid and a teacher model:
`karml pet-physnet-distill` cuts monomers and close dimers out of periodic frames (README,
Q2). For a new residue there is no trajectory yet, and **no karml command builds dimer
configurations from a monomer geometry alone** (see [Gaps](#gaps-for-a-custom-residue)).
`make_dimers.py` in the example folder is a minimal stand-in. It places a randomly rotated
rigid copy so that the closest intermolecular atom pair is at a distance drawn from a range:

```bash
python make_dimers.py lsd_min.xyz --n 200 --seed 0 --out dimers --orca \
  --orca-keywords '! PBE0 D3BJ def2-SVP RI-JK def2/JK TightSCF EnGrad'
```

Output of the same command with `--n 20`:

```text
wrote dimers/dimers.npz: 1 monomer + 20 dimers, pad 98, closest contact 1.85-4.91 A, COM distance 6.8-15.7 A
wrote 21 ORCA inputs to dimers/orca (charge 0, multiplicity 1)
```

The inputs are written by `karml.generate.sample.label_io.write_orca_inputs`, the function
behind `karml sample ... --orca`. Its template has `%pal`, `%maxcore` and an `%scf` block;
it does not write `%method UseGPU true` (add it yourself for a GPU build of ORCA) and it
always writes charge 0 and multiplicity 1.

All monomers in this set have the same internal geometry. For the intramolecular part add
distorted monomers, for example with `karml normal-mode-sample` (README, Q2; it needs a
Hessian or a calculator), and build dimers from those.

### Scans of bonds and contacts

`karml sample bond-scan` builds a 1-D scan of every symmetry-unique bond and, for a dimer,
of the closest contact of every element pair. Without `--checkpoint` it only writes the
geometries:

```bash
karml sample bond-scan --geometry dimer/lsd_dimer.xyz --out holescan/lsd_dimer \
  --no-grids --no-angles --pad 98
```

```text
113 scans (10929 points), 0 model(s)
{
 "report": "holescan/lsd_dimer/report.json",
 "scans_npz": "holescan/lsd_dimer/scans.npz",
 "n_scan_points": 10929,
 "n_flagged": 0
}
```

Of the 10929 points, 879 are on 9 contact scans (`contact:O6..O55`, `contact:O6..H90`, ...);
the rest are bond stretches. `scans.npz` has `R`, `Z`, `N`, NaN-filled `E` and `F`, and
`scan_id`, `scan_coord`.

The labelling flags of `bond-scan` and `pimd-beads` are `--orca`, `--orca-keywords`,
`--orca-nprocs`, `--orca-maxcore` and `--pad`. With `bond-scan`, ORCA inputs are written
only for points that a model flags as defective, so a run without `--checkpoint` writes
none. Once you have a model (step 3):

```bash
karml sample bond-scan --geometry dimer/lsd_dimer.xyz \
  --checkpoint runs/lsd_pair/lsd_pair_best.json \
  --train-npz data/splits/energies_forces_dipoles_train.npz \
  --out holescan/lsd_pair --no-grids --pad 98 --plot \
  --orca --orca-keywords '! PBE0 D3BJ def2-SVP RI-JK def2/JK TightSCF EnGrad' --orca-nprocs 4
```

This writes `flagged.npz` and `orca/flagged_<row>.inp` for the defect regions. Label them and
add them to the next training round ([Hole scans](../hole-scans.md)).

### From ORCA output to a training file

The trainer reads an NPZ with these keys
([Training NPZ contract](../training-npz-contract.md)):

| Key | Shape | Unit | Note |
|---|---|---|---|
| `R` | (n, pad, 3) | Å | padding rows are zero |
| `Z` | (n, pad) | – | atomic numbers, 0 = padding |
| `N` | (n,) | – | real atoms per row: 49 (monomer) or 98 (dimer) |
| `E` | (n,) | eV | one energy definition for all rows, see below |
| `F` | (n, pad, 3) | eV/Å | force, −dE/dR; ORCA writes the gradient |
| `W` | (n,) | – | optional per-row loss weight |

`pad` is 98 for LSD; `physnet-train` takes the atom count from `R.shape[1]`.

Energy zero: monomers and dimers go into one file with `E = E_total − n_mol · E_ref`, where
`E_ref` is the total energy of the relaxed monomer at the labelling level and `n_mol` is 1 or
2 ([RI-MP2 tutorial, section 2.3](../tutorials/mp2-acetone-dcm.md)). Then a monomer row is a
deformation energy and a dimer row is two deformation energies plus the interaction.

karml has no command that reads ORCA `.engrad` files into this layout
(`scripts/collect_orca_array.py` is tied to its own Slurm array and to inputs that already
carry CGenFF fields). `collect_orca.py` in the example folder does it:

```bash
python collect_orca.py dimers/dimers.npz dimers/orca \
  --e-ref-hartree -1014.812969347754 --atoms-per-monomer 49 --out data/lsd_labelled.npz
```

The value of `--e-ref-hartree` above is the monomer at the CGenFF geometry; replace it with
the energy of a DFT-optimised monomer. The script was checked on `qm/monomer/job.engrad` and
`qm/dimer/job.engrad`: it reproduces the energies of the two extxyz files (−27614.467427 and
−55229.876896 eV) and their forces to 5 × 10⁻⁷ eV/Å. With the `E_ref` above the dimer row
gets `E` = −0.942 eV (−21.7 kcal/mol). Rows without a complete `.engrad` stop the script
unless `--allow-missing` is given.

Split into training and validation files without converting units again:

```bash
karml fix-and-split --efd data/lsd_labelled.npz -o data/splits --preserve-units
```

`--preserve-units` keeps eV and eV/Å ([Training NPZ contract](../training-npz-contract.md)).
The split files are named `energies_forces_dipoles_train.npz`, `..._valid.npz` and
`..._test.npz` (README, Q8); the config in step 3 points at them. `fix-and-split` was not run
on LSD data for this page.

## 3. Train the pair potential

`karml physnet-train` trains one PhysNet on the monomer and dimer rows together. The
config `train_lsd_pair.yaml` copies model and schedule from the repository's acetone recipe,
[`examples/mp2_acodcm/configs/aco_mp2_f32l1t2_scratch.yaml`](https://github.com/EricBoittier/karml/blob/main/examples/mp2_acodcm/configs/aco_mp2_f32l1t2_scratch.yaml):
32 features, `max_degree` 1, 2 iterations, 16 basis functions, cutoff 6 Å, ZBL repulsion,
600 000 optimiser steps with warm-up and cosine decay, EMA 0.999, best model chosen by
validation force MAE. Only the paths, the tag, `max_atomic_number: 8` and the batch size
differ. Nothing in it has been tuned for a 49-atom molecule, and it has not been run.

```bash
karml physnet-train --config train_lsd_pair.yaml
```

The run writes `runs/lsd_pair/lsd_pair_best.json`, the portable checkpoint that the
simulation commands load. The general config with all common keys is
[`karml/cli/misc/physnet_train.example.yaml`](https://github.com/EricBoittier/karml/blob/main/karml/cli/misc/physnet_train.example.yaml).

What to look at before you use the model:

1. **Force MAE on held-out rows**, in kcal/mol/Å (the `conversion` block of the config makes
   the log print these units).

    ```bash
    karml physnet-evaluate --checkpoint runs/lsd_pair/lsd_pair_best.json \
      --data data/splits/energies_forces_dipoles_valid.npz -o runs/lsd_pair/eval
    ```

2. **Interaction energies of dimers**, E(AB) − E(A) − E(B) with all three from the model,
   against the same difference of the labels. Look at close contacts separately from distant
   pairs; `examples/mp2_acodcm/scripts/eval_run.py` does this by distance band for acetone.
3. **A rigid dimer scan.** `karml dimer-scan` accepts a residue name that is registered
   (step 4) and has a geometry in `pdb/lsd.pdb` or `xyz/lsd.xyz` of the working directory.
   For a residue outside its built-in pairs it moves the two centroids apart along z with no
   chosen orientation, so for a molecule of this size the short distances have overlapping
   atoms.

    ```bash
    mkdir -p xyz && cp lsd_min.xyz xyz/lsd.xyz
    karml dimer-scan LSD --calculator physnet --checkpoint runs/lsd_pair/lsd_pair_best.json \
      --distance 4.0:14.0:0.25 --energy-definition interaction --output scans/lsd_lsd
    ```

4. **Holes.** The `bond-scan` command with `--checkpoint` from step 2: no curve should be
   flagged. For hot or path-integral MD also run `karml sample pimd-beads`.

## 4. Register the residue and the model

### The residue

karml reads extra topologies and parameters from two environment variables. Each takes one
or more paths separated by `:` or `,`:

```bash
export KARML_CGENFF_EXTRA_RTF=$PWD/lsd/LSD.rtf
export KARML_CGENFF_EXTRA_PRM=$PWD/lsd/LSD.prm
```

With the prototype files, `. ./env.sh` sets them to `lsd_append.rtf` and `lsd_append.prm`.
The stream file `LSD.str` is not read by any karml command; use the separate RTF and PRM.

What the variables do:

- `require_cgenff_residue_name` (`karml/interfaces/pycharmmInterface/cgenff_residues.py`)
  accepts `LSD` in `--composition` of `md-system` and in `--solvent` of `make-box`. Checked
  for this page:

    ```bash
    python -c "from karml.interfaces.pycharmmInterface.cgenff_residues import require_cgenff_residue_name as f; print(f('LSD'))"
    ```

    ```text
    LSD
    ```

- `read_cgenff_toppar` (`karml/interfaces/pycharmmInterface/nbonds_config.py`) reads the
  stock CGenFF files, then each extra RTF and PRM with `append`. `md-system` and `make-box`
  load the force field through this function.

### The model

Pass the portable JSON with `--checkpoint`, or as `checkpoint:` in an `md-system` YAML.
Commands that have a default model look at `KARML_CKPT`:

```bash
export KARML_CKPT=$PWD/runs/lsd_pair/lsd_pair_best.json
karml env
```

`karml env` prints the resolved checkpoint and the CHARMM paths. It does not list the extra
RTF and PRM files.

### A first simulation: the dimer in vacuum

Not run for this page. The prototype LSD topology has no internal-coordinate (IC) table, and
`md-system` builds the coordinates of `--composition LSD:2` from that table, so that form is
expected to fail. Start from the dimer PDB instead; `--from-pdb` reads the residue sequence
from the PDB and uses a PSF of the same name next to it (`dimer/lsd_dimer.psf`):

```bash
. ./env.sh
karml md-system --setup free_nvt --backend pycharmm --ml-potential-mode physnet \
  --checkpoint runs/lsd_pair/lsd_pair_best.json \
  --from-pdb dimer/lsd_dimer.pdb \
  --mm-switch-on 16.0 \
  --temperature 300 --dt-fs 0.25 --ps 1 --output-dir runs/lsd_dimer_nvt
```

`--mm-switch-on` is not optional here. The ML pair term is switched off by the distance
between the two centres of mass: fully on below `mm_switch_on` − `ml_switch_width`, zero at
`mm_switch_on`. The defaults are 6 Å and 1.5 Å. The centres of the stacked dimer are 5.9 Å
apart, so with the defaults the pair model would contribute almost nothing and CGenFF would
carry the interaction. 16 Å covers the contact poses of step 2 (centres up to 15.7 Å apart);
the model must have been trained on dimers out to the distance you choose.

For a periodic box the route is the one of the
[liquid box workflow](../liquid-box-workflow.md): a prepared PSF and CRD passed with
`--from-psf`, `--from-crd` and `--skip-cluster-build`, as in section 7 of the RI-MP2
tutorial. The YAML fragments under `karml/cli/run/presets/` (time step, heating,
fly-off guards) do not depend on the residue; `composition`, `checkpoint`, `from_psf`,
`from_crd` and `box_size` are the keys you set
([md-system YAML configs](../md-system-configs.md)).

### Hybrid ML/MM training data (only for `--hybrid-mm`)

`karml physnet-train --hybrid-mm` needs CGenFF types and charges per atom in the NPZ.
`karml prepare-mm-dataset` adds them, but it reads one topology file and ignores the two
environment variables. Give it the stock topology with `RESI LSD` appended:

```bash
python merge_rtf.py lsd.rtf lsd_merged.rtf
karml prepare-mm-dataset -i data/lsd_labelled.npz -o data/lsd_labelled_mm.npz \
  --rtf-path lsd_merged.rtf
```

```text
wrote lsd_merged.rtf: stock CGenFF + LSD
```

The merge and the assignment function behind the command were run for this page: with
`lsd_merged.rtf` both molecules of `dimer/lsd_dimer.xyz` are matched to `LSD`. The command
itself was not run. It keeps only frames with exactly two molecules, so monomer rows are
dropped from its output. LSD uses only atom types that stock CGenFF has, so the stock
`--prm-path` is enough for the Lennard-Jones table.

## Gaps for a custom residue

Line numbers refer to this branch when the page was written.

**Building the residue and coordinates**

- `karml make-res --res LSD` does not see the extra files. `generate_residue`
  (`karml/interfaces/pycharmmInterface/setupRes.py:95`) reads only the stock RTF and PRM
  (lines 108-109) instead of calling `read_cgenff_toppar`. `--list-residues`
  (`show_cgenff_residue_list`, `cgenff_residues.py:220`) lists only the stock file. The
  README (Q1) says otherwise.
- Any path that builds a residue from its name needs an IC table, which the prototype
  `lsd.rtf` does not have (check whether your `LSD.rtf` has `IC` lines): `_generate_residue_with_make_res_recipe` and the cluster builders in
  `karml/cli/run/md_pbc_suite/composition.py` (lines 113-135, 380, 422) call `ic.build()`.
  So `--composition LSD:N` is expected to fail when coordinates are built (not run). Use
  `--from-pdb`, or `--from-psf` with `--from-crd`. A PDB token in the composition
  (`lsd_min.pdb:N`, placed by Packmol) passes the name check, but the PSF build for it also
  goes through `ic.build()` (line 422); whether that works without an IC table was not checked.
- `load_residue_monomer_atoms` (`karml/analysis/residue_geometry.py:134`) finds a custom
  residue only as `pdb/<name>.pdb` or `xyz/<name>.xyz` in the working directory. Otherwise
  it falls back to `make-res` (line 251), which fails as above. This affects `dimer-scan`
  and the solvent of `make-box`.
- A path in `KARML_CGENFF_EXTRA_RTF` that does not exist is dropped without a message
  (`cgenff_residues.py:72`). The error you then see is "Unknown CGenFF residue".

**Generating and labelling dimers**

- No command generates dimer configurations of a new residue. `karml sample` has
  `bond-scan` (scans around one given geometry) and `pimd-beads` (needs a model or i-PI
  bead files); `pet-physnet-distill` needs a trajectory and a teacher model.
- `karml sample bond-scan --orca` writes ORCA inputs only for flagged points
  (`karml/generate/sample/bond_scans.py:835-844`). Without `--checkpoint` nothing is
  flagged and no input is written, although `docs/hole-scans.md` says it would be.
- `write_orca_inputs` (`karml/generate/sample/label_io.py:56-68`) always writes charge 0
  and multiplicity 1; `render_orca_input` has `charge` and `mult` arguments but they are not
  passed on and no CLI flag sets them. The protonated form of LSD cannot be labelled
  through `--orca` as it is.
- No command collects ORCA results into a training NPZ. `scripts/make_orca_array.py`
  needs a `res_name` key in its input (line 142) and `scripts/collect_orca_array.py` needs
  inputs that already have CGenFF fields (line 92).

**Hybrid ML/MM**

- `karml prepare-mm-dataset` calls `load_reference(prm_path, rtf_path)`
  (`karml/cli/misc/prepare_mm_dataset.py:56` and `:92`). It does not read
  `KARML_CGENFF_EXTRA_RTF` and has no flag for the `extra_toppar` argument of
  `load_reference`. Passing `LSD.str` as `extra_toppar` from Python fails, because a stream
  file without a `NONBONDED` section raises in `load_cgenff_nonbonded_table`
  (`karml/data/cgenff_dataset.py:138`). Hence `merge_rtf.py`.
- Charges in the JAX MM term. When the ML potential is registered in CHARMM, the PSF
  charges of ML atoms are set to zero (`_zero_ml_atom_charges`,
  `karml/interfaces/pycharmmInterface/mlpot/charmm_energy_policy.py:305`).
  `_get_actual_psf_charges` (`karml/interfaces/pycharmmInterface/mm_energy_forces.py:1298`)
  restores zeroed charges by residue and atom name from the stock RTF only (line 1319). For
  a residue that is only in an extra RTF nothing is restored. If the MM term is built after
  the charges are zeroed, the Coulomb interaction between LSD molecules is zero with no
  warning. This was read from the code, not observed in a run; check the charges that the
  MM term reports before trusting a hybrid run.
- Lennard-Jones parameters of the JAX MM term are read by atom type from the stock PRM
  (`mm_energy_forces.py:2088-2094`). LSD is fine, since all 21 types are stock types. A
  residue with a new atom type gets ε = 0 and Rmin = 0 for it unless the fill from CHARMM
  (`lj_all_types`) is on.
- The JAX bonded term takes extra parameters through `_resolve_extra_prm_files`
  (`karml/cli/run/md_system_unified.py:815`). It treats `KARML_CGENFF_EXTRA_PRM` as one
  path, while `cgenff_residues.py` splits it on `:` and `,`; with two files in the variable
  this function finds none. There is no `md-system` flag for extra RTF or PRM files.
- With several MPI ranks the CHARMM bootstrap writes a minimal RTF from the PSF, and with
  one rank it reads the stock RTF (`_resolve_bootstrap_rtf`,
  `karml/interfaces/pycharmmInterface/charmm_mpi.py:1571`). Whether the analogy
  parameters reach every rank was not checked.

**Physics of the handoff**

- The switch between the ML pair term and MM acts on the distance between molecular
  centres of mass (`--mm-switch-on`, default 6 Å; `--ml-switch-width`, default 1.5 Å). That
  suits molecules of a few atoms. LSD is more than 10 Å long: in the 20 poses of step 2, pairs
  in atomic contact (closest atoms 1.9 to 4.9 Å apart) have centres 6.8 to 15.7 Å apart, and
  even the stacked dimer is at 5.9 Å. With the defaults nearly all contact pairs would be
  handled by MM alone. Choose `mm_switch_on` from
  the centre distances of contact pairs in your own data, and sample dimers out to that
  distance.
- The help of `md-system --composition` says names are validated against
  `top_all36_cgenff.rtf`; the validation also accepts residues from the extra RTF files.

## What can go wrong

- **Wrong residue, right files.** The topology is for neutral LSD. Using it for a solution
  at pH 7 simulates the minor form.
- **Trusting analogy parameters.** A penalty of 18 on a ring torsion means the minimised
  geometry and the conformer energies may be off. The ML model replaces the intramolecular
  energy only where the hybrid setup says so; CGenFF bonded terms are still used when
  building and minimising.
- **Gradient taken for a force.** ORCA `.engrad` holds dE/dR in Eh/bohr. The trainer needs
  −dE/dR in eV/Å. `collect_orca.py` converts; a hand-made converter must too.
- **Mixed energy definitions.** Total energies of monomers (about −27 614 eV) and dimers
  (about −55 229 eV) in one `E` array without the `n_mol · E_ref` shift make the model spend
  its capacity on the offset.
- **GPU gradient of the dimer.** The 98-atom dimer job here failed in the GPU RI-JK
  gradient after a converged SCF, and ran on CPU. Test one dimer on the machine you will
  label on before you submit hundreds.
- **A job that printed an energy is not a finished job.** `FINAL SINGLE POINT ENERGY`
  appears before the gradient. Check for `ORCA TERMINATED NORMALLY` and for the `.engrad`
  file.
- **Rigid monomers only.** A set made only with `make_dimers.py` has one monomer geometry.
  A model trained on it has no information about bonds and will fail in MD.
- **Padding.** Monomer rows (49 atoms) and dimer rows (98) must share `pad` = 98; pass
  `--pad 98` to the `sample` commands.
- **Silently missing residue.** After `export KARML_CGENFF_EXTRA_RTF=...`, run the one-line
  check in step 4 before starting a long job.
