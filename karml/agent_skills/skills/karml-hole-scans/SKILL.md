---
name: karml-hole-scans
description: Find false minima (holes) in a karml machine-learned potential with bond, bend and dimer-contact scans and ring-polymer bead sampling, and prepare the flagged geometries for labelling. Use when a model must be checked before MD or path-integral runs, when a simulation blew up or a bond dissociated, or when the user asks for active-learning geometries.
---

# Hole scans and bead sampling

A hole is a region just outside the training data where the model turns over into a minimum that does not exist.
Training data from normal modes or room-temperature MD cover X–H bonds only to about ±0.1 Å around equilibrium.
Classical MD rarely leaves that range, so a hole stays hidden until a hot, long or path-integral run falls into it.

Two tools, both under `karml sample`:

| Tool | Does | Cost |
|---|---|---|
| `karml sample bond-scan` | 1-D scans of every symmetry-unique bond, bend, X–H stretch × bend pair and dimer contact, in float64; flags false wells, energies below the minimum and non-monotonic walls | seconds on a CPU |
| `karml sample pimd-beads` | samples ring-polymer beads, scores them by committee disagreement and by bonds beyond the training range, and selects a diverse subset for labelling | minutes on a CPU for a monomer |

## 1. Scan

```bash
export JAX_PLATFORMS=cpu
karml sample bond-scan \
  --geometry mol.xyz \
  --checkpoint s0=runs/s0/model_s0_best.json \
  --checkpoint s1=runs/s1/model_s1_best.json \
  --relax-reference \
  --train-npz data/train.npz \
  --out holescan/mol --plot --orca --pad 10
```

Pass every committee member with its own `--checkpoint name=path`: a hole often appears in some seeds only.
Without `--checkpoint` the command only builds the scan geometries.

Outputs in `--out`:

| File | Contents |
|---|---|
| `report.json` | every curve for every model, the defect summary and, with `--train-npz`, the training range of each bond type |
| `scans.npz` | all scan geometries |
| `flagged.npz` | the points inside each defect region, with model energies |
| `orca/*.inp` | ORCA inputs for the flagged points (with `--orca`) |
| `scan_*.png` | plots (with `--plot`) |

## 2. Read the report

The command prints one line per defective curve, for example
`bond:C0-H1 holed accessible ['false_well', 'below_equilibrium', ...] barrier 1.48 eV at 1.60 A, well at 1.88 A`.

- Symmetry-equivalent bonds share one curve (`equivalents` in `report.json`). A curve or a model that is not listed
  passed. Say which models passed and which did not; do not average over them.
- `false_well`: past the equilibrium basin the energy rises to a barrier and then drops into a well.
- `below_equilibrium`: the well lies below the true minimum, so a run that crosses the barrier does not come back.
- `turnover` / `non_monotonic`: the force points outward, or dE/dr changes sign on the stretched side.
- `accessible`: the barrier is below 2 eV. Compare it with the energy the simulation can put into the bond (k_BT,
  the zero-point energy of the stretch, a bead's spring energy). A barrier of a few tenths of an eV is reachable in
  a path-integral run at room temperature.
- With `--train-npz`, compare `barrier_q` with the training range of that bond type. A barrier just past the largest
  training bond length is a hole. A defect far outside the range that MD can never reach (`high-energy`) is usually
  harmless.
- The fix is to label the flagged geometries (more robustly, a stretch and a stretch × bend scan of every bond type)
  and retrain. Use for simulations a checkpoint that is not flagged.

## 3. Sample beads

```bash
karml sample pimd-beads \
  --geometry mol.xyz --checkpoint runs/s1/model_s1_best.json \
  --committee runs/s0/model_s0_best.json --committee runs/s1/model_s1_best.json \
  --committee runs/s2/model_s2_best.json \
  --beads 32 --temperature 300 --steps 40000 --replicas 2 \
  --train-npz data/train.npz --scan-report holescan/mol/report.json \
  --n-select 50 --out pimd/mol_300K --orca --pad 10
```

`--isotope 1=2.014101778` sets the mass of atom 1 (here deuterium). `--ipi-beads sim.pos_*.xyz` scores beads from an
existing i-PI run instead of running the built-in integrator. The selection is written to `pimd_sel.npz`.

## 4. Label and retrain

`flagged.npz` and `pimd_sel.npz` follow the training contract (`R`, `Z`, `N`), with `E` and `F` set to NaN until
they are labelled. The ORCA inputs default to `! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad`.
Change the level with `--orca-keywords` so that it matches the level of the existing training data; mixing levels
of theory corrupts the data set. Labelling runs ORCA and costs compute: prepare the inputs and let the user run
them. Then add the labelled frames to the training set, retrain (skill `karml-train-physnet`) and scan again.

Check flags against `karml sample bond-scan --help` and `karml sample pimd-beads --help` for the installed version.
