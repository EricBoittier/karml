# Hole scans and ring-polymer bead sampling

`karml sample` has two tools for finding *holes*: regions just outside the training data
where a machine-learned potential turns over into a false minimum.

| Tool | What it does | Cost |
|---|---|---|
| `karml sample bond-scan` | Runs a 1-D scan of every symmetry-unique bond, bend and X–H stretch × bend pair, and of every dimer contact. It evaluates each checkpoint in float64 and flags false wells, energies below the minimum and non-monotonic walls. | seconds on a CPU |
| `karml sample pimd-beads` | Samples ring-polymer beads with a built-in JAX RPMD integrator or from i-PI bead files. It scores bead configurations by committee disagreement, by bond lengths beyond the training range and by whether they sit past a barrier found by `bond-scan`, then picks a diverse subset by farthest-point sampling (FPS) for labelling. | minutes on a CPU for a monomer |

Both tools write their geometries in the [training-npz contract](training-npz-contract.md):
`R`, `Z` and `N`, with `E` and `F` set to NaN until the geometries are labelled.
They can also write ORCA inputs. The default level is
`! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad` (energy and analytic gradient);
change it with `--orca-keywords` to match your own reference level. You can label flagged regions directly and add them to the next training round.

## Why holes appear

Normal-mode sampling and MD at the target temperature keep bonds close to equilibrium. A typical
X–H bond in such a set spans only about ±0.1 Å around r_eq. Outside that range the model is unconstrained,
so it can:

* **turn over on a stretch.** A smooth MLP can rise to a barrier a few tenths of an ångström past the
  largest training bond length and then fall into a false well. If the barrier is low enough to be reached,
  the bond "dissociates" into a minimum that does not exist;
* **bind a hard contact.** A dimer model can bind two atoms far inside the repulsive wall, where
  no training pair ever came that close.

Classical MD at room temperature rarely reaches these regions, so the defect stays invisible until a long, hot
or path-integral run falls into it. Path-integral (ring-polymer) beads spread each nucleus over its zero-point
amplitude, which for a light atom such as H is several times the classical thermal spread. Individual H beads
therefore visit stretched X–H bonds well beyond the training range: the region a hole hides in.

## `karml sample bond-scan`

```bash
karml sample bond-scan \
  --geometry mol.xyz \
  --checkpoint s0=runs/s0/model_s0_best.json \
  --checkpoint s1=runs/s1/model_s1_best.json \
  --relax-reference \
  --train-npz data/train.npz \
  --out holescan/mol --plot --orca --pad 10
```

Without `--checkpoint` the command only builds the scans and writes `scans.npz` (and ORCA inputs with
`--orca`), which is useful for labelling reference curves:

```bash
karml sample bond-scan --geometry mol.xyz --out holescan/geom_only --no-grids --pad 10
```

**Topology.** Bonds come from covalent radii (`d < 1.2 (r_i + r_j)`) and are classed as `X-H`
or `heavy-heavy`. Bends are all bonded triples. A dimer, meaning two connected components,
also gets contact scans: the closest pair of each element pair, with fragment B moved rigidly
along the A⋯B vector.

**Symmetry.** Equivalent bonds and bends are merged only when an isometric, Z-preserving atom permutation
maps one onto the other. The test is geometric (`--symmetry-tol`, 0.02 Å), not topological, so
the in-plane and out-of-plane methyl H of acetone are scanned separately. `--no-dedupe` scans every bond.

**Moves.**

| Scan | Move | Default range |
|---|---|---|
| X–H bond | the H moves along the bond axis | 0.7–2.5 × r_eq (`--xh-range`) |
| heavy–heavy bond | the smaller fragment moves; if both ends carry fragments, they split the displacement symmetrically (`--mode`) | 0.75–2.0 × r_eq (`--heavy-range`) |
| bend | the smaller side rotates about the bend normal | θ_eq ± 50° |
| stretch × bend grid | the X–H bond on a 2-D grid of r and the bend | 0.8–2.0 × r_eq, θ_eq ± 30° |
| relaxed scan (`--relaxed`) | the scanned bond is fixed with `FixBondLength` and every other coordinate is relaxed with each model (BFGS), warm-started outward and inward from r_eq | as the rigid scan |

**Detector.** For each curve E(q), the tool finds the basin minimum nearest the reference value and walks away from it
on both sides. Energy should rise monotonically on each side. It reports:

* `false_well`: E drops more than `--etol` (5 meV) below its running maximum. The report gives the barrier height
  and location, the well depth and location, and E_well − E_min;
* `inner_turnover`: the same on the compressed side, which means a collapsing wall;
* `below_equilibrium`: any point lies below the basin minimum;
* `turnover` and `non_monotonic`: the analytic dE/dq has the wrong sign by more than `--ftol`
  (0.05 eV/Å), or changes sign.

Each defect also gets a `severity`. It is `accessible` when the lowest barrier guarding it is below 2 eV,
which thermal or zero-point motion can reach. Otherwise it is `high-energy`, for example a wall that collapses
only at overlapping atoms, 8 eV up. Contacts are checked only on the repulsive side.

**Outputs.**

| File | Contents |
|---|---|
| `report.json` | every curve, per model, with the defect summary and, with `--train-npz`, the training range of each bond type (measured in every monomer block of the training frames: heavy–heavy bonds from the reference topology, each H bonded to its nearest heavy atom, so neither a distance cutoff, permuted H labels nor intermolecular contacts bias it) |
| `scans.npz` | all scan geometries |
| `flagged.npz` | the points inside each defect region, from barrier − 0.1 Å to the well + 0.1 Å; with model energies |
| `orca/*.inp` | ORCA inputs for the flagged points (with `--orca`) |
| `scan_*.png` | plots (with `--plot`) |

Python API:

```python
from karml.generate.sample import bond_scans as bs
from karml.generate.sample.model_energy import load_physnet_energy

model = load_physnet_energy("model_s1_best.json", Z)          # float64, batched (E, F)
scans = bs.build_scans(Z, R, bs.ScanConfig(dr=0.02))
report = bs.run_scans(Z, R, scans, {"s1": model}, train_ranges=bs.training_bond_ranges(["train.npz"]))
bs.write_scan_outputs(report, scans, "holescan/mol", orca=True)
```

Any batched callable `R (B, n, 3) -> (E (B,), F (B, n, 3))` works in place of a checkpoint;
`model_energy.numpy_energy` wraps a single-geometry NumPy function into that form.

### Worked example: a planted false well

The unit tests (`tests/unit/test_bond_scans.py`) check the detector on toy potentials: Morse bonds,
with or without a Gaussian well planted on each X–H bond. The same setup runs as a script, with no checkpoint:

```python
import numpy as np
from karml.generate.sample import bond_scans as bs
from karml.generate.sample.model_energy import numpy_energy

# CH2Cl2 (C2v): C, 2 H, 2 Cl
Z = np.array([6, 1, 1, 17, 17])
R = np.array([[0.0, 0.0, 0.0],
              [0.901, 0.0, -0.608], [-0.901, 0.0, -0.608],
              [0.0, 1.467, 0.981], [0.0, -1.467, 0.981]])
bonds = [(0, 1), (0, 2), (0, 3), (0, 4)]
r0 = {b: np.linalg.norm(R[b[1]] - R[b[0]]) for b in bonds}

def toy(R, plant=True):
    """Morse bonds; a Gaussian well (depth 3.5 eV at r = 1.9 Å) planted on each C-H."""
    E, F = 0.0, np.zeros_like(R)
    for i, j in bonds:
        v = R[j] - R[i]; r = np.linalg.norm(v); x = np.exp(-1.8 * (r - r0[(i, j)]))
        e, de = 4.5 * (1 - x) ** 2, 2 * 4.5 * 1.8 * x * (1 - x)
        if plant and Z[j] == 1:
            g = -3.5 * np.exp(-(r - 1.9) ** 2 / (2 * 0.12 ** 2))
            e, de = e + g, de - g * (r - 1.9) / 0.12 ** 2
        E += e; F[j] -= de * v / r; F[i] += de * v / r
    return E, F

models = {"holed": numpy_energy(toy), "clean": numpy_energy(lambda R: toy(R, plant=False))}
scans = bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False))
report = bs.run_scans(Z, R, scans, models)
for row in report["summary"]:
    print(row["scan"], row["model"], row["severity"], row["reasons"],
          f"barrier {row['barrier_eV']:.2f} eV at {row['barrier_q']:.2f} A,",
          f"well at {row['well_q']:.2f} A, {row['min_E_rel_eV']:.2f} eV vs the minimum")
bs.write_scan_outputs(report, scans, "holescan/toy")
```

It prints one line:

```text
bond:C0-H1 holed accessible ['false_well', 'below_equilibrium', 'non_monotonic', 'turnover'] barrier 1.48 eV at 1.60 A, well at 1.88 A, -0.85 eV vs the minimum
```

**Reading it.**

* Only one C–H scan appears: the two C–H bonds are symmetry-equivalent and share a curve
  (`equivalents` in `report.json`). The C–Cl bonds and the whole `clean` model are not listed, so they passed.
* `false_well`: past the basin at r_eq = 1.087 Å the energy rises to a barrier of 1.48 eV at 1.60 Å and then
  drops into a well at 1.88 Å.
* `below_equilibrium`: the well is 0.85 eV *below* the true minimum, so a dynamics run that crosses the
  barrier will not come back.
* `turnover` / `non_monotonic`: the force points outward from 1.62 Å (`turnover_q`), and dE/dr changes sign
  twice on the stretched side (`n_sign_changes`).
* `accessible`: the barrier is below 2 eV. Compare it with the energy your simulation can put into the
  bond (k_BT, the zero-point energy of the stretch, or a bead's spring energy); a barrier of a few tenths of
  an eV is reachable in a path-integral run at room temperature.
* With `--train-npz`, compare `barrier_q` with the training range of that bond type in `report.json`. A
  barrier just past the largest training bond length is a hole; a defect far outside the range that MD can
  never reach (`high-energy`) is usually harmless.

`flagged.npz` then holds the geometries from 0.1 Å before the barrier to 0.1 Å past the well, ready to label.
The fix is to label them (and, more robustly, a 1-D stretch and a stretch × bend scan of every bond type) and
retrain.

## `karml sample pimd-beads`

```bash
# built-in gas-phase RPMD driven by one checkpoint, committee of three
karml sample pimd-beads \
  --geometry mol.xyz --checkpoint runs/s1/model_s1_best.json \
  --committee runs/s0/model_s0_best.json --committee runs/s1/model_s1_best.json \
  --committee runs/s2/model_s2_best.json \
  --beads 32 --temperature 300 --steps 40000 --replicas 2 \
  --train-npz data/train.npz --scan-report holescan/mol/report.json \
  --n-select 50 --out pimd/mol_300K --orca --pad 10

# deuterated
karml sample pimd-beads ... --isotope 1=2.014101778

# score beads from an i-PI run instead
karml sample pimd-beads --geometry mol.xyz --ipi-beads sim.pos_*.xyz --committee ... --out pimd/ipi
```

**Integrator.** The integrator is RPMD in normal-mode coordinates: exact free ring-polymer propagation, a PILE-L
thermostat (Ceriotti et al., *J. Chem. Phys.* **133**, 124104 (2010)) with critical damping of the internal modes
and a centroid friction of 1/`--tau-centroid`, and OBABO splitting. Each bead feels the full potential and the
ring polymer is sampled at T_P = P·T. Independent replicas are batched with `vmap`. `--beads 1` gives classical
Langevin MD through the same code, so a classical baseline is one flag away. The tests check:

* the centroid-virial kinetic energy of a harmonic oscillator against the exact finite-P value at P = 8, to 1 %.
  A manual check agreed to 0.2 % at P = 4, 8 and 16;
* that the exact finite-P reference reaches (ħω/4) coth(βħω/2) as P → ∞;
* equipartition at P = 1.

**Scores.**

| Score | Meaning |
|---|---|
| `excess` | how far the longest bond is beyond the training range of its element pair |
| `in_hole` | an X–H bond is past the smallest false-well barrier in `--scan-report` |
| `sigma_F` | the largest per-atom norm of the committee's force standard deviation (forces, not energies, so offsets between checkpoints do not matter) |

**Selection.** Candidates are configurations that are extrapolating or uncertain (`--sigma-threshold`).
They are picked by FPS on inverse interatomic distances, seeded with the training monomers so the picks fill gaps.

**Outputs.**

| File | Contents |
|---|---|
| `pimd_sel.npz` | the selected configurations in the training contract (`E`, `F` NaN), with `source_index` and the scores of each pick (`excess`, `in_hole`, `sigma_F`, `sigma_E` where computed) |
| `orca/*.inp` | ORCA inputs for the picks (with `--orca`) |
| `summary.json` | counts (`n_configs`, `n_scored`), the run settings, `frac_beyond_train` (fraction of scored configurations with a bond outside the training range), `frac_in_hole` (fraction past a scan-detected barrier) and the median and 95th percentile of `sigma_F` |

Read the scores together: a pick with large `excess` but small `sigma_F` is
outside the data where the committee happens to agree, which is exactly where a shared false well hides; a pick
with `in_hole` set has already crossed a barrier found by `bond-scan`. If the scan report has no false well,
there is no barrier to cross: `in_hole` and `frac_in_hole` are then left out, and `excess` should stay small as
the run gets longer.

Use `--beads 1` with the same seed and settings for a classical baseline: if the classical run stays in the
basin and the ring-polymer run does not, the defect is reachable at that temperature only through zero-point
motion. Hot classical MD can reach the same defect, usually by dissociating the molecule.

**Caveat.** On a model with a hole, the bead distribution is not the true quantum distribution.
Once a bead crosses the barrier, the ring polymer can follow it in, so judge bead statistics before escape.
The point here is *exploration*: the beads find the defect, and labelling the flagged region removes it.

## See also

* [Internal-coordinate scans (`ic-scan`)](ic-scan-design.md): user-specified bond, angle and dihedral scans with
  constrained relaxation and calculator comparison.
* [1-D dimer scans](dimer-scan-design.md).
