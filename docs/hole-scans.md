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
`! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad`, the level of the acetone/DCM labels;
change it with `--orca-keywords`. You can label flagged regions directly and add them to the next training round.

## Why holes appear

Normal-mode sampling and MD at the target temperature keep bonds close to equilibrium.
In the RI-MP2 DCM training set, for example, every C–H bond lies between 1.01 and 1.17 Å.
Outside that range the model is unconstrained, so it can:

* **turn over on a stretch.** A smooth MLP can pass a barrier and then fall into a false well.
  Every DCM checkpoint of the MP2 scaling study has one. For the production seeds the barrier is 0.7–1.2 eV at
  r(C–H) ≈ 1.4–1.5 Å, and the well lies at 1.8–2.1 Å;
* **bind a hard contact.** For example, an acetone dimer model bound an O⋯O contact far inside the repulsive wall.

Classical MD at 300 K never reaches these regions, so the defect stays invisible until a long, hot or
path-integral run falls into it. Path-integral (ring-polymer) beads spread each nucleus over its zero-point
amplitude. An H bead routinely reaches r(C–H) = 1.3–1.6 Å at 300 K, which is the region a hole hides in.

## `karml sample bond-scan`

```bash
karml sample bond-scan \
  --geometry dcm.xyz \
  --checkpoint s0=runs/dcm_s0/dcm_s0_best.json \
  --checkpoint s1=runs/dcm_s1/dcm_s1_best.json \
  --relax-reference \
  --train-npz data/dcm_train.npz \
  --out holescan/dcm --plot --orca --pad 10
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

model = load_physnet_energy("dcm_s1_best.json", Z)          # float64, batched (E, F)
scans = bs.build_scans(Z, R, bs.ScanConfig(dr=0.02))
report = bs.run_scans(Z, R, scans, {"s1": model}, train_ranges=bs.training_bond_ranges(["dcm_train.npz"]))
bs.write_scan_outputs(report, scans, "holescan/dcm", orca=True)
```

Any batched callable `R (B, n, 3) -> (E (B,), F (B, n, 3))` works in place of a checkpoint.
The tests use toy Morse potentials with a planted well.

## `karml sample pimd-beads`

```bash
# built-in gas-phase RPMD driven by one checkpoint, committee of three
karml sample pimd-beads \
  --geometry dcm.xyz --checkpoint runs/dcm_s1/dcm_s1_best.json \
  --committee runs/dcm_s0/dcm_s0_best.json --committee runs/dcm_s1/dcm_s1_best.json \
  --committee runs/dcm_s2/dcm_s2_best.json \
  --beads 32 --temperature 300 --steps 40000 --replicas 2 \
  --train-npz data/dcm_train.npz --scan-report holescan/dcm/report.json \
  --n-select 50 --out pimd/dcm_300K --orca --pad 10

# deuterated (CD2Cl2)
karml sample pimd-beads ... --isotope 1=2.014101778

# score beads from an i-PI run instead
karml sample pimd-beads --geometry dcm.xyz --ipi-beads sim.pos_*.xyz --committee ... --out pimd/ipi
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

**Caveat.** On a model with a hole, the bead distribution is not the true quantum distribution.
Once a bead crosses the barrier, the ring polymer can follow it in, so judge bead statistics before escape.
The point here is *exploration*: the beads find the defect, and labelling the flagged region removes it.

## See also

* [Internal-coordinate scans (`ic-scan`)](ic-scan-design.md): user-specified bond, angle and dihedral scans with
  constrained relaxation and calculator comparison.
* [1-D dimer scans](dimer-scan-design.md).
