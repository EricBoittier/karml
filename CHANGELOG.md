# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [PEP 440](https://peps.python.org/pep-0440/) pre-release
identifiers rather than strict [SemVer](https://semver.org/) while the project
is in alpha (`0.x`). See [`docs/releasing.md`](docs/releasing.md) for the tag
and versioning process.

## [Unreleased]

### Fixed
- **`karml build-crystal --write-charmm` failed above about 1,000 molecules** (`positions rows 8192 != CHARMM natom
  4004`): one `READ SEQUENCE` call keeps only the first ~1,000 residues. The crystal writer, the mixed-composition
  builders and the TIP3 benchmark now feed the sequence in chunks, as the cluster builder already did. The log line
  gives residue counts instead of every residue name.

### Added
- **ML only on the fast path:** `--no-include-mm --jaxmd-molpair-mm` runs without MM LJ and Coulomb on the molecule-pair
  lists (on device, one compiled call per recording block); the short-range wall is kept. Same energies as
  `--no-include-mm` alone, which stays on host-rebuilt lists and now prints this hint. 256 NH3, RTX 4060 Ti: 6.17 ms per
  step against 6.67 on the host-list path and 6.5 for the hybrid. Not with `KARML_MM_EWALD`, `KARML_GLOBAL_LAMBDA`,
  `KARML_ML_SOLUTE` or `KARML_ALCH`.

### Fixed
- **`karml build-crystal -o x.pdb` no longer stops with `UnknownFileTypeError: pdb`.** ASE calls the format
  `proteindatabank`; `pdb` is only its file extension. `karml unwrap-traj -o x.pdb` had the same error.
- **`karml build-crystal --seed N` is now reproducible.** The seed was passed to PyXtal in the position of `thickness`
  and never reached its random generator, so each run placed and oriented the molecules differently.

## [0.3.0a3] - 2026-12-13

### Fixed
- **metatomic models (PET-MAD and others) no longer run on the CPU without saying so.** With neither `device=` nor
  `KARML_METATOMIC_DEVICE` given, the loader used the CPU even when a GPU was free (PET-MAD M, 1,024 atoms: 12 s per
  call on 10 CPU threads instead of 0.6 s on an RTX 4060 Ti). It now uses CUDA when torch reports it as usable, otherwise the CPU, and prints the choice
  once. `KARML_METATOMIC_DEVICE=cpu` restores the old behaviour; a model sharing the card with a JAX run may need it,
  or `XLA_PYTHON_CLIENT_PREALLOCATE=false`. A model that fitted in host memory can now stop with CUDA out of memory
  (PET-MAD M with conservative forces: 8.6 GiB for 1,024 atoms, more than 16 GiB for 2,000).

## [0.3.0a2] - 2026-12-13

### Changed

- **Fast hybrid MD is the default.** `karml md-system --backend jaxmd` uses the molecule-pair MM path
  (`--jaxmd-molpair-mm`: on-device Verlet lists, no host rebuilds, one jitted call per recording block) for
  periodic NVT and NVE runs without being asked. A run that is not eligible (box too small for the lists,
  a non-fixed charge mode, PME electrostatics) prints the reason and keeps the atom-pair lists.
  `--no-jaxmd-molpair-mm` selects the atom-pair path; `--jaxmd-molpair-mm` makes an ineligible run an error and
  is still needed for NpT. The two paths give the same energies and forces (500 NH3, 25.8 A box: total energy
  equal to 0.5 meV, force statistics identical); on an RTX 4060 Ti that box runs at 1.5 ns/day instead of 0.81.
  `--ml-dimer-cap-auto` stays off by default: its cap is static, and a start whose density rises stops with
  `SparseDimerCapOverflow` (seen at 0.7 ps from a crystal start with margin 1.15).
- **ML dimers are evaluated in chunks of 256 rows by default** (from 1,024 dimer slots up; `KARML_ML_DENSE_CHUNK=0`
  restores the single call, an integer sets another size). The cost per row grows with the batch and chunks that
  hold only padding are skipped: 500 NH3 with a 128-feature, 3-iteration PhysNet went from 28.5 to 11.6 ms per
  step (1.5 to 3.7 ns/day, RTX 4060 Ti) with the same energies. Measured on that one model and card.
- **`vesin` is a core dependency** (`vesin>=0.6.1`; it was only in the `nl-validation`, `md-cpu` and `nl-gpu`
  extras). The newest vesin (0.7) is used unless the `metatomic` extra is installed: `metatomic-ase` requires
  `vesin<0.7`, so a higher floor would make that extra uninstallable.
  Without it the MM pair list was built by a pure-Python cell list, about 11 s per rebuild for 2,000 atoms, with
  nothing in the log: a hybrid run at 0.04 ns/day with an idle GPU, 0.45 ns/day once vesin was installed.

### Fixed

- **MM pair lists with vesin 0.7.** vesin 0.7 returns half-list rows with `i > j`; the CPU builders
  (`vesin_mic_pair_arrays`, `filter_vesin_half_list_vectorized`) selected `i < j` and so dropped those pairs
  (a third of the list for unwrapped positions). Rows are now put in canonical order. The GPU rebuild
  (`nl_gpu`) already did this. Results with vesin 0.6 are unchanged.
- **One-core pinning of JAX-MD runs.** MPI start-up in an MPI-linked `libcharmm` left the whole process bound
  to CPU 0, so the host side of the MD loop ran on one core. The CPU set the process was launched with is
  restored before the loop (`karml.utils.cpu_affinity`; `KARML_KEEP_CPU_AFFINITY=1` keeps the pinning).
- `docs/package-architecture.md` regenerated (it was stale on `main`, failing CI and the docs check).
- The pure-Python cell-list fallback now warns at every system size (once per process, with the fix). It was
  silent below 8,000 atoms and an error above.

## [0.3.0a1] - 2026-12-12

### Added

- `karml make-res --smiles '<SMILES>' --name NAME [--out DIR] [--build]`: a new residue for a
  molecule CGenFF does not have. Atom types, charges and missing bonded parameters are assigned by
  analogy to CGenFF (`karml/interfaces/cgenff_analogy.py`; not CGenFF program output). `--build`
  builds and minimises it through PyCHARMM. Needs RDKit (`pip install 'karml[custom-residue]'`).
- Worked example `docs/examples/own-residue-and-pair-potential.md` with `examples/lsd_dimer/`.

### Fixed

- `karml make-res --res NAME` finds residues from `KARML_CGENFF_EXTRA_RTF` / `KARML_CGENFF_EXTRA_PRM`,
  as the README says it does.

## [0.2.0] - 2026-12-12

### Added

- **Step-based PhysNet training with a fixed cosine schedule** (`karml physnet-train`): `max_steps`, `eval_every_steps`, `lr_warmup_steps`,
  `lr_decay_steps` and `lr_alpha`; schedule `cosine_steps` (linear warm-up, then cosine decay over the total number of steps). Training no longer
  needs `reduce_on_plateau` (`transform: none`), and `export_best_json` writes portable `<tag>_best.json`, `<tag>_final.json` and
  `<tag>_history.json`.
- **Rotation augmentation and rotated validation**: `rot_augment` also rotates quadrupole labels; `valid_rot_augment: K` validates on K fixed
  rotated copies (default 0, validation unchanged).
- **RI-MP2 example for acetone and dichloromethane** (`examples/mp2_acodcm/`, with a tutorial in the docs): data preparation, training and
  evaluation scripts for the final models of the accompanying paper.
- `--ml-pair-criterion dmin` (opt-in): evaluates only ML dimers whose shortest intermolecular distance is below the model cutoff.
- `python -m karml.models.physnetjax.physnetjax.utils.convert_degree`: warm start of a lower-degree model from a trained checkpoint.
- **`karml vpt2`**: harmonic and VPT2 anharmonic frequencies from exact JAX derivatives of a karml potential, with a PySCF reference provider.
  The VPT2 algebra is derived from pyVPT2 (BSD-3-Clause, see `THIRD_PARTY_NOTICES.md`). See `docs/vpt2.md`.
- **`karml sample bond-scan`**: hole-finding scans of every symmetry-unique bond, bend, X–H stretch × bend grid and
  dimer contact. Bonds come from covalent radii, and equivalent bonds are merged by a geometric isometry test.
  Rigid scans are the default; relaxed scans are optional. Checkpoints are evaluated in float64. The detector flags
  false wells, wall turnovers, energies below the minimum and non-monotonic curves, each with a severity. Outputs are a
  JSON report, training-contract npz files and ORCA inputs. See `docs/hole-scans.md`.
- **`karml sample pimd-beads`**: ring-polymer bead sampling as an active-learning probe. It uses a built-in JAX RPMD
  integrator (normal modes, PILE-L; P = 1 gives classical Langevin MD) or reads i-PI bead files. Configurations are
  scored by committee force spread, by bond lengths beyond the training range and by scan barriers, then picked by
  FPS for labelling.

- Distillation and dimer data preparation: atoms per monomer inferred from the reference or frames, support for ethanol (ETOH).

### Documentation

- README reorganised with a longer FAQ (distillation, evaluation, normal-mode sampling, precision choices, installation).

### Not in this release

- The i-PI client (PR #11), the learned-charges work (DCMnet liquid charges) and the Ewald-tail variants.

## [0.1.0] - 2026-11-22

### Added

- **Opt-in Triton MM pair force** (`KARML_MM_TRITON=1`, experimental): the switched LJ and Coulomb tail of the dynamic MM
  pair list, including the centre-of-mass handoff, is evaluated in a blocked Triton kernel. Only for orthorhombic cells
  and systems whose monomers all have the same number of atoms, and not with the JAX PME Coulomb/dispersion paths; pair
  distances use a hard 0.6 Å floor instead of the JAX softplus. The JAX path is unchanged and stays the default.
- **Opt-in analytic ML lattice strain virial** (`KARML_NPT_VIRIAL=analytic KARML_ML_LATTICE_VIRIAL=1`): the ML
  lattice-shift virial is taken from the pair forces already computed, so forces and strain virial share one PhysNet
  pass. Validated against the float64 reference to 1e-11 atm (float64) and 0.02-0.06 atm (float32 network). The default
  virial (`fd64`) is unchanged. On an H200 NpT runs 1.3-1.6x faster, on a 1/64-FP64 card 3.7x.
- `KARML_JAXMD_TIMING_LOG` (per-record wall clock) and `KARML_NPT_VIRIAL_SELFCHECK_JSON` hooks for the JAX-MD backend.
- Persistent JAX compilation cache is now on by default for `md-system --backend jaxmd` and the trainer
  (`KARML_NO_JAX_COMPILATION_CACHE=1` disables it).
- Opt-in `KARML_ML_CHUNK_REMAT=1`: `jax.checkpoint` around each ML chunk to cut the peak memory of the reverse-mode
  strain-virial pass.
- `scripts/prepare_charmm_source.sh` and `setup/charmm_tarball_fixes.patch`: the CHARMM tarball is extracted without
  macOS AppleDouble files and the 15 stale files are updated (library output name, restart-lattice fix in `dynio.F90`,
  pyCHARMM cmake and python files). `make install-native` and `setup/install.sh` call it.
- Docs: GPU cluster runbook and the optional newer JAX / flax / jax-md stack (experimental, not the default pin).
- `CITATION.cff` (author and version fields to be completed at tag time) and `THIRD_PARTY_NOTICES.md`.
- `docs/RELEASE_BLOCKERS.md`, `KARML_CHARMM_LATTICE_VIRIAL` (experimental gate for the CHARMM path) and a `perf switches:` log line in `md-system`.

### Packaging

- pyCHARMM (GPL-3.0-or-later) is no longer packaged into the wheel/sdist (`karml*` only); it remains in the repository tree under its own licence.

### Not in this release

- The learned-charges work (DCMnet liquid charges), the Ewald-tail variants and the call-1 virial check are excluded from v0.1.0.
- The newer JAX / flax / jax-md stack is optional and documented, not the default pin (`jax<0.11.2` stays).

### Fixed

- Lint (ruff) and unit-suite collection on CI without pyCHARMM.
- GPU neighbour list on CUDA 13: the NVRTC runtime (`libnvrtc-builtins.so.13.0`) is preloaded from the pip wheel
  (`nvidia/cu13/lib`, which `dlopen` does not search). Before, the GPU Vesin rebuild never started and every MM list
  fell back to the pure-Python cell list.

### Changed

- **Vendored CHARMM is c52a1** (15 August 2026), up from c49b1. ML/MM C API
  patches (MLpot virial, sticky `READ PARAM APPEND`, `dynamics_run_kw`,
  `crystal_free`, image-exclusion growth, direct `eval_charmm_script`) are
  replayed on that tree. `pycharmm.lib.charmm` still names the shared library;
  c52a1 loads it from `pycharmm.loader`. Rebuild before any live PyCHARMM run:
  `bash scripts/rebuild_charmm_mlpot.sh`.


- **PyCHARMM hybrid ML/MM MD on ETOH:181 (26 Å, RTX 5090) went from 199.8 ms/step
  mean to 74.8 ms (median 164 → 60, p95 119).** One measured A/B on gpu09
  (19 Sep 2026): the tree before #226 versus the integration of #226–#228 plus
  the already-landed pair-list vectorization. Stage times on that run must not
  be added: overlap and critical-path shifts change the combined effect, and the
  13 ms/step mean rebuild cost is the ceiling for deleting that stage on this
  box. The supposed dispatch regression after #227 was the profiler moving GPU
  wait from `device_get` into the dispatch window (`e76fc342a` + `93eb6f481`).

  Per-PR measurements (same box unless noted):

  - **#214** (`fcb2a9c93`): vectorized MM pair rebuild and eterm split. Pair
    search+filter 2.0 → 0.3 s, eterm split 8.0 → 0.05 s; pair sets and energies
    identical to 1e-13. (The split is reporting-only; forces stay in JAX.)
  - **#226** (`e9c450283`): skip the eterm split when CHARMM's live charges and
    epsilons are all zero (all-ML registration). That pass was ~1/3 of a step
    on 6.6e5 pairs and produced exact zeros.
  - **#227** (`e76fc342a`): skip PhysNet chunks that hold only sparse-dimer
    padding. ML forward 61 → 26 ms; energies bitwise equal, max |ΔF|/max|F| ≤
    5e-14. CPU student-A force call 2.28 s → 919 ms with the same skip.
  - **#228** (`93eb6f481`): Verlet reuse uses MIC displacement so a primary-cell
    wrap is not an L-sized jump. Rebuilds drop to the real skin crossings.
  - **#230** (`f1be736ee`): sort-based vesin pair dedup. `np.unique` was ~130 ms
    per rebuild vs ~3 ms to sort+mask the same unique keys (vesin itself ~8 ms).

  **`891cae3c4` (already on main)** added a COM–COM eligibility table, vectorized
  CHARMM coord/force copies and monomer wrap, and `cell_inverse` (`1/L` on
  cubic boxes). Those are not a second measured step-time delta. Follow-ups
  still open: #236 (write-back accumulation contract), #237 (strict
  `L > 2·cutoff` vesin path + drop the unkeyed CHARMM param cache), #238
  (`solve` → one inverse; GPU `trsm` attribution still unverified). Pair-capacity
  occupancy (~18 % on this box) is the next experiment after a combined
  before/after table vs `891cae3c4`, not another estimated sum.

- **Fixed a double-count in the intermolecular pair capacity, and bounded it by
  the pairs that can exist.** `shell_capacity` returns the neighbours of *one*
  atom; the neighbour builder multiplied that by the atom count, which counts
  every unordered pair twice, since the builders emit `j > i` only. That factor
  was never a deliberate margin — it made `headroom` mean twice what it said.
  The estimate also assumed an unbounded medium, so once the cutoff was
  comparable to the box it asked for the impossible: 300 atoms in a 14.4 Å box
  at a 12 Å cutoff were allocated **434 400 slots for a list that can never
  exceed 44 550**. Padding is not free — masked slots are still evaluated,
  because fixed shapes are what keeps the kernel jitted.

  New `karml.md.energy.capacity.pair_capacity` halves the shell estimate, applies
  a single explicit `PAIR_HEADROOM`, and caps the result at `n(n-1)/2` minus the
  intramolecular pairs the builder drops. `PAIR_HEADROOM = 3.0` is chosen from
  measurement rather than inherited: on TIP3P water from 300 to 10 800 atoms the
  worst live count over perturbed and 0.65×-compressed configurations — a 3.6×
  density spike, well past anything equilibrium sampling reaches — needed at
  most **2.50×** the mean-field estimate (equilibrium needs ~1.0×).

  Measured on an A100, energy + forces per step for the rebuilt path: 5.63 →
  0.96 ms at 300 atoms, 10.47 → 1.53 at 600, and a uniform ~25 % cut from
  4 800 atoms up.

- **The `static_pairs` crossover moves from ~7 000 to ~4 800 atoms** as a result,
  and every docstring, the config field and `docs/umbrella.md` now carry the new
  number. Per-step ratios (static / rebuilt, A100, 20-step block): 1.14× at 300,
  1.50× at 600, 2.49× at 1 200, 2.33× at 2 625, level at 4 800, then 0.72× at
  7 200 and 0.31× at 15 000.

  `static_pairs: true` stays the default — it is the fastest correct choice
  across the regime this engine targets, a solute in a few thousand solvent
  atoms — and `run_umbrella_hybrid_nvt` now prints a note when a run starts past
  `STATIC_PAIRS_CROSSOVER_ATOMS` with it still on, since the two give identical
  energies and the only question is where the time goes.

  An earlier revision of `docs/umbrella.md` predicted the padding would not move
  the crossover. That was measured with only the box bound applied, before the
  double-count was removed, and is corrected.

- Hybrid umbrella sampling (`engine: hybrid_jaxmd`) keeps `static_pairs: true`
  as its default after a measured comparison against the rebuilt neighbour
  list, and the documented crossover is tightened from "~10k atoms" to a
  measured number (**~7 000** at the time; the capacity fix above has since
  moved it to ~4 800). The two paths were competing answers to the same
  bottleneck — one arrived with the electrical-embedding work, the other grew
  on `main` as `nl_skin_A` + `karml.md.nl_cadence` — so the default was decided
  on data rather than on which landed last.

  **Correctness is identical**, which is what makes this a pure performance
  choice: pairs beyond `ctofnb` contribute exactly zero through the switching
  function, so across 300–15 000 atoms the complete list and a list built at
  the production cutoff agree to |ΔE| ≤ 2.5 × 10⁻¹² eV on totals of order
  200 eV, and max |ΔF| ≤ 6.4 × 10⁻¹⁴ eV/Å.

  Per-step energy + forces on an A100, host rebuild amortised over a 20-step
  block: the static list is **5.9× / 6.1× / 2.7× / 1.5×** faster at 300 / 1 200
  / 2 625 / 4 800 atoms, ties at ~7 200, and loses beyond (0.65× at 10 500,
  0.41× at 15 000). The 2 625-atom point independently reproduces the 8.3 → 24
  steps/s (2.9×) reported for that box to within 9 %. On CPU the crossover is
  ~2 600 atoms, since the O(N²) work has no parallelism to hide behind — set
  `static_pairs: false` for large CPU runs.

  Two effects drive the small-system win: below roughly twice the cutoff a
  neighbour list prunes nothing (at 300 atoms it holds 44 548 of 44 550
  possible intermolecular pairs), and the rebuilt list was padded to a
  deliberately generous capacity (434 400 slots for those 44 548 pairs), so it
  evaluated about ten times more pairs than the complete list. *That second
  effect has since been fixed — see the capacity entry above, which supersedes
  the ratios and the crossover quoted here.*

  The static list also cannot be built below `ctofnb` (which costs −33 meV/atom
  at a 9 Å build cutoff) and cannot go stale (1 Å RMS drift costs 3.2 meV/atom
  and 0.45 eV/Å) — the failure mode behind two Menshutkin campaign losses.

  Reproduce with `scripts/bench_static_vs_neighbor_pairs.py` (CHARMM-free).
  See [`docs/umbrella.md`](docs/umbrella.md#pair-lists-static-or-rebuilt).

### Added

- Metatomic ASE / PyCHARMM MLpot path (`uv sync --extra metatomic`): TorchScript
  AtomisticModel (`.pt`) as CHARMM USER via `MetatomicMlpotModel`, with the KARML
  fragment ML/MM scheme (`--metatomic-eval-mode fragments`) or a single whole-system
  evaluation. Optional JAX MM stays in an MM-only `setup_calculator` spherical_fn
  (torch is never jitted). The hybrid MLpot factory returns the metatomic adapter
  before importing `jax_md` (flax 0.12 / jax 0.11 `HiPrimitive` break). JAX MLpot
  warmup is skipped for metatomic (`warmup_decomposed_mlpot` / auto
  `warmup-mlpot-jax`). Also wired into `energy_forces` providers, dimer-scan,
  and ic-scan. Hub smoke (PET-MAD s 1.0.2, PET-MAD xs 1.5.0, PET-MOLS s 1.0.0 from
  `lab-cosmo/upet`) is documented in `tests/functionality/metatomic/`. Serial
  PyCHARMM ENER/SD/NVE smoke is `tests/functionality/metatomic/pycharmm_md_smoke.py`.
  CPU cost vs bundled JAX PhysNet is `tests/functionality/metatomic/compare_jax_cost.py`.
  PET-MAD teacher → PhysNet student (acetone pool + synthetic augmentations) is
  `karml pet-physnet-distill`; dummy-teacher tests in
  `tests/unit/test_pet_physnet_distill.py`.
  Periodic PET-MAD MD example: 32 Å liquid ethanol (ETOH:338 at 0.789 g/cm³,
  300 K, 0.5 fs, `--metatomic-eval-mode whole_system`) in
  `examples/pet_mad_etoh_pbc/` and
  [`docs/examples/pet-mad-etoh-pbc.md`](docs/examples/pet-mad-etoh-pbc.md).
  ASE NVE conservation path: FIRE mini then VelocityVerlet with a PE/KE/Etot
  log (`run_nve.sh`). First-class CLI: `karml metatomic-pbc-md` (CHARMM-free
  cubic liquid box; ethanol 32 Å / 300 K / 0.5 fs is the default recipe).
  YAML `nve` job is 0.2 ps after mini.
  Interaction PES: `karml pet-interaction-pes` writes linear OH···O vs
  acceptor–acceptor 1D slices (O–O, not COM copies), an angular cut at
  \(r_e\), one 2D \(E_\mathrm{int}(r,\theta)\) surface (\(\theta\) =
  donor–H–acceptor), and a trimer leftover \(E_3\) (CHARMM-free single
  points; plots from JSON via the shared ICML style).
  See [`docs/metatomic.md`](docs/metatomic.md).

- `scripts/bench_static_vs_neighbor_pairs.py`: static complete pair list vs
  rebuilt neighbour list, on correctness (fixed-configuration parity, build
  cutoff sensitivity, staleness under drift) and speed vs system size. Runs on
  TIP3P water at experimental density with no CHARMM dependency.

- Docs: student walkthrough for trainable hybrid MM LJ scales
  ([`docs/hybrid-mm-lj-scales.md`](docs/hybrid-mm-lj-scales.md)).
- Hybrid MM: learnable per-CGenFF-type LJ σ and ε scales (`--learn-mm-lj-scales`)
  for MIC hybrid training; scales persist in `hybrid_mm.json` and load into MD
  `ep_scale` / `sig_scale` (`--mm-lj-scales-file` or auto next to checkpoint).
  See `docs/hybrid-mm-charges.md` and `examples/hybrid_mm_charges/train_fixed_lj_scales.yaml`.
- `md-system` `interaction_policy: ./policy.yaml`: config-relative path
  resolution, load/validate on all runners, fail-closed for multi-provider /
  near–far policies, manifest provenance. See `docs/md-interaction-policies.md`.
- Batched pure-ML distance umbrella sampling (`karml umbrella-sample`) and
  CV MBAR post-processing (`karml umbrella-mbar`): pack K restrained copies into
  one PhysNet/SpookyNet batch, NVT via JAX-MD Langevin by default (Nose-Hoover
  optional), optional Hamiltonian replica exchange (`--replica-exchange`), then
  pymbar. Seeding fixes `atom_i` and can rigidly translate `--move-with` groups
  (default `dt=0.1` fs). Exports CoM-centered window XYZs (optional) and an ASE
  `umbrella_bin_minima.traj` of the lowest `E_ML+W` frame per window. See
  `docs/umbrella.md`.
- First-class CLI: `karml compare-charmm-ml` (CHARMM PSF charges vs joint
  PhysNet/DCMNet dipoles and ESP on a validation split).

- CI test-shape gates: `scripts/ci/check_test_report.py` reads the JUnit XML each
  pytest step now emits and fails when too few tests passed, too many skipped, a
  failure was recorded, or the report is missing entirely. `pytest`'s exit code
  alone could not distinguish a passing suite from one that never ran. Also
  `scripts/ci/assert_pycharmm_live.py` (hard PyCHARMM import before the live
  job), `make test-shape`, and a 60-minute timeout on the `build` job.
- Repo-wide guard against the unit-constant bug class
  (`tests/unit/test_conversion_constant_drift.py`). Every bug in the units audit
  was a module-local literal used on both the write and the read side, so it
  round-tripped perfectly and disagreed only with physics — invisible to any
  test of the module holding it. The guard parses the package with `ast` (no
  imports, so it also covers modules needing JAX/PySCF/CHARMM) and asserts that
  every module-level constant reusing a `karml.data.units` name agrees with the
  canonical value, and that ~25 conversions with no canonical twin match an
  SI/CODATA derivation spelled out in the test. Tolerance 1e-4: rounded literals
  in the tree deviate by at most 1.5e-5, the historical `1.88873` transposition
  by 5.3e-4.
- CI coverage floor: `scripts/ci/check_coverage_floor.py` plus a `Coverage
  floor` step and `make coverage-gate`. A floor, not a target — ~18.7k
  statements need live CHARMM, ~10.9k are plotting and ~5.3k need
  PySCF/torch/GPU, so the CI-reachable ceiling is near 70%. It also pins the
  absolute covered-line count, since deleting untested code raises the
  percentage. Complements the Codecov status, which is advisory and needs a
  token.
- Oversized-function ratchet (`tests/unit/test_oversized_function_ratchet.py`),
  two tiers: the 11 functions over 1,000 lines may not grow and none may be
  added; the 26 over 500 lines are capped by count, so ordinary edits to an
  already-large function do not turn the suite red but a 27th does.
  `run_staged_workflow` alone holds 699 of the 902 uncovered statements in its
  module and caps that file near 35% coverage; the ratchet keeps the pattern
  from spreading while decomposition waits on the golden-record harness.
- `KARML_DISABLE_CHARMM=1` makes CHARMM discovery report nothing and blocks
  `import pycharmm` outright, so `make test-ci` genuinely reproduces the
  libcharmm-free CI environment. Setting `CHARMM_LIB_DIR` to a nonexistent path
  does not work: a lib-less explicit override is treated as stale and replaced
  by the discovered `setup/charmm` tree.

### Fixed

- **An exception in the PyCHARMM MLpot energy callback no longer lets dynamics
  continue.** ctypes swallowed it and handed CHARMM an undefined USER energy, so
  runs kept integrating and then wrote restarts, stage summaries and `next_run`
  advice (a 7 ps CGenFF NVE and a 6 ps NPT on ETOH:181 were lost this way). The
  ctypes entry point is now wrapped by `callback_failstop.fail_closed_callback`:
  it prints the traceback, flushes output and ends the process with **exit code
  86** (`os._exit`, so nothing is written afterwards). This builds on
  `e3eab95e6`, whose default CHARMM `STOP` exits with status 0 and whose
  `raise` mode was active in production whenever CuPy had imported `pytest`.
  An empty ML/MM callback pair list with MM on fails closed **after** USER is
  verified (dynamics armed); during setup it still returns 0 so
  `assert_mlpot_user_active` can recover. Non-finite metatomic/PhysNet
  energies and periodic Coulomb failures fail closed. See
  `docs/mlpot-settings.md`. Combines #247 (arming) and #250 (ctypes exit 86).

- CI unit tests: extract metatomic MM-only helpers from `setup_calculator` and
  split `build_decomposed_mlpot_model` so the function-size ratchet stays
  inside grace / the 500-line club does not gain a member. Docs figure script
  imports `apply_plot_style` in the shared form the plot-style guard checks.

- CI: cap `jax`/`jaxlib` at `<0.11.2`. JAX 0.11.2 deleted
  `jax.experimental.hijax.HiPrimitive`; flax 0.12 still subclasses it when
  `jax_md` imports `flax.nnx`, which aborted unit/functionality collection.
  `tests/unit/test_jax_flax_hijax.py` pins that import.

- **libcharmm did not link on arm64 (macOS), at any MLpot tier.** `api_func.F90`
  held twelve `max_Npr` integer arrays in static storage — 6.1 GB at
  `max_Npr = 128000000` — which overruns arm64's ±4 GB ADRP reach
  (`ld: fixup error (kind=arm64_was_adrp_ldr_got_elide_got) ... ADRP out of
  range`) and only linked on x86_64 because the build passes `-mcmodel=medium`.
  They are now allocated on the heap on first MLpot use, so the linker sees
  twelve descriptors: `__common` drops from 207 MB at the 4 M tier to 15 MB at
  the 128 M tier, and `scripts/rebuild_charmm_mlpot.sh` completes on darwin-arm64
  at the full tier. Capacity, the `max_Npr` bounds checks and the `tier_*` build
  layout are unchanged; a failed allocation now reports the requested size
  instead of crashing.
- **Every MLpot neighbour-list update walked all `max_Npr` entries.** The
  Fortran-to-Python index shift at the end of `mlpot_update` was written as
  whole-array `idxp = idxp - 1` over eight arrays, so it touched
  8 × `max_Npr` elements per update regardless of system size — over a billion
  integer updates at the 128 M tier — and first-touched every page, forcing the
  whole tier resident. Now bounded to the populated prefix (`natom`/`natim`,
  `Nmlp`, `Nmlmmp`), which is exactly what `mlpot_call` and `mlpot_export_*`
  read.
- **One `READ PARAM APPEND` disabled van der Waals for the rest of the CHARMM
  process.** `setup/charmm/source/api/api_read.F90` declared `qappend` (and
  `qflex`) with an initializer, which implicitly `SAVE`s a Fortran local, and only
  ever set it — never cleared it. The first `read.prm(..., append=True)` latched
  append mode permanently, so every later full parameter read ran as
  `READ PARAM APPEND` and wiped the live NONBONDED table. Because
  `read_cgenff_toppar()` appends the bundled `examples/m/par_ch3cl.prm` and the
  Packmol builder calls it twice, the cluster relax ran with `VDWaals` identically
  zero: ABNR then converged to a pure-electrostatic collapse (`ELEC` −4.4 × 10⁶
  kcal/mol) that stretched TIP3 O–H from 0.953 Å to 1.257 Å. Both flags are now
  assigned per call. In a controlled A/B on the darwin build (same source tree,
  tier and build directory, only `api_read.F90` differing) the worst monomer
  deviation drops from 0.304 Å to 0.031 Å (`TIP3:4`), 0.423 Å to 0.021 Å
  (`MEOH:4`) and 0.451 Å to 0.037 Å (`TIP3:60`). No CHARMM build was ever exempt:
  on one pc-studix compute node, one `libcharmm.so` and one checkout, `MEOH:4`
  goes from 0.014 Å to 0.424 Å purely by making the bundled append files
  reachable, so the environment that looked healthy was only missing an optional
  data file. The CI libcharmm cache key and
  `scripts/ci/setup_charmm_lib.sh`'s build stamp now hash every
  `setup/charmm/source/api/*.F90` — `api_read.F90` was not in the previous
  hand-picked list, so the fix would have been served a stale library — and
  `tests/unit/test_md_system_unified_ffparams.py` runs with the monomer geometry
  gate armed again. See `docs/packmol-monomer-geometry-gate.md`.
- **The Packmol cluster cache stored CHARMM-minimized coordinates without
  validating them.** A broken CHARMM/pycharmm build returned scrambled
  coordinates (a `MEOH:327` / L=28 build: all 327 monomers distorted, worst 1-2/1-3
  distance change 2.006 Å, one monomer's `OG` bit-identical to another monomer's
  `HG1`), and nothing noticed — the garbage was cached to
  `.packmol_cache/<key>/cluster.npz`, triggered the expensive Packmol repack in
  the pre-MLpot geometry gate, and would have been used for the box.
  `build_packmol_composition_cluster` now compares every monomer's covalent
  skeleton against the template Packmol placed, both before writing the cache and
  on cache hit, and raises instead of caching
  (`karml/utils/monomer_internal_geometry.py`, threshold 0.35 Å, override
  `KARML_MAX_MONOMER_INTERNAL_DEVIATION_A`). Threshold calibrated on real
  pc-studix builds — worst healthy monomer across MEOH/TIP3, two densities and a
  20× range of minimization length was 0.073 Å
  (`scripts/validate_packmol_monomer_geometry.py`). `minimize_charmm_mm_only`
  now returns a `CharmmMmMinimizeReport`; a GRMS of exactly 0.0 only warns,
  because healthy KEY_LIBRARY CHARMM builds report it too. See
  [`docs/packmol-monomer-geometry-gate.md`](docs/packmol-monomer-geometry-gate.md).
- **`md-system` died in the child process on both PBC backends.** `run_sim`
  grew `--hybrid-hamiltonian` / `--shared-cutoff` and `md_system.build_command`
  forwards them to every backend unconditionally, but neither
  `md_pbc_suite.ase` nor `md_pbc_suite.jaxmd` declared them — so the forwarded
  argv hit argparse exit 2 *inside the subprocess*, after the run had started.
  Both parsers now accept them and thread them into `setup_calculator` and
  `CutoffParameters`, matching `run_sim`. `md_pbc_suite/jaxmd.py::main` grew a
  `build_parser` (its 743-line argparse block, extracted) so the argv a backend
  receives can be parsed in a test rather than only in a live run;
  `tests/unit/test_md_system_ase_cmd.py` now parses the *whole* forwarded argv
  against both backends instead of one flag at a time.
- `tests/unit/test_lambda_jaxmd_neighbors.py` aborted collection wherever
  libcharmm is absent — `lambda_jaxmd` imports `lambda_dynamics`, which does a
  module-level `import pycharmm.param`. pytest reports that as "Interrupted: 1
  error during collection" and runs **zero** tests, so it failed the whole
  build rather than skipping one file. Guarded with a module-level skip;
  deferring that import in `lambda_dynamics` would let the tests run in CI.
- `karml pes-design` was registered without a `CLI_NAV_GROUPS` entry, which made
  `scripts/generate_cli_docs.py` refuse to run at all and left the generated
  CLI reference and package-architecture docs stale in CI.
- **DCMNet dipole units.** `dcmnet/loss.py:pred_dipole` multiplied by `1.88873`
  and documented its result as Debye. The value is a transposed-digit typo for
  the Angstrom -> bohr factor `1.8897261` (5.3e-4 relative), and the unit was
  never Debye — both callers in `dcmnet/analysis.py` convert the residual with
  `au_to_debye` afterwards. The docstring now states atomic units (e*bohr) and
  the factor comes from `karml.data.units.ANGSTROM_TO_BOHR`.

  `dcmnet_ase.DCMNetCalculator._compute_molecular_dipole` carried the same
  literal under an "atomic units to Debye" comment while its input was
  e*Angstrom, so **every dipole that calculator reported was ~2.54x too small**
  despite being labelled Debye in the method docstring, in `get_dcm_data`, and
  in the example script's printout. It now applies `EANGSTROM_TO_DEBYE`.

  `dcmnet/analysis.py` held a third independent literal for e*bohr -> Debye;
  it now uses the shared `EBOHR_TO_DEBYE`, which `karml.data.units` derives from
  the other two so the chain cannot drift apart again. `au_to_kcal` likewise
  moved to `HARTREE_TO_KCAL_MOL` (`627.509` -> `627.509474`).

  Impact: recorded DCMNet dipole MAEs shift by 5.3e-4 relative; checkpoints are
  unaffected (the change is to a reported/loss scale, not to parameters). ASE
  calculator dipoles change by a factor of 2.5417. Covered by
  `tests/unit/test_dcmnet_dipole_units.py`, which anchors on CODATA values
  computed in the test and on the identity
  `EANGSTROM_TO_DEBYE == ANGSTROM_TO_BOHR * EBOHR_TO_DEBYE`.
- **PhysNetJAX `cut_vdw`.** The DCMNet copy of `cut_vdw` was fixed during the
  units audit; the PhysNetJAX copy in `physnetjax/data/cut_grid.py` kept the
  same defect — `elements` stayed a plain list on the element-symbol path, so
  `elements[closest_atom]` raised "only integer scalar arrays can be converted
  to a scalar index" for exactly the input the docstring advertises.
  `physnetjax/data/data.py` also called `cut_vdw` without importing it, so
  `prepare_multiple_datasets(..., esp_mask=True)` raised `NameError` for every
  caller. Both fixed; `tests/unit/test_physnetjax_cut_grid.py` pins the two
  implementations to identical output so a fix to one cannot skip the other.
- Docs: `docs/UNITS_SUMMARY.md` listed the E-field PhysNet Coulomb prefactor
  `7.199822675975274` as an unresolved question. It is `(e²/4πε₀)/2` — halved
  because the pair sum runs over ordered pairs — now named
  `COULOMB_PAIR_FACTOR_EV_A` and anchored against `1/(4πε₀)` in the drift test.
- Test isolation: `test_mpi_openmpi_static_shmem_fallback` leaked
  `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` into the real environment, pointing at a
  library under a `tmp_path` pytest later deleted. Every subsequent test that
  spawned a subprocess then died in the dynamic loader (exit -6) with a message
  naming neither the cause nor the culprit; six unrelated tests failed that way
  in a full-suite run while passing in isolation.
- `python -m karml.data.npz_schema` raised `NameError` instead of printing usage:
  `sys` was imported inside `main()` only, but the module-level guard calls
  `sys.exit(main())`.
- Codecov could not report a regression: `patch: false` waived coverage on new
  code entirely and a 50-percentage-point project threshold let total coverage
  halve while the status stayed green.
- Missing comma in `karml/data/qcml/atomic_reference_energies.json` that broke
  `json.load` (and any import of `karml.data`) after the QCML reference table
  update.

## [0.1.0a2] - 2026-07-27

Second tagged alpha. Focuses on enhanced-sampling / reaction-coordinate
workflows, PyCHARMM-interface robustness, and CLI ergonomics on top of the
`0.1.0a1` baseline.

### Added

- Nudged Elastic Band (NEB) support with accompanying documentation.
- Diffusion Monte Carlo (DMC) CLI commands and documentation.
- ADUMB / umbrella-sampling reaction-coordinate tooling: RC distance walls
  with preflight checks and automatic reinstallation during overlap-chunk
  recovery, `RESDistance` / single-line NOE distance walls, MMFP wall setup
  under MPI, and bond-difference (ξ) reaction-coordinate handling.
- New CLI commands and flags: `npz2traj` (convert NPZ datasets to ASE
  trajectories), `--from-pdb` full-system cold start, `--mm-pair-source` for
  selecting the MM pair provider on `jax_mic` hybrids, and `make-box` solvent
  density handling.
- PyCHARMM interface: pre-dynamics CHARMM lingo scripting, execution/splitting
  of lingo scripts, extra RTF/PRM path support in CGenFF residue handling, and
  PDB parsing helpers for residue handling.
- Geometry / frame-selection helpers for reaction coordinates (selection by
  `r_ClC` / `r_CN` / ξ, mass-weighted centering for PDB output).

### Changed

- JAX backend/device management in the PyCHARMM interface is more robust:
  CPU/GPU backend availability is detected explicitly, and default GPU runs no
  longer defer XLA GPU warmup (avoiding spurious "CPU backend is not
  registered" warnings). Deferral is now gated on the CPU-load path.
- `charmm_io_staging_root` now creates per-user subdirectories.
- Documentation: Read the Docs / MkDocs configuration, NEB and DMC guides, and
  refreshed ADUMB (NH3–CH3Cl) examples.

### Fixed

- Numerous PyCHARMM dynamics, restraint, and overlap-guard fixes; regenerated
  CLI reference and package-architecture docs to match the current tree.

## [0.1.0a1] - 2026-07-22

First tagged alpha. Pre-alpha development happened directly on `main` without
tags, so this entry summarizes the state of the project at the tag rather
than listing every prior commit.

### Highlights

- Hybrid ML/MM molecular dynamics via `karml md-system`, with ASE, JAX-MD, and
  PyCHARMM backends, and species-aware monomer/pair interaction ownership
  (see [`docs/md-interaction-policies.md`](docs/md-interaction-policies.md)).
- Structure/box building (`make-res`, `make-box`, `build-crystal`,
  `liquid-box`), quantum-chemistry data generation (`pyscf-*`), and PhysNet /
  DCMNet / SpookyNet / external-electric-field model training and evaluation
  (`physnet-train`, `physnet-evaluate`, `train-joint`, `efield-train`,
  `efield-evaluate`).
- MD analysis tooling: IR/VCD/Raman spectra from trajectories
  (`karml.spectra`), vibrational-mode / finite-difference validation
  (`mode-check`), and a capability-aware smoke-test matrix for scientific
  validation campaigns (`karml.validation.smoke_matrix`).
- A FastAPI + web molecular viewer (`karml gui`).
- `karml doctor` / `karml health-check` / `karml env` for verifying JAX, CHARMM,
  and Packmol readiness before running a simulation.

### Changed

- CLI reference docs (`docs/cli/commands/`) are now generated and CI-checked
  from `karml/cli/registry.py`; run `scripts/generate_cli_docs.py` after any
  CLI flag/command change (see `CLAUDE.md`).

### Removed

- Removed the long-deprecated `train`, `evaluate`, `ef-train`, `ef-evaluate`,
  and `ef-md` CLI commands. `train` and `evaluate` never did real model
  training/evaluation (they prepared batches or fabricated metrics from
  noised targets and reported success regardless); use `physnet-train` /
  `train-joint` and `physnet-evaluate` / `efield-evaluate` instead. `ef-train`
  / `ef-evaluate` / `ef-md` are superseded by `efield-train` / `efield-evaluate`
  / `efield-md`.

### Known limitations

- Interfaces are still settling and may change without notice ahead of a
  first stable (non-alpha) release.
- Dependency versions are loosely pinned outside of a few git-pinned extras
  (`jax-md`, `jax-pme`); expect to need `uv lock --upgrade` occasionally.
- Test coverage is uneven across subpackages; `karml/gui`'s FastAPI routes and
  the OpenGL/OpenXR viewer, and parts of `karml/interfaces/pycharmmInterface`
  that require a live PyCHARMM/MPI runtime, are exercised primarily by manual
  and CI-only (`tests/charmm_mpi/`) testing rather than by the default unit
  suite.

[Unreleased]: https://github.com/EricBoittier/karml/compare/v0.3.0a3...HEAD
[0.3.0a3]: https://github.com/EricBoittier/karml/compare/v0.3.0a2...v0.3.0a3
[0.3.0a2]: https://github.com/EricBoittier/karml/compare/v0.3.0a1...v0.3.0a2
[0.3.0a1]: https://github.com/EricBoittier/karml/compare/v0.2.0...v0.3.0a1
[0.2.0]: https://github.com/EricBoittier/karml/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/EricBoittier/karml/releases/tag/v0.1.0
[0.1.0a2]: https://github.com/EricBoittier/karml/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/EricBoittier/karml/releases/tag/v0.1.0a1
