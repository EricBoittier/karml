# Tutorial: RI-MP2 PhysNet models for acetone and dichloromethane

This tutorial trains, validates and deploys the two-body PhysNet models for liquid acetone (ACO) and
dichloromethane (DCM) on RI-MP2/def2-TZVP energies and forces, **from scratch**. It does not use the
PET-OMol-L teacher anywhere: there are no PET labels, no PET-trained warm starts, and no PET-derived energy zero.
It covers six steps:

1. the reference level of theory and the ORCA input that produces it;
2. the dataset: monomers, dimers and their fragments; the npz contract; the energy zero; the production training
   set (the July set, two liquid rounds and bond-stretch labels);
3. why the new structures were chosen the way they were (sampling for a *liquid* without holes, including holes
   along the bonds);
4. the model, the optimiser and the schedule, including why the old epoch/plateau recipe was replaced;
5. the data × model-size scaling study;
6. evaluation (E, F, E_int, r_COM-binned and liquid-weighted errors) and deployment in ML/MM MD.

Everything referenced lives in `examples/mp2_acodcm/`:

| path | role |
|---|---|
| `configs/{aco,dcm}_mp2_f32l1t2_scratch.yaml` | production recipe (`karml physnet-train`), on the July data by default (section 2.5 gives the final-data paths) |
| `configs/aco_smoke_cpu.yaml` | the same recipe for 300 steps on CPU (~2 min) |
| `scripts/prepare_scaling_data.py` | energy relabelling + nested training subsets |
| `scripts/build_r1.py` | round-1 retrain sets (July + liquid selection) and their run-list rows |
| `scripts/build_final.py` | production training set: July + round 1 + round 2 + bond-stretch labels, loss weights, validation holdout, nested subsets, run-list rows |
| `scripts/orca_inputs.py` | ORCA RI-MP2 EnGrad inputs from any geometry npz |
| `scripts/make_runlist.py`, `run_one.py`, `worker_threads.py`, `worker_job.sh` | scaling-study run list and GPU workers |
| `scripts/eval_run.py`, `scalecommon.py` | test metrics: E/F, E_int via fragment matching, r_COM bins, liquid weighting |
| `scripts/collect.py`, `collect_job.sh` | power-law fits, plots, `SCALING_RESULTS.md` |
| `validate_mp2_acodcm.ipynb` | notebook that validates inputs and results |

Related pages: [Training NPZ contract](../training-npz-contract.md),
[Preparing hybrid ML/MM datasets](../hybrid-mm-dataset-preparation.md),
[Long-range solver tutorial](../long-range-solver-tutorial.md),
[Liquid box workflow](../liquid-box-workflow.md).

All commands below are run from a working directory of your choice. They need the karml environment on
`PYTHONPATH` and its Python as `$PY`:

```bash
export REPO=/path/to/karml            # this repository
export PY=/path/to/venv/bin/python    # an environment with karml's dependencies (jax, optax, flax, e3x, ase)
export PYTHONPATH=$REPO
export MP2_ACODCM_SRC=/path/to/july_mp2_splits   # {aco,dcm}_{train,valid,test}.npz + meta.json (see section 2)
export MP2_ACODCM_LABELS=/path/to/new_labels     # round-1/2, stretch and liquid-test label files (section 2.4)
# outputs go to ./work_mp2_acodcm unless MP2_ACODCM_WORK is set
```

---

## 1. Reference: RI-MP2/def2-TZVP

All labels are single points, energy plus analytic gradient, at **RI-MP2/def2-TZVP** in ORCA, with:

- the def2-TZVP/C auxiliary basis for the correlation part;
- RIJCOSX with def2/J for the SCF;
- tight SCF and the frozen-core default;
- charge 0, singlet;
- **no counterpoise correction**.

Basis-set superposition error is therefore part of the reference and is learned. This is the same level as
the July 2026 set the models were first trained on. A 20-structure re-run on ORCA 6.1.0 reproduced the July energies
to < 1e-4 meV and the forces to ≤ 1.2e-9 eV/Å.

```text
! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad

%pal
  nprocs 4
end

%maxcore 3000

%scf
  MaxIter 300
  ConvForced true
end

* xyz 0 1
  O  ...
*
```

`scripts/orca_inputs.py` writes one such input per row of any geometry npz. Four MPI ranks per structure was
1.7–3.3× cheaper per core-hour than 16 for these sizes (10–20 atoms).

```bash
$PY $REPO/examples/mp2_acodcm/scripts/orca_inputs.py work_mp2_acodcm/data/aco_test.npz orca_inp --rows 0 1
```

**Units on collection.**

- E_total [eV] = E_h × 27.211386.
- F [eV/Å] = −∇E [E_h/bohr] × 27.211386 / 0.529177.

Use exactly these constants. ASE's 27.211386024 shifts total energies by 0.005–0.05 meV relative to the stored labels.

**Why MP2 and not the PET-OMol-L teacher.** The PET-distilled students fit PET to 0.09–0.18 kcal/mol/Å (valid
F MAE). Against MP2, the same students miss by 1.3–2.3 kcal/mol/Å, and their ACO forces are 7% too soft (slope
0.93). That gap is the level of theory, not the fit. The PET route also put a PET-defined energy zero into every
label (section 2.3). Training on MP2 alone removes both problems.

## 2. Dataset

### 2.1 The July NMS set (the starting set)

The July set is where the models started, and the phase-0 scaling study (section 5) uses it alone. The production
models train on it plus the new labels of section 2.4; section 2.5 gives the totals.

The set consists of normal-mode-sampled monomers and homodimers (no ACO–DCM pairs), pre-split 80/10/10, stratified
by monomer/dimer:

| | train (mono / dimer) | valid | test | dimer r_COM |
|---|---|---|---|---|
| ACO | 7,848 (205 / 7,643) | 981 (26 / 955) | 981 (25 / 956) | 2.45–11.0 Å |
| DCM | 9,055 (205 / 8,850) | 1,132 (26 / 1,106) | 1,131 (25 / 1,106) | 2.42–11.3 Å |

**Fragments and leakage.** Each molecule has only **256 distinct monomer geometries** in total, and every dimer in
every split is built from two of them. Hashing the rounded intramolecular distance vector,
`np.round(pdist(R[:n]), 2)`, finds both fragments for 100% of dimers. Two consequences:

- **E_int is exactly evaluable.** E_int = E_AB − E_A − E_B is available for every dimer, since every fragment has
  its own MP2 label. This is how the evaluation computes interaction-energy errors (section 6).
- **The test split is independent in intermolecular geometry but not in intramolecular geometry.** For example, 615
  of the 956 ACO test dimers are built from two *train* monomers. Monomer and force errors on this test set are
  therefore optimistic. The liquid test set (section 2.4) fixes this.

### 2.2 The npz contract

The split files follow the [training NPZ contract](../training-npz-contract.md), padded per molecule (ACO pad 20 with
10 atoms per monomer; DCM pad 10 with 5 per monomer):

| key | shape | unit | meaning |
|---|---|---|---|
| `R` | (n, pad, 3) | Å | coordinates; padding rows are zero |
| `Z` | (n, pad) | – | atomic numbers; 0 = padding |
| `N` | (n,) | – | real atoms per row (10/20 ACO, 5/10 DCM) |
| `F` | (n, pad, 3) | eV/Å | RI-MP2 forces |
| `E` | (n,) | eV | training energy, `E_total − n_mol · E_ref` |
| `E_total` | (n,) | eV | raw RI-MP2 total energy |
| `kind` | (n,) | – | 0 monomer, 1 dimer |
| `r_com` | (n,) | Å | dimer centre-of-mass distance (NaN for monomers) |
| `src_index`, `source` | (n,) | – | provenance in the July source file |
| `W` | (n,) | – | optional per-structure loss weight (final training set only, section 2.5; absent = 1) |

The trainer reads `R, Z, N, E, F` and, if present, `W`; the rest is for evaluation and audits.

### 2.3 Energy zero: E_ref from the MP2 relaxed monomer

The network predicts `E = E_total − n_mol · E_ref`, with n_mol = 1 for monomers and 2 for dimers. E_ref is a
per-molecule constant, so it does not enter forces or interaction energies. It does fix what "zero" means for
the deployed model, and it must be the same in every file trained or evaluated together.

| | E_ref | rule |
|---|---|---|
| ACO | −192.761510943 Ha (−5245.30788 eV) | **MP2 relaxed monomer** (ORCA TightOpt at the reference level) |
| DCM | −958.603746698537 Ha (−26084.93657 eV) | **MP2 relaxed monomer** (ORCA 6.1.0 TightOpt + NumFreq) |

The earlier transfer runs used E_ref = median(E_total − E_PET-student) over the train monomers. That put the PET
student's zero into the MP2 labels. The MP2 relaxed monomers lie 0.29 kcal/mol (ACO) and 0.12 kcal/mol (DCM) below
those PET-derived zeros, and 1.46 kcal/mol (ACO) and 0.36 kcal/mol (DCM) below the lowest train monomer. `prepare_scaling_data.py` rebuilds `E` from `E_total` and records both values in `data/meta.json`:

```bash
$PY $REPO/examples/mp2_acodcm/scripts/prepare_scaling_data.py
#  -> work_mp2_acodcm/data/{aco,dcm}_{train,valid,test}.npz, meta.json
#  -> work_mp2_acodcm/subsets/{mol}_s{seed}_n{N}.npz, index.json   (section 5)
```

If a checkpoint was trained under a different E_ref, record that value in `data/eref_by_run.json`.
`eval_run.py` then shifts the test labels to that run's convention by n_mol·ΔE_ref. Forces and E_int are unaffected.

### 2.4 New labels: liquid test set, two liquid rounds and bond-stretch labels

The new structures are labelled as **triples**: dimer AB plus fragments A and B, each its own ORCA job at the same
level. Fragment closure therefore holds by construction, and E_int and F_int are exact labels. The collector
writes the July keys plus `E_int`/`F_int`.

- **Liquid test set (frozen).** About 1,000 dimers per molecule plus their 2,000 fragments, drawn from held-out
  liquid trajectory frames at 260–340 K. These frames are excluded from every selection pool. It is the primary test
  set for anything meant for the liquid.
- **Round-1 liquid selection.** About 3,000 triples per molecule chosen by the committee rule in section 3 (the
  *committee arm*, about 9,000 rows), plus a 500-triple uniform random arm (1,500 rows) at the same cost as a
  baseline.
- **Round-2 dense grid.** A model-free design over the centroid distance r_c and the full 5-angle orientation:
  quasi-random orientations in 0.5 Å shells from 3 to 6 Å, coarser shells out to 8 Å, an antiparallel enrichment
  at short range, and rays that place points *on* the repulsive wall, up to the contact floor of every element
  pair. Its fragments are 6,000 new monomer geometries per molecule (liquid-frame monomers, noisy distortions of
  them and, for DCM, walkers sampled with earlier MP2 models), which replace the 256 of the July set as the monomer
  basis. DCM has 19,395 dimers + 6,000 monomers, ACO 17,755 + 6,000.
- **Bond-stretch labels.** Monomers only: pools of distorted monomers with stretched bonds, 1-D scans of every bond
  on the MP2 relaxed monomer (for DCM each C–H from 0.85 to 2.4 Å and each C–Cl from 1.4 to 2.8 Å; for ACO the
  methyl C–H, C=O and C–C bonds), and a 2-D C–H stretch × H–C–H bend grid. DCM has 10,352 labels, ACO 12,689.
  Section 3 (d) explains why they are needed.
- **Monomers.** Each molecule also gets the MP2 relaxed monomer plus about 20 constrained displacements around it.

`build_r1.py <mol>` turns the round-1 labels into training sets and puts these runs at the top of the scaling run
list:

- **Round-1 retrain.** July train + r1sel + r1rand, 3 seeds, 600k steps. It was the production model before
  the final set of section 2.5 replaced it.
- **Selection ablation, equal QM cost.** July + r1rand (500 random liquid dimers plus their fragments) vs July + a
  random 500-dimer subset of r1sel (committee-selected, plus their fragments).

```bash
$PY $REPO/examples/mp2_acodcm/scripts/build_r1.py dcm   # needs $MP2_ACODCM_LABELS/dcm_{r1sel,r1rand}.npz
```

### 2.5 The production training set

`build_final.py <mol>` combines everything into the production training set:

| | July train | round 1 (committee + random) | round 2 dense grid | bond stretch | total train |
|---|---|---|---|---|---|
| DCM | 9,055 | 8,422 + 1,408 | 23,160 | 9,445 | **51,491** |
| ACO | 7,848 | 8,384 + 1,399 | 21,706 | 10,167 | **49,505** |

The totals also include the MP2 relaxed monomer. Three rules shape it:

- **Loss weights by deformation energy.** dE is the monomer energy above the MP2 relaxed monomer (for a dimer, the
  larger of its two fragments). Rows with 80 < dE ≤ 300 kcal/mol get loss weight W = 0.1, and rows above 300 kcal/mol
  are dropped. Most of these are stretch labels: DCM drops 320 and down-weights about 6,400 of them, ACO drops
  1,939 and down-weights about 7,000. They still teach the model that a stretched bond goes *up* in energy, without
  letting the steep tail dominate the loss. The trainer reads the per-structure weight from an optional `W` key in
  the npz; rows without it count with W = 1.
- **Validation holdout by monomer geometry.** 5 % of the distinct monomer geometries of the new rows are held out,
  and every row that contains one of them, monomer or dimer, goes to validation. No held-out monomer is seen in
  training, even as a fragment. Validation is the July valid split plus this holdout (DCM 4,532 rows, ACO 4,236).
- **Held-out stretch curves.** For each scan type with symmetry-equivalent bonds, the curve of the last equivalent
  bond (72 rows per molecule) is held out. It mirrors a trained curve, so it checks the fit, not generalisation.

```bash
$PY $REPO/examples/mp2_acodcm/scripts/build_final.py dcm --dry   # print the counts only
$PY $REPO/examples/mp2_acodcm/scripts/build_final.py dcm
#  -> work_mp2_acodcm/subsets/final/dcm_{train,valid,stretch_test}.npz, dcm_n{N}_s{seed}.npz, dcm_final_info.json
#  -> production (32/1/2 and 32/2/2, 3 seeds, 600k steps) and scaling rows at the top of runlist.jsonl
```

To train one production model by hand, override the data paths of the production config:

```bash
$PY -m karml.cli physnet-train --config $REPO/examples/mp2_acodcm/configs/dcm_mp2_f32l1t2_scratch.yaml \
    --data work_mp2_acodcm/subsets/final/dcm_train.npz --valid-data work_mp2_acodcm/subsets/final/dcm_valid.npz \
    --tag dcm_final_f32l1t2_s0 --ckpt-dir work_mp2_acodcm/runs/dcm_final_f32l1t2_s0
```

## 3. Sampling rationale: a liquid without holes

The NMS set was not drawn from the liquid. Its r_COM histogram is broad, many orientations that matter in the
liquid are under-represented, and some are absent. Examples:

- antiparallel close ACO/DCM pairs at r_c < 4.5 Å;
- DCM pairs with a Cl···Cl axis angle θ < 15° or 32–42°.

A model trained on such a set can be accurate on its own test split and still meet regions in MD that it has never
seen ("holes"). The selection rule for new structures targets three things at once.

**(a) A smooth target density in r_COM, not hard strata.**

$$ q(r) \;\propto\; p_\mathrm{liq}(r)\,\cdot\,\sigma(r)\,\cdot\,s(r) $$

- **p_liq(r):** KDE (bandwidth 0.15 Å) of the pair r_COM in the liquid frames, i.e. where the MD will actually
  evaluate the model.
- **σ(r):** the current model's expected error at r, a log-linear fit `exp(a + b r)` to the test E_int MAE at the
  band centres (3.75 / 5.25 / 6.75 Å). It puts more labels where the model is worse, at short range.
- **s(r):** the ML/MM handoff taper. It equals 1 below 6 Å, follows a cosine to 0 at 7.5 Å, and is 0 beyond. Pairs
  beyond 7.5 Å are handled entirely by MM in deployment, so labelling them is wasted.

Target radii are placed at the quantiles of q (inverse CDF), each with a ±0.25 Å window. Hard r_c strata caused
pile-ups just above each stratum edge, which this avoids. For DCM the realised band shares are 23% (< 4.5 Å),
55% (4.5–6 Å) and 22% (6–7.5 Å).

**(b) A defensive floor.** 15% of the budget is drawn uniformly in r, from the contact floor (the 0.2% quantile
of the capped pool) to 7.5 Å. It cycles over the orientation classes (antiparallel close pairs, and for DCM the
θ < 15° and 32–42° holes). This keeps the rare but physically reachable configurations represented even where
q(r) is small. It also bounds the damage if σ(r) or p_liq(r) is mis-estimated.

**(c) Committee disagreement inside each window, then diversity.**

- **Committee.** Several independently initialised MP2 models, from different random seeds, each predict E_int and
  F_int for every candidate. The score is `0.7·rank(σ_E_int) + 0.3·rank(σ_F_int)`. Rank normalisation makes
  committees of different spread comparable.
- **Cap.** Candidates must have committee-mean E_int < 10 kcal/mol and minimum intermolecular distance > 1.6 Å.
  This removes 1–3% of the pool: steric clashes the liquid never visits.
- **Selection within a window.** Keep the top 25% by score, then take the **farthest-point** candidate in a
  standardised descriptor space. The descriptor uses intermolecular distances and orientation features. The FPS
  state is seeded with the existing MP2 dimers and all picks so far, so every pick fills the largest remaining gap
  in **r × orientation** space.

**Coverage audit.** The fraction of a set's liquid points that fall in (r_c, θ) bins containing *no* labelled
structure. It is computed in `coverage_plots.py` (`fig1_rc_theta_<mol>`) and reproduced in the notebook. The round-1
picks are judged on this, not only on their r histogram.

**(d) Holes along the bonds.** Sections (a)–(c) fill the *intermolecular* space. The July set and both liquid
rounds sample monomers near equilibrium; in the RI-MP2 DCM training set before the stretch labels, every C–H lay
between 1.01 and 1.17 Å. Beyond that range the model is unconstrained, and the earlier DCM models all turned over: a 1-D C–H scan rises to a
0.7–1.2 eV barrier at r_CH = 1.4–1.5 Å and then falls into a false well that does not exist in MP2. Classical MD
at 300 K stays far from it. Path-integral beads at 300 K do not: the zero-point spread of H puts individual beads
at r_CH = 1.5–1.7 Å, past the barrier. Hot classical MD finds it too, by dissociating the molecule. The
bond-stretch labels of section 2.4 put MP2 data along and beyond the old barrier, so the fitted curve has to keep
rising.

Two tools find such holes on any checkpoint. They and their documentation page (`docs/hole-scans.md`) are on the
`feat/holescan` branch, which is not merged into this one yet:

```bash
# 1-D scans of every bond, bend, stretch x bend and contact; flags false wells (seconds on a CPU)
# dcm_mono.xyz: the MP2 relaxed monomer; runs/dcm_final_f32l1t2_s{0,1,2}: three production seeds
karml sample bond-scan --geometry dcm_mono.xyz \
  --checkpoint s0=work_mp2_acodcm/runs/dcm_final_f32l1t2_s0/dcm_final_f32l1t2_s0_best.json \
  --relax-reference --relaxed --train-npz work_mp2_acodcm/subsets/final/dcm_train.npz \
  --out holescan/dcm --plot --orca --pad 10

# ring-polymer beads: how far beyond the training range they go, and whether they cross a scan barrier
karml sample pimd-beads --geometry dcm_mono.xyz \
  --checkpoint work_mp2_acodcm/runs/dcm_final_f32l1t2_s0/dcm_final_f32l1t2_s0_best.json \
  --committee work_mp2_acodcm/runs/dcm_final_f32l1t2_s0/dcm_final_f32l1t2_s0_best.json \
  --committee work_mp2_acodcm/runs/dcm_final_f32l1t2_s1/dcm_final_f32l1t2_s1_best.json \
  --committee work_mp2_acodcm/runs/dcm_final_f32l1t2_s2/dcm_final_f32l1t2_s2_best.json \
  --beads 32 --temperature 300 --steps 40000 --replicas 2 \
  --train-npz work_mp2_acodcm/subsets/final/dcm_train.npz --scan-report holescan/dcm/report.json \
  --n-select 50 --out pimd/dcm_300K --pad 10
```

`bond-scan` lists every flagged curve in `report.json` (`summary`) and writes the flagged geometries, with ORCA
inputs, for labelling. `pimd-beads` reports the fraction of bead configurations beyond the training range and
past a scan barrier, and picks a diverse subset for labelling. Section 7 gives the DCM result.

For a strictly PET-free pipeline, the committee must also be PET-free: use only the random-init MP2 seeds, for
example the three production seeds of section 4. Committee σ from random-init members is well calibrated in
absolute terms; Spearman(σ, |error|) ≈ 0.45 on the MP2 test.

## 4. Model and training

### 4.1 Model

The model is PhysNet in E(3)-equivariant e3x form (`karml.models.physnetjax`), with energy and forces (forces from
the gradient), no charges:

| knob | production | meaning |
|---|---|---|
| `features` | 32 | channels per atom |
| `max_degree` | 1 | highest irreducible representation (L) in messages |
| `num_iterations` | 2 | message-passing rounds |
| `n_res` | 3 | residual refinement blocks |
| `num_basis_functions` | 16 | radial basis |
| `cutoff` | 6.0 Å | interaction cutoff (intra + inter) |
| `zbl` | true | ZBL short-range repulsion prior (stops collapse at contact) |
| `use_energy_bias` | true | per-element energy offsets |
| params | 15,178 (ACO) / 15,475 (DCM) | |

The cell name `F/L/T` used below means features/max_degree/iterations. Costs relative to 32/1/2 in one liquid
frame's ML work (all pairs with r_COM ≤ 8 Å) are:

| cell | ML cost | note |
|---|---|---|
| 16/1/2 | ×0.64 | |
| 32/1/3 | ×1.8 | |
| 32/2/2 | ×2.2 | |
| 64/1/2 | ×2.1 | |
| 64/2/2 | ×5.4 | |
| 128/1/2 | ×4.3 | |
| 32/2/3, 64/2/3, 128/2/2 | – | ran out of memory on 32 GB for a full ACO frame without pair chunking |

### 4.2 Loss, optimiser and schedule

- **Loss.** `E_w · MSE(E) + F_w · MSE(F)` with E_w = 1 and F_w = 52.91.
- **Optimiser and averaging.** AMSGrad (b1 0.9, b2 0.99), global-norm clip 10, batch 32. EMA of the weights with
  decay 0.999; validation and the exported checkpoint use the EMA weights.
- **Schedule:** a fixed number of optimizer steps S, a 1k-step linear warmup to the peak LR, then a cosine decay
  to 1% of the peak at exactly step S. **No reduce-on-plateau.**
  - Peak LR 5e-4 for width 32. For other widths, the peak (2e-4 or 5e-4) comes from the LR mini-check in section 5.
  - S = 300k steps for N ≤ 10k structures, and 600k for production (= 2S, which doubles as a convergence check).
- **Model selection.** Validation every 2,000 steps; the best-valid checkpoint (valid F MAE) and the final one are
  both kept.

**Why the old recipe was replaced.** Before this branch, `physnet-train` had three silent problems:

1. `transform: null` always installed `optax.contrib.reduce_on_plateau` (patience 5, factor 0.9), and nothing could
   switch it off.
   - The plateau test runs once per *epoch* on the noisy validation loss, so the LR is cut on noise.
   - In a 1,200-epoch DCM run it had cut the LR to 4.5e-4 of its peak, and the run looked converged when it was only
     starved.
   - With a fixed budget, the LR should be a function of the step, decided in advance.
2. `schedule_fn: cosine` was hard-coded to 5,000 decay steps (α = 0.3), so a 300k-step run spent 98% of its steps
   at the floor.
3. A callable `schedule_fn` was silently replaced by a constant schedule.

There is a second reason to use steps rather than epochs: per-epoch overhead. Each epoch carried ~0.3 s of fixed
cost (batch preparation, validation, logging). With N = 500 (15 steps per epoch), 300k steps would be 19k epochs,
i.e. 1.6 h of overhead around 4 min of compute.

Counting steps also makes runs with different N comparable. Every scaling-study run sees the same number of gradient
updates and the same LR trajectory; only the data differ.

**The fixes, all opt-in.**

- `transform: none`.
- `schedule_fn: cosine_steps` with `lr_warmup_steps`, `lr_alpha` and `lr_decay_steps`. The decay length defaults to
  the run's total steps, and `decay_steps` includes the warmup.
- Callable schedules and transform objects are passed through.
- `max_steps` / `eval_every_steps`: a reshuffled endless batch stream, with one validation per block.
- `export_best_json`: writes `<tag>_best.json` atomically at every improvement, plus `<tag>_final.json` and
  `<tag>_history.json`, in the portable `{params, config}` format that the MD drivers load.

`transform: null` keeps its old meaning, so existing configs are unchanged. The tests are in
`tests/unit/test_physnet_step_cosine.py`:

- schedule values at known steps;
- plateau on/off;
- pass-through of callable schedules and transform objects;
- YAML keys;
- a 50-step smoke run.

### 4.3 Running it

CPU smoke test, 300 steps, about 2 minutes:

```bash
$PY -m karml.cli physnet-train --config $REPO/examples/mp2_acodcm/configs/aco_smoke_cpu.yaml
# [epoch 3/3] ... valid_F_MAE=14.9 kcal/mol/A lr=5.02e-06 t=20.7 s step=300
ls work_mp2_acodcm/runs/aco_smoke/   # aco_smoke_best.json  aco_smoke_final.json  aco_smoke_history.json ...
```

Production recipe on the July data, one GPU, about 15 min alone or about 40 min when packed four to a GPU (for the
final training set, override `--data` and `--valid-data` as in section 2.5):

```bash
$PY -m karml.cli physnet-train --config $REPO/examples/mp2_acodcm/configs/aco_mp2_f32l1t2_scratch.yaml
$PY -m karml.cli physnet-train --config $REPO/examples/mp2_acodcm/configs/dcm_mp2_f32l1t2_scratch.yaml --seed 1 \
    --tag dcm_mp2_f32l1t2_scratch_s1 --ckpt-dir work_mp2_acodcm/runs/dcm_mp2_f32l1t2_scratch_s1
```

Train at least three seeds. They are the error bar, and they are the committee for the next selection round.

## 5. Scaling study: how much data, how big a model

**Question.** For each model size, how does the test error fall with the number of training structures N? Is the
deployable model limited by data or by capacity?

**Design (phase 0, no new QM).**

- **Cells.** 7 core cells:
  - a width axis at L = 1, T = 2: 16, 32, 64 and 128;
  - a depth and angular axis at width 32: 32/1/3 and 32/2/2;
  - 64/2/2.
- **Training-set sizes.** N ∈ {500, 1k, 2k, 4k, all}, with all = 7,848 (ACO) or 9,055 (DCM). Validation and test
  splits are unchanged.
- **Subsets (rule A).** Subsets are **nested**: each larger set contains the smaller one.
  - Monomers keep the full set's monomer fraction (2.6% ACO, 2.3% DCM).
  - Dimers follow a random permutation stratified by r_COM quintile, so every prefix keeps the r_COM histogram.
  - Fragment closure is *not* enforced in training. On this set it cannot hold together with a fixed ratio, because
    all dimers are built from 256 monomers. E_int is still evaluated on test.
- **Seeds.** Three seeds per cell. A seed sets the initialisation, the minibatch order **and** the subset draw, so
  the spread includes data sampling.
- **Budget per run.** The same S = 300k steps for every N, with the schedule of section 4.2.
- **LR mini-check first.** Peak LR 2e-4 vs 5e-4 is tried on 16/1/2, 64/2/2 and 128/1/2 at N = all, seed 0. The
  better peak (by valid F MAE) is used for that width; width 32 keeps 5e-4. The winning check run is also that cell's
  grid run.
- **Convergence check.** 2S = 600k steps at 32/1/2 for each N < all, and at 64/2/2 for N = all, all seed 0. If the
  valid F MAE improves by more than 3%, S was too short at that N.
- **Total and cost.** 232 runs, about 42 GPU-h serial on RTX 5090s: 0.85–2.9 ms per batch-32 step, depending on the
  cell.

```bash
$PY $REPO/examples/mp2_acodcm/scripts/make_runlist.py           # -> work_mp2_acodcm/runlist.jsonl (232 runs, in priority order)
export MP2_ACODCM_WORK=$PWD/work_mp2_acodcm
sbatch -p gpu --gres=gpu:1 -c 8 --mem=48G -t 2-00:00:00 --export=ALL $REPO/examples/mp2_acodcm/scripts/worker_job.sh 4
sbatch -p gpu --gres=gpu:1 -c 8 --mem=48G -t 2-00:00:00 --export=ALL $REPO/examples/mp2_acodcm/scripts/worker_job.sh 4
```

**GPU packing.** Each worker runs K training threads inside **one** Python process, claiming runs atomically
(`claims/<id>` mkdir) from the shared run list. Runs with `lr: auto` wait until their LR check has finished.

- One process because our RTX 5090 nodes accept a single CUDA process per GPU. A second process fails with "no
  supported devices found", so process-level packing does not work there.
- With threads, aggregate throughput is about 1.35× serial for the small cells and saturates at K ≈ 3.
- Every job asserts `jax.devices()[0].platform == "gpu"` before starting, because some nodes fall back to CPU
  silently.

**Final-data scaling.** `build_final.py` also writes nested subsets of the production training set
(N = 2k, 5k, 10k, 20k and all; 3 seeds each) for 32/1/2 and 32/2/2 at S = 300k. Unlike phase 0, these subsets
sample the monomer geometries too, so monomer diversity grows with N as well.

**Fits.** `collect.py` fits a pure power law err = a·N^−α to the seed means, in log–log space, weighted by
1/SE². The CI on α comes from a bootstrap over seeds. Fits are done per cell, per molecule and per metric:

- F MAE, E MAE and E_int MAE on the MP2 test;
- the same with liquid weighting (section 6);
- the liquid test set.

On five points spanning ×16, a fit with a floor (a·N^−α + c) is only weakly identified. Fit it on the final-data
subsets, which span N = 2k to about 50k.

**Caveat.** α from phase 0 is the exponent for *intermolecular configurations at fixed monomer diversity*: every
subset reuses the same 205 train monomer geometries. Use it to rank cells and to fix S and the LR, not to predict
liquid-set errors.

```bash
$PY $REPO/examples/mp2_acodcm/scripts/collect.py --eval-missing   # results/runs.csv, powerlaw_fits.json, figs/, SCALING_RESULTS.md
```

## 6. Evaluation

`eval_run.py` evaluates a checkpoint on the MP2 test split (`mp2test`) and on the liquid test set
(`liquid`, read from `$MP2_ACODCM_LABELS/{mol}_test.npz` and brought onto the same E_ref):

```bash
$PY $REPO/examples/mp2_acodcm/scripts/eval_run.py --ckpt work_mp2_acodcm/runs/aco_smoke/aco_smoke_best.json --mol aco
# ('ckpt', 'mp2test') {'E_MAE': ..., 'F_MAE': ...} E_int ... liquid-weighted {...}
```

It reports the following, in kcal/mol and kcal/mol/Å; force errors are per Cartesian component:

- **E and F MAE/RMSE**, for all rows, monomers and dimers.
- **Interaction energy.** E_int = E_AB − E_A − E_B, with all three terms predicted by the model and compared with
  the MP2 E_int from the three labels. The fragments of each dimer are found by hashing their distance vectors
  against all 256 labelled monomers. This is the quantity the ML/MM liquid actually uses, since the ML part
  supplies the dimer interactions.
- **r_COM-binned errors.** E, F and E_int MAE in the bins < 3.5, 3.5–4.5, 4.5–5.5, 5.5–6.5, 6.5–8 and > 8 Å.
- **Liquid-weighted errors.** The binned MAEs weighted by the liquid pair-r_COM histogram (r ≤ 8 Å) of
  equilibrated liquid frames:

  | | <3.5 | 3.5–4.5 | 4.5–5.5 | 5.5–6.5 | 6.5–8 |
  |---|---|---|---|---|---|
  | ACO | 0 | 0.061 | 0.249 | 0.291 | 0.398 |
  | DCM | 0 | 0.102 | 0.215 | 0.242 | 0.441 |

  Every weighted bin holds ≥ 120 test dimers. This turns the NMS test set into an estimate of the error the
  liquid sees, without new QM.
- **Liquid test set.** It replaces the reweighting. It is the only test whose monomers are not shared
  with training.

  `eval_liquid.py` evaluates any checkpoint on it. The label files store dimers and fragments as triples with
  fragments referenced by `uid`, deduplicated across all label files of a molecule. The script therefore predicts
  every fragment once and reports:

  - E_int and **F_int** = F_AB − [F_A; F_B], each with MAE, RMSE, **max |err|** and 99th percentile;
  - the same per r_COM band, including a combined **< 4.5 Å** band;
  - the same split into dimers with MP2 E_int < 10 kcal/mol (the liquid) and the repulsive "wall" (≥ 10 kcal/mol).

  The worst-case column is what predicts MD failures. A model can have a small E_int MAE and still under-predict a
  hard-contact wall by 20 kcal/mol; the July-only ACO models do exactly that on about 1% of the liquid test.

  ```bash
  $PY $REPO/examples/mp2_acodcm/scripts/eval_liquid.py --ckpt work_mp2_acodcm/runs/aco_smoke/aco_smoke_best.json --mol aco
  ```

The notebook `examples/mp2_acodcm/validate_mp2_acodcm.ipynb` runs all checks in one place; edit the paths in its
first cell.

- **Inputs:**
  - keys, units and shapes;
  - the E_ref identity;
  - NaN and duplicate checks;
  - fragment closure;
  - train/valid/test monomer sharing;
  - r_c × orientation coverage;
  - |F| and E_int distributions;
  - identity with the July files.
- **Results:**
  - learning curves;
  - parity plots;
  - r_c-band and liquid-weighted errors;
  - E_int errors;
  - scaling curves with fits;
  - committee spread vs error;
  - a binding curve along a rigid dimer scan.

## 7. Deployment in ML/MM

The exported `<tag>_best.json` is the same portable `{params, config}` JSON that `karml md-system --checkpoint`
and the ML/MM calculators load.

**How the model is used.** The model supplies monomer energies and dimer interactions for pairs inside the ML
handoff region. MM (CGenFF Lennard-Jones and Coulomb) takes over beyond it through the COM switch, which ends
at 7.5 Å here; see [Hybrid potential regions](../hybrid-potential-regions.md). This is why the sampling target
stops at 7.5 Å, and why the liquid-weighted errors use r ≤ 8 Å.

**Before MD, check three things on the checkpoint you will deploy.**

1. **Liquid-weighted E_int and F errors.** Look at them per band, not only overall. Short-range bands (< 4.5 Å)
   dominate the risk.
2. **Smooth, repulsive short-range behaviour.** Check this on a rigid dimer scan (the notebook's binding-curve
   cell) and with a short isolated-monomer NVE. ZBL guards the contact region, but check it.
3. **No holes along the bonds.** Run `karml sample bond-scan` (section 3 (d)); no curve should be flagged. If you
   will run path-integral or hot MD, also run `pimd-beads` or a short hot classical MD on the monomer.

**DCM result.** The final-data DCM models remove the C–H hole:

- the rigid and relaxed scans flag no point on any final-data checkpoint;
- no molecule dissociates in gas-phase PIMD at 600 K or in gas-phase classical MD at 1000 K. Before the stretch
  labels, 4 of 4 PIMD runs and 57 of 64 classical runs dissociated.

The cost is in the liquid. The liquid-test E_int MAE of the 32/1/2 cell rose from about 0.17 kcal/mol (round-1
data) to about 0.23 kcal/mol (final data). The larger 32/2/2 cell gives 0.16–0.21 kcal/mol on the final data.

**Liquid MD.** A periodic ML/MM box follows the [liquid box workflow](../liquid-box-workflow.md); the model-specific
part is only the checkpoint:

```bash
karml md-system --backend pycharmm --ml-potential-mode physnet --mlpot-pbc \
  --checkpoint work_mp2_acodcm/runs/aco_mp2_f32l1t2_scratch/aco_mp2_f32l1t2_scratch_best.json \
  --from-psf box/model.psf --from-crd box/start.crd --skip-cluster-build --box-size 32 --composition ACO:266 \
  --setup pbc_npt --pbc-ensemble npt --md-stages equi --ps-equi 100 --temperature 300 --dt-fs 0.5 \
  --output-dir md_aco_mp2
```

This needs a CHARMM build and a prepared box (PSF/CRD); see the liquid box workflow page. Energies reported by MD
follow the E_ref convention of section 2.3. Because the zero is the MP2 relaxed monomer, a molecule's ML energy is
its MP2 deformation energy. This makes gas-phase references and ΔH_vap bookkeeping straightforward.

## 8. Cheaper models: degree reduction (L = 1 → L = 0)

**What L = 0 removes.** With `max_degree: 0` the e3x messages are purely radial: there are no vector (L = 1)
channels, and the only tensor-product path is (0, 0 → 0). The model is still exactly rotation-invariant, because
it only sees distances. It loses the angular information that L = 1 messages build up over iterations.

**Size and cost.** The scalar-only model has about 35% fewer parameters at the same width: 9,866 vs 15,178 for
ACO 32/0/2 vs 32/1/2. The ML/MM inference proxy (all liquid pairs with r_COM ≤ 8 Å) gets much cheaper. On one RTX
2080 Ti, per ACO frame:

| cell | ms per frame | relative to 32/1/2 |
|---|---|---|
| 32/1/2 | 55 | 1 |
| 32/0/2 | 7.3 | 1/7.6 |
| 64/0/2 | 11.9 | 1/4.6 |
| 128/0/2 | 20 | 1/2.75 |

So 128/0/2 (138k parameters) is still cheaper than 32/1/2.

**Weight transfer from a trained L = 1 parent.** Add L = 0 cells to the scaling grid like any other cell
(`max_degree: 0`). A trained L = 1 model can also be reduced:

```bash
$PY -m karml.models.physnetjax.physnetjax.utils.convert_degree \
    work_mp2_acodcm/runs/aco_smoke/aco_smoke_best.json work_mp2_acodcm/aco_smoke_L0.json --max-degree 0 --natoms 20
```

The converter builds the `max_degree: 0` model with the parent's features, iterations, n_res, basis and cutoff. It
then walks both parameter trees:

- **copied:** embeddings, the even-scalar (`0+`) dense and radial-filter kernels, the readout, ZBL and the energy
  bias;
- **sliced:** the `MessagePass_*/tensor` kernels, down to their (0, 0 → 0) entries;
- **dropped:** the `1-` vector-channel kernels.

It prints the table of actions and asserts every shape.

The child is **not** equivalent to its parent. In L = 1, the scalar channels also receive (1, 1 → 0) contributions,
and those are gone. Zero-shot, a 32/1/2 ACO parent (July test F MAE 0.25) becomes F MAE 9.9 kcal/mol/Å. The
conversion is exact only when all degree > 0 weights vanish; `tests/unit/test_physnet_convert_degree.py` checks that.

Use the child as a warm start for fine-tuning: set `physnet_checkpoint: <child.json>` in a normal training config,
with `max_degree: 0` and `match_checkpoint_architecture: false`.

## 9. Rotation augmentation

**How it works.** `rot_augment: true` (with `rot_perturbation: 1.0` for uniform SO(3)) rotates every training
structure by its own random rotation at every step. One matrix R per structure acts on every vector and tensor label
in the batch:

| label | transformation |
|---|---|
| positions | R·r |
| forces | R·F |
| dipoles `D` | R·D |
| quadrupoles `Q`, (3,3) or flattened (9) | R Q Rᵀ |

Energies are untouched. Rotation is about the origin, which for a translation-invariant model is equivalent to
rotating about the centroid, and padding atoms stay at zero. The tests are in
`tests/unit/test_physnet_rot_augment.py`: distances are preserved, F, D and Q transform correctly, E is unchanged,
the rotations are orthonormal with det +1, and turning augmentation off reproduces the old batches bit for bit.

**When to use it.**

- **Dipole (or any other vector or tensor property) in the loss:** required, for training, validation and test
  alike (`rot_augment: true`, `valid_rot_augment: 4`, and a rotated test of the dipole). Without it, the model only
  learns, and is only scored on, the orientations present in the data. The example eval scripts below score E, F,
  E_int and F_int only, so a dipole test needs its own rotated evaluation (`fixed_rotations`, `rotate_structure_data`).
- **Energy/force-only e3x PhysNet (L = 0 or 1):** optional. These models are invariant (E) and equivariant
  (F = −∇E) by construction. Measured over 100 random rotations of 32 test structures in float32, the largest
  deviations are 4e-4 kcal/mol in E and 1.4e-3 kcal/mol/Å in F, i.e. float noise. Augmentation should therefore change
  accuracy only within seed noise; the A/B runs in the scaling study (`rotaug_*`) check this. Rotated evaluation
  (below) is available as a sanity check.

### 9.1 Rotated validation and test

Both are opt-in (default off) and use fixed rotations, so numbers are comparable between evaluations, runs and
checkpoints. Structure `i` of rotated copy `k` is always rotated by `fixed_rotations(n, k)[i]` from
`karml.utils.rotations` (seed 12345, `fold_in` per copy and per structure index).

- **Validation during training:** `valid_rot_augment: K` in the physnet-train YAML (or `--valid-rot-augment K`).
  The K rotated copies of the validation set are built once at start-up, with the same batch layout as the unrotated
  set; R, F, D and Q are rotated and E is unchanged. Every evaluation logs the unrotated values (`valid_loss`,
  `valid_energy_mae`, `valid_forces_mae`, ...), the mean over copies (`*_rot`) and the max over copies of the per-copy
  value (`*_rot_max`), both in the `[epoch ...]` line and in `<tag>_history.json`. The best checkpoint is selected
  on the rotated mean of the objective (`valid_loss_rot` for the default objective). With K = 0 the validation is
  unchanged.
- **Test:** `eval_run.py --rot K` (July MP2 test, `--sets mp2test mp2valid liquid`) and `eval_liquid.py --rot K`
  (liquid test with E_int and F_int) write a `"rot"` block into the same eval json:
  - `mean` and `max` over copies of every metric;
  - `max_abs_delta`, the largest |rotated − unrotated| per metric;
  - `pred_delta`, the prediction-level check max |E_k − E_0| and max |MᵀF_k − F_0|.

  Every row is rotated independently: a dimer and its fragments get different matrices. This is exact for E_int,
  since E is invariant. F_int is formed from back-rotated forces in the original frame, and its error is then rotated
  with the dimer's matrix.

**Reading a rotated/unrotated discrepancy.** Look at the prediction level and at rotation-invariant metrics first.

- `pred_delta`, E MAE, E_int MAE and every force *RMSE* must agree to float32 noise (about 1e-3 kcal/mol/Å in F,
  1e-4 kcal/mol in E). A larger difference means a component that is not invariant: a non-equivariant head, an
  absolute-frame feature, or a padding or masking bug.
- A per-component force MAE, and a per-component max, legitimately differ by up to a few per cent. The L1 norm of an
  error vector changes under rotation (|M·e|₁ ≠ |e|₁), so when errors are anisotropic in the data frame, the rotated
  MAE is the fair orientation average. This anisotropy is typical of sets generated in a canonical frame, such as the
  July NMS set and the rigid scans. The max over copies of a component maximum swings much more than that, because a
  single large error vector is projected differently.

**Check on the July-data production models.** The check used the L = 1 checkpoints: 2 molecules × 3 seeds, K = 4, CPU,
float32. Values are the max |rotated − unrotated| over the six runs, in kcal/mol and kcal/mol/Å.

| set | E MAE | E_int MAE | F RMSE | F MAE (component) | per-structure max \|ΔE\| / \|ΔF\| |
|---|---|---|---|---|---|
| July test | 4e-6 | 5e-6 | 2e-6 | 1.2e-3 | 3.3e-4 / 1.5e-3 |
| July valid | 5e-6 | 4e-6 | 1e-6 | 1.6e-3 | 3.6e-4 / 1.5e-3 |
| liquid test (F_int RMSE 3e-6, F_int MAE 6e-3) | 5e-6 | 3e-6 | 1e-6 | 5.6e-3 | 3.2e-4 / 2.1e-3 |
| rigid scans, predictions only | – | – | – | – | 5.3e-4 / 5.8e-3 (1.5e-3 without clashes) |

Every invariant quantity agrees to float32 noise, on the canonical-frame sets as well. The component F MAE moves by
at most 0.6 % (July) and 2 % (liquid, where a few large-error vectors dominate). The larger scan force deltas come
only from clash geometries with very large forces, so they are float32 relative noise.
