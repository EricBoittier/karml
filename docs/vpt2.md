# VPT2 anharmonic frequencies

`karml.vpt2` computes second-order vibrational perturbation theory (VPT2) frequencies for a single molecule with a karml
ML potential. The cubic and semi-diagonal quartic force constants are exact JAX derivatives of the model energy in
float64. A PySCF provider gives reference values at HF, DFT or MP2 level with the same code path.

It returns:

- harmonic frequencies,
- VPT2 fundamentals: deperturbed (DVPT2), with the Fermi polyads diagonalised (GVPT2), and with no resonance treatment,
- anharmonic constants x_ij,
- Fermi resonances (type 1, 2ω_i ≈ ω_k; type 2, ω_i + ω_j ≈ ω_k),
- the VPT2 zero-point energy, including the G0 term.

## Usage

```bash
export JAX_PLATFORMS=cpu          # small molecules: CPU is fine
karml vpt2 --checkpoint model_best.json --xyz molecule.xyz --json vpt2.json
karml vpt2 --checkpoint model_best.json --xyz acetone.xyz --exclude-modes 1,2   # methyl torsions harmonic
karml vpt2 --pyscf hf/def2-svp --xyz water.xyz                                  # PySCF reference
```

```python
import jax; jax.config.update("jax_enable_x64", True)
from karml.vpt2 import run_vpt2
res = run_vpt2("model_best.json", "molecule.xyz")      # checkpoint path or a provider object
print(res.table())
res.nu_gvpt2, res.chi, res.fermi1, res.fermi2, res.zpe_vpt2
```

[`examples/vpt2/run_vpt2_example.py`](https://github.com/EricBoittier/karml/blob/main/examples/vpt2/run_vpt2_example.py)
runs an analytic water-like model and, given a checkpoint, a real molecule.

### What `run_vpt2` does

1. Optimises the geometry: BFGS on the provider gradient, then Newton steps with the exact Hessian. The default
   target is max |g| < 1e-8 Eh/bohr; the ML runs below reach 1e-12 to 1e-14 Eh/bohr. The residual gradient is
   reported.
2. Runs a harmonic analysis at the minimum:
   - translations and rotations are projected out of the mass-weighted Hessian;
   - normal modes are taken in the principal-axis frame;
   - the rotational constants and Coriolis ζ are computed there.

   Imaginary modes are reported (`n_imaginary`), as are modes below `low_freq_flag` (200 cm⁻¹).
3. Builds the quartic force field in dimensionless normal coordinates q (x = x₀ + T q, T = M^-1/2 L ω^-1/2):
   - `fd_hessian_richardson` (default for ML): central differences of exact float64 JAX Hessians at ±δ and ±δ/2
     along each mode, combined as (4F(δ/2) − F(δ))/3. This takes 4n Hessians, has an O(δ⁴) error, and at δ = 0.05
     differs from exact autodiff by < 1e-4 cm⁻¹. It needs no third- or fourth-derivative compilation, so a single
     cold run is about 2× faster than `autodiff`.
   - `autodiff`: exact, with no step size. A single nested forward-mode pass per mode, `vmap`ped over modes, gives
     the cubic row φ_e·· and the semi-diagonal quartic φ_··ee together; no Cartesian 3rd/4th-order tensors are
     formed. Compilation (13–22 s on CPU) is done once per architecture and molecule: further checkpoints of the
     same architecture, such as training seeds, reuse it, and then the force field takes 0.05 s (DCM) to 2 s (ACO).
   - `fd_hessian`: central differences of Cartesian Hessians at ±δ along each mode (2n Hessians). δ = 0.05 by
     default, the same as pyvpt2's `DISP_SIZE` and ORCA's `AnharmDisp`. This is the default for PySCF HF/DFT
     (analytic Hessians).
   - `fd_gradient`: gradients at (±1, ±3) single and (±1, ±1) double displacements (4n + 2n(n−1) gradients). This is
     the default for PySCF MP2, which has no analytic Hessian.
4. Evaluates the VPT2 algebra (`karml.vpt2.algebra.vpt2_algebra`), a vectorised JAX port of pyvpt2.

## Units and conventions

| quantity | unit |
|---|---|
| input geometry | Å (XYZ) |
| internal | Hartree, bohr, electron mass (CODATA 2018, full precision in `karml.vpt2.units`) |
| ML energies | eV, E = E_total − n·E_ref, converted to Hartree; the constant offset is irrelevant |
| masses | most-abundant isotope (as Gaussian, CFOUR, Psi4/pyvpt2); `--masses average` matches ORCA's default |
| φ_ijk, φ_iijj, x_ij, frequencies, ZPE | cm⁻¹ (reduced dimensionless normal coordinates, Watson Hamiltonian) |

- **Float64 is the default and is required for the default path.** `run_vpt2`, `vpt2_algebra` and the float64
  providers raise if `jax_enable_x64` is off. See the precision study below for when float32 is enough.
- **PhysNet float32 layers.** PhysNet's `Embed` and output `Dense` layers hard-code `dtype=float32`. With
  `precision="float64"` the checkpoint provider switches the module dtype to float64 while tracing and casts all
  parameters to float64.
  - For autodiff derivatives this promotion changes harmonic frequencies and fundamentals by only ≤ 6e-5 cm⁻¹
    (`precision="mixed"` in the table below), and the cost is not measurable.
  - It does matter for finite differences of energies: the float32 output layer rounds the energy at the 1e-7 eV
    level.
- **ZBL.** The ZBL repulsion term keeps float32 internally, but it is exactly zero beyond its 0.6 Å switching window.
  The provider refuses geometries with a pair distance closer than 0.65 Å.

### ZPE convention

`zpe_vpt2` is the resonance-free VPT2 ZPE, E₀ = G₀ + ½Σω_i + ¼Σ_{i≤j} x_ij, with the full (non-deperturbed) x and G₀.
The resonant denominators cancel between x and G₀, so no Fermi treatment is needed. This matches Gaussian's
`ZPE(anh)` to 5e-4 cm⁻¹. pyvpt2 deperturbs both x and G₀ in the ZPE; that value is kept as `zpe_vpt2_deperturbed`.
It differs by 0.1 cm⁻¹ for DCM (one Fermi resonance) and by up to 2 cm⁻¹ for acetone.

## Caveats

- **Large-amplitude torsions.** VPT2 assumes small displacements around a single minimum. Near-free rotors break it,
  for example acetone's methyl torsions (55 and 81 cm⁻¹ harmonic for the ML model): their "fundamentals" come out at
  −147 and +107 cm⁻¹, and they produce spurious Fermi resonances with the CH stretches.
  - Treat such modes harmonically and decoupled with `exclude_modes` / `--exclude-modes`, or `exclude_below`
    (pyvpt2's `VPT2_OMEGA_THRESH`). They then contribute ½ω to the ZPE.
  - Report both the full and the reduced treatment, and use a hindered-rotor or variational model for the torsions
    themselves.
  - Imaginary modes are always excluded.
- **Fermi resonances.** Detection follows Martin et al. (1995), as in pyvpt2 and Gaussian:
  - type 1: |2ω_i − ω_k| ≤ 200 cm⁻¹ and φ_iik⁴ / (256 Δ³) ≥ 1 cm⁻¹;
  - type 2: |ω_i + ω_j − ω_k| ≤ 200 cm⁻¹ and φ_ijk⁴ / (64 Δ³) ≥ 1 cm⁻¹.

  DVPT2 removes the resonant terms. GVPT2 diagonalises the polyads, with couplings φ_iik/4 and φ_ijk/(2√2). GVPT2 is
  what Gaussian's `freq=anharmonic` prints. Darling–Dennison (1–1, 2–2) resonances are not treated.
- **Degenerate modes.** Linear molecules and symmetric tops with degenerate modes are not supported, except
  diatomics, which have a single non-degenerate mode. The algebra is the asymmetric-top, non-degenerate case.
- **Finite-difference step sizes** (PySCF and the optional `fd_hessian` route for ML):
  - δ = 0.05 reduced units is a compromise between truncation error, O(δ²), and SCF/CP-SCF noise.
  - Converge the SCF tightly; PySCFProvider uses `conv_tol` 1e-11.
  - `force_field["max_cubic_route_diff_Eh"]` reports the disagreement between the independent finite-difference
    routes to the same φ_ijk (pyvpt2's `check_cubic`).
  - For the ML models, FD of exact Hessians converges to exact autodiff as δ² (table below). At δ = 0.05 the
    differences are ≤ 0.21 cm⁻¹ in the fundamentals and ≤ 0.17 cm⁻¹ in x_ij. The largest errors are in φ_iiii of
    the C–H stretches.

| δ (reduced) | DCM max Δν | DCM max Δx_ij | DCM max Δφ_iijj | ACO max Δν | ACO max Δx_ij | ACO max Δφ_iijj |
|---|---|---|---|---|---|---|
| 0.1 | 0.846 | 0.695 | 4.01 | 0.405 | 0.335 | 0.92 |
| 0.05 | 0.212 | 0.174 | 1.00 | 0.101 | 0.084 | 0.23 |
| 0.025 | 0.053 | 0.044 | 0.25 | 0.025 | 0.021 | 0.06 |
| 0.0125 | 0.013 | 0.011 | 0.06 | 0.006 | 0.005 | 0.01 |

Differences (cm⁻¹) of FD-of-exact-Hessians from exact autodiff on the ML PES (prod s1; ACO with torsions excluded). The error falls by 4× per halving of δ (O(δ²) truncation).
- **ML higher derivatives.** The models are trained on energies and forces, so harmonic frequencies can match MP2
  closely while cubic and quartic constants are less constrained. The seed spread of the VPT2 fundamentals below
  (up to 40 cm⁻¹ for C–H stretches) is a direct measure of this.

## Validation

Four checks, plus the exact Morse-oscillator test in `tests/unit/test_vpt2.py`.

1. **Shared force field through pyvpt2's own algebra.**
   - pyvpt2 (commit ab6b5b8d) imports Psi4 at module level. Instead of installing Psi4, karml force fields were fed to
     `pyvpt2.vpt2.process_vpt2` with a minimal Psi4 stub that only provides a molecule's inertia tensor and rotor
     type; no Psi4 computation is involved.
   - Agreement is at machine precision:

| force field | Fermi resonances (karml / pyvpt2) | max Δν DVPT2 | max Δν GVPT2 | max Δx_ij | ΔZPE (deperturbed) |
|---|---|---|---|---|---|
| H2O HF/def2-SVP (PySCF FD-Hessian force field) | 0 / 0 | 8e-09 | 8e-09 | 2e-08 | 7e-09 |
| DCM HF/def2-SVP (PySCF FD-Hessian force field) | 1 / 1 | 1e-09 | 1e-09 | 2e-09 | 2e-10 |
| DCM ML (prod s1, autodiff force field) | 1 / 1 | 1e-09 | 1e-09 | 2e-09 | 2e-10 |
| ACO ML (prod s1, all 24 modes) | 15 / 15 | 6e-09 | 6e-09 | 8e-09 | 5e-09 |
| ACO ML (prod s1, torsions excluded) | 7 / 7 | 6e-10 | 6e-10 | 4e-10 | 5e-10 |

All differences in cm⁻¹ (Fermi count: type 1 + 2 × type 2 entries).

2. **Gaussian 16 (`freq=anharmonic`, GVPT2).**
   - (a) Same electronic structure (HF/def2-SVP), each code with its own FD scheme.
   - (b) Gaussian's printed reduced cubic and quartic constants fed through karml's algebra: a shared force field.
   - (c) Gaussian driven through `External=` by the same ML checkpoint as karml (DCM, prod s1), which tests
     karml's exact-derivative path against Gaussian's FD of the same PES.
   - In (b) the residual is the 5-decimal printing of Gaussian's constants.
   - Gaussian and karml detect the same resonance (2ν(CH₂ scissor) ≈ ν(CH₂ s-stretch)) and give the same GVPT2 shift.
   - The 0.8 cm⁻¹ in (c) is the size of the FD error that karml's own scheme shows at δ ≈ 0.1. Exact autodiff
     removes it.

| test | max Δω | max Δν (GVPT2) | max Δx_ij | ΔZPE |
|---|---|---|---|---|
| (a) H2O HF/def2-SVP: Gaussian vs karml+PySCF, end to end | 0.0012 | 0.15 | 0.16 | 0.04 |
| (b) H2O HF/def2-SVP: Gaussian force constants through karml algebra | – | 0.0007 | 0.0002 | 0.0001 |
| (a) DCM HF/def2-SVP: Gaussian vs karml+PySCF, end to end | 0.0077 | 0.03 | 0.07 | -0.01 |
| (b) DCM HF/def2-SVP: Gaussian force constants through karml algebra | – | 0.0007 | 0.0003 | 0.0004 |
| (c) DCM ML PES (prod s1): Gaussian External (FD of model Hessians) vs karml autodiff | 0.0004 | 0.79 | 0.68 | 0.35 |
| (b) DCM ML PES (prod s1): Gaussian force constants through karml algebra | – | 0.0004 | 0.0000 | -0.0005 |

All differences in cm⁻¹. ΔZPE is karml `zpe_vpt2` − Gaussian `ZPE(anh)`. With pyvpt2's deperturbed ZPE the (b) DCM rows differ by 0.10 cm⁻¹ instead.

3. **ORCA 6.0.1 (`! VPT2`, H₂O HF/def2-SVP).**
   - ORCA's VPT2 module ran only as a separate job on a pre-optimised geometry: `! VPT2` with no `Opt` and no
     `AnFreq`. Combined with `Opt` it was silently skipped.
   - Against karml + PySCF the fundamentals agree to ≤ 0.18 cm⁻¹ and x_ij to ≤ 0.16 cm⁻¹. The residual is the
     difference between the two programs' finite-difference Hessians and optimised geometries.
   - ORCA's printed "zero-point ro-vibrational energy" adds a ro-vibrational correction of 3.46 cm⁻¹ in place of
     G0, so it is 2.5 cm⁻¹ above the G0-based value (5002.07 against 4999.56 cm⁻¹). Its harmonic + anharmonic part
     plus karml's G0 (1.01 cm⁻¹) gives 4999.62 cm⁻¹.
4. **Harmonic check.** karml's harmonic analysis of ORCA's RI-MP2 `.hess` reproduces ORCA's printed frequencies to
   0.01 cm⁻¹ when ORCA's average masses are used.

Not used:

- SPECTRO (ntBre/spectro, a Rust translation of the Fortran code) has no licence file, so it was not built or run.
- CFOUR, Molpro VPT2/VCI and GAMESS VSCF were not attempted.

## Example: acetone and dichloromethane monomers (RI-MP2/def2-TZVP-trained PhysNet)

Setup:

- Models: three seeds (s0–s2) of the `prod_*_f32l1t2_nall` PhysNet models trained on RI-MP2/def2-TZVP energies and
  forces.
- Starting geometries: the RI-MP2 minima.
- RI-MP2 harmonic frequencies: recomputed from ORCA's NumFreq Hessians with isotope masses. ORCA's own average-mass
  values are 0–2 cm⁻¹ lower, for example Cl modes in DCM.
- Mode matching: ML and MP2 modes are matched by eigenvector overlap (Hungarian assignment after a Kabsch alignment).
- Symmetry labels: C2v, with B2 symmetric in the heavy-atom plane (Shimanouchi's convention for both molecules).
- Experimental fundamentals: as listed by the NIST CCCBDB (T. Shimanouchi, *Tables of Molecular Vibrational
  Frequencies*, NSRDS-NBS 39, 1972; acetone torsions from Smeyers et al. 1993), in the CCCBDB B1/B2 convention.
  - Shimanouchi's selected values are gas-phase IR/Raman, except acetone ν(CH₃ rock, A1) 1066 cm⁻¹ (liquid Raman)
    and DCM 758 cm⁻¹ (liquid IR).
  - Acetone's A2 CH₃ modes are IR and Raman inactive. Shimanouchi gives calculated values for them, shown in
    parentheses and not used in differences.
  - Values are assigned to the ML modes within each irrep by frequency order.

Columns: "GVPT2" is the s1 model; "seed sd" is the standard deviation of GVPT2 over s0–s2. All values in cm⁻¹.

### RI-MP2 VPT2 reference

The ML anharmonicity is compared at the training level of theory. RI-MP2/def2-TZVP (frozen core, def2-TZVP/C) with
RI-JK (def2/JK, no COSX grid, so the gradients are smooth to 1e-12 Eh/bohr) and VeryTightSCF, run in ORCA 6.1.
The workflow:

1. Start from the RI-MP2 minima used for the training labels and re-optimise with VeryTightOpt.
2. Compute the harmonic Hessian with NumFreq (central differences, 0.005 bohr).
3. Take the cubic and semi-diagonal quartic constants from analytic RI-MP2 gradients at normal-mode displacements,
   using karml's `fd_gradient` scheme with δ = 0.05. That is 181 gradients for DCM and 1013 for ACO (22 active
   modes), run as independent jobs.
4. Run the VPT2 algebra in karml.

ORCA 6.1's own VPT2 module cannot be used at this level: it needs analytic Hessians, and ORCA 6.1 stops with "The
MP2 analytic Hessian has been removed".

The tables give the VPT2 anharmonic shift ν − ω per mode, GVPT2, cm⁻¹. ML shifts are for the prod models (s1, and
mean ± sd over s0–s2), with modes matched by eigenvector overlap.

### Dichloromethane

| # | C2v | mode | RI-MP2 harm. | ML harm. | ML−MP2 | ML DVPT2 | ML GVPT2 | seed sd (GVPT2) | exp. | GVPT2−exp. | Fermi / flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A1 | CCl2 scissor | 289.5 | 289.4 | -0.1 | 287.7 | 287.7 | 0.3 | 282 | 5.7 |  |
| 2 | A1 | CCl2 s-str | 739.8 | 738.1 | -1.8 | 733.5 | 733.5 | 2.5 | 717 | 16.5 |  |
| 3 | B2 | CCl2 a-str | 792.3 | 791.7 | -0.6 | 776.4 | 776.4 | 1.9 | 758 | 18.4 |  |
| 4 | B1 | CH2 rock | 923.6 | 920.7 | -2.9 | 907.4 | 907.4 | 4.9 | 898 | 9.4 |  |
| 5 | A2 | CH2 twist | 1205.6 | 1212.3 | 6.7 | 1160.7 | 1160.7 | 4.5 | 1153 | 7.7 |  |
| 6 | B2 | CH2 wag | 1314.1 | 1314.4 | 0.3 | 1282.0 | 1282.0 | 6.6 | 1268 | 14.0 |  |
| 7 | A1 | CH2 scissor | 1491.4 | 1490.9 | -0.5 | 1456.0 | 1456.0 | 1.7 | 1467 | -11.0 | 2v7~v8 |
| 8 | A1 | CH2 s-str | 3144.2 | 3143.1 | -1.0 | 3046.1 | 3063.3 | 25.9 | 2999 | 64.3 | 2v7~v8 |
| 9 | B1 | CH2 a-str | 3226.6 | 3224.7 | -1.9 | 3098.4 | 3098.4 | 39.5 | 3040 | 58.4 |  |

| # | C2v | mode | MP2 harm. | MP2 GVPT2 | MP2 shift | ML shift (s1) | ML shift mean ± sd (3 seeds) | ML − MP2 shift | exp. | MP2 GVPT2 − exp. | ML GVPT2 − exp. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A1 | CCl2 scissor | 289.3 | 286.5 | -2.8 | -1.7 | -2.2 ± 0.6 | 1.1 | 282 | 4.5 | 5.7 |
| 2 | A1 | CCl2 s-str | 739.8 | 728.1 | -11.7 | -4.6 | -7.9 ± 3.2 | 7.1 | 717 | 11.1 | 16.5 |
| 3 | B2 | CCl2 a-str | 793.1 | 774.3 | -18.8 | -15.2 | -17.8 ± 2.7 | 3.5 | 758 | 16.3 | 18.4 |
| 4 | B1 | CH2 rock | 921.9 | 908.3 | -13.6 | -13.3 | -10.3 ± 5.8 | 0.4 | 898 | 10.3 | 9.4 |
| 5 | A2 | CH2 twist | 1204.8 | 1176.8 | -28.0 | -51.6 | -50.5 ± 5.7 | -23.5 | 1153 | 23.8 | 7.7 |
| 6 | B2 | CH2 wag | 1314.2 | 1286.1 | -28.1 | -32.4 | -23.1 ± 8.6 | -4.4 | 1268 | 18.1 | 14.0 |
| 7 | A1 | CH2 scissor | 1490.9 | 1449.1 | -41.8 | -34.9 | -33.8 ± 2.3 | 6.9 | 1467 | -17.9 | -11.0 |
| 8 | A1 | CH2 s-str | 3144.5 | 3026.1 | -118.4 | -79.9 | -108.6 ± 28.9 | 38.6 | 2999 | 27.1 | 64.3 |
| 9 | B1 | CH2 a-str | 3227.5 | 3082.5 | -145.1 | -126.3 | -149.5 ± 45.7 | 18.8 | 3040 | 42.5 | 58.4 |

### Acetone (methyl torsions treated harmonically)

The ML minimum is C2: the methyl groups are rotated by 8–18° from the eclipsed C2v structure, depending on the seed.
The C2v labels therefore come from the dominant character. The RI-MP2 structure (`aco_mono_fc`) is the near-C2v
stationary point with a −13.7 cm⁻¹ torsion. The two torsions are the only modes where ML and MP2 harmonic
frequencies differ by more than 20 cm⁻¹. With all modes in VPT2, the torsion "fundamentals" are −147 and +107 cm⁻¹,
and the C=O stretch is unchanged (1726.7 cm⁻¹).

| # | C2v | mode | RI-MP2 harm. | ML harm. | ML−MP2 | ML DVPT2 | ML GVPT2 | seed sd (GVPT2) | exp. | GVPT2−exp. | Fermi / flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | torsion | -13.7 | 55.0 | 68.7 | 55.0 | 55.0 | 21.8 | 77 | -22.0 | harmonic only; **ML−MP2 > 20** |
| 2 | B1 | torsion | 140.0 | 80.8 | -59.2 | 80.8 | 80.8 | 13.6 | 125 | -44.2 | harmonic only; **ML−MP2 > 20** |
| 3 | A1 | CCC bend | 379.3 | 379.0 | -0.3 | 380.9 | 380.9 | 2.1 | 385 | -4.1 | v3+v10~v17; v3+v9~v14 |
| 4 | B1 | CO op-bend | 488.0 | 482.4 | -5.7 | 478.5 | 478.5 | 1.3 | 484 | -5.5 |  |
| 5 | B2 | CO ip-bend | 533.5 | 532.2 | -1.3 | 532.7 | 532.7 | 3.6 | 530 | 2.7 |  |
| 6 | A1 | CC s-str | 805.8 | 800.7 | -5.1 | 791.3 | 791.3 | 7.8 | 777 | 14.3 |  |
| 7 | A2 | CH3 rock | 889.8 | 891.8 | 1.9 | 864.8 | 864.8 | 8.7 | (877) |  |  |
| 8 | B2 | CH3 rock | 899.7 | 904.9 | 5.2 | 886.1 | 886.1 | 9.1 | 891 | -4.9 |  |
| 9 | A1 | CH3 rock | 1086.1 | 1085.6 | -0.5 | 1063.0 | 1063.0 | 7.1 | 1066 | -3.0 | v3+v9~v14 |
| 10 | B1 | CH3 rock | 1121.6 | 1119.4 | -2.2 | 1090.3 | 1090.3 | 4.8 | 1091 | -0.7 | v3+v10~v17 |
| 11 | B2 | CC a-str | 1253.7 | 1253.3 | -0.4 | 1220.8 | 1220.8 | 3.8 | 1216 | 4.8 |  |
| 12 | A1 | CH3 s-def | 1393.6 | 1393.0 | -0.7 | 1339.1 | 1339.1 | 14.0 | 1364 | -24.9 |  |
| 13 | B2 | CH3 s-def | 1401.5 | 1405.2 | 3.7 | 1351.9 | 1351.9 | 12.4 | 1364 | -12.1 |  |
| 14 | A1 | CH3 d-def | 1485.8 | 1480.9 | -4.9 | 1429.7 | 1425.1 | 11.0 | 1435 | -9.9 | v3+v9~v14; MP2 overlap 0.89 |
| 15 | B2 | CH3 d-def | 1477.5 | 1481.9 | 4.4 | 1437.0 | 1437.0 | 3.5 | 1410 | 27.0 |  |
| 16 | A2 | CH3 d-def | 1481.0 | 1489.8 | 8.7 | 1435.7 | 1435.7 | 5.2 | (1426) |  | v16+v17~v19; MP2 overlap 0.89 |
| 17 | B1 | CH3 d-def | 1504.8 | 1504.2 | -0.6 | 1444.7 | 1441.7 | 7.5 | 1454 | -12.3 | 2v17~v20; v16+v17~v19; v3+v10~v17 |
| 18 | A1 | C=O str | 1766.2 | 1762.4 | -3.8 | 1726.6 | 1726.6 | 5.8 | 1731 | -4.4 |  |
| 19 | B2 | CH3 s-str | 3067.4 | 3063.3 | -4.2 | 2989.0 | 2996.1 | 25.0 | 2937 | 59.1 | v16+v17~v19 |
| 20 | A1 | CH3 s-str | 3072.3 | 3070.6 | -1.7 | 2988.4 | 2993.3 | 20.1 | 2937 | 56.3 | 2v17~v20 |
| 21 | A2 | CH3 d-str | 3149.0 | 3148.9 | -0.2 | 3033.2 | 3033.2 | 8.1 | (2963) |  |  |
| 22 | B1 | CH3 d-str | 3154.9 | 3151.7 | -3.1 | 3039.7 | 3039.7 | 12.4 | 2972 | 67.7 |  |
| 23 | B2 | CH3 d-str | 3197.6 | 3194.6 | -3.1 | 3080.7 | 3080.7 | 11.5 | 3019 | 61.7 |  |
| 24 | A1 | CH3 d-str | 3198.6 | 3195.6 | -3.1 | 3084.6 | 3084.6 | 13.5 | 3019 | 65.6 |  |

| # | C2v | mode | MP2 harm. | MP2 GVPT2 | MP2 shift | ML shift (s1) | ML shift mean ± sd (3 seeds) | ML − MP2 shift | exp. | MP2 GVPT2 − exp. | ML GVPT2 − exp. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | torsion | -26.2 |  |  |  |  |  | 77 |  | -22.0 |
| 2 | B1 | torsion | 138.9 |  |  |  |  |  | 125 |  | -44.2 |
| 3 | A1 | CCC bend | 378.2 | 379.3 | 1.1 | 1.9 | 5.3 ± 3.5 | 0.9 | 385 | -5.7 | -4.1 |
| 4 | B1 | CO op-bend | 487.8 | 484.0 | -3.8 | -3.9 | -0.9 ± 3.1 | -0.1 | 484 | 0.0 | -5.5 |
| 5 | B2 | CO ip-bend | 533.9 | 531.5 | -2.4 | 0.5 | 2.4 ± 4.7 | 2.9 | 530 | 1.5 | 2.7 |
| 6 | A1 | CC s-str | 806.1 | 789.6 | -16.5 | -9.4 | -15.8 ± 8.2 | 7.0 | 777 | 12.6 | 14.3 |
| 7 | A2 | CH3 rock | 890.5 | 869.6 | -20.9 | -27.0 | -20.8 ± 9.0 | -6.1 | (877) |  |  |
| 8 | B2 | CH3 rock | 899.6 | 878.3 | -21.3 | -18.9 | -9.9 ± 8.9 | 2.4 | 891 | -12.7 | -4.9 |
| 9 | A1 | CH3 rock | 1085.8 | 1062.2 | -23.6 | -22.6 | -14.1 ± 7.9 | 1.0 | 1066 | -3.8 | -3.0 |
| 10 | B1 | CH3 rock | 1121.0 | 1094.6 | -26.5 | -29.2 | -23.0 ± 5.4 | -2.7 | 1091 | 3.6 | -0.7 |
| 11 | B2 | CC a-str | 1253.9 | 1220.8 | -33.2 | -32.5 | -30.2 ± 2.1 | 0.7 | 1216 | 4.8 | 4.8 |
| 12 | A1 | CH3 s-def | 1392.9 | 1358.1 | -34.8 | -53.9 | -38.9 ± 15.1 | -19.1 | 1364 | -5.9 | -24.9 |
| 13 | B2 | CH3 s-def | 1401.4 | 1364.8 | -36.6 | -53.3 | -39.4 ± 12.4 | -16.7 | 1364 | 0.8 | -12.1 |
| 14 | A1 | CH3 d-def | 1485.9 | 1429.8 | -56.1 | -55.8 | -50.2 ± 6.3 | 0.3 | 1435 | -5.2 | -9.9 |
| 15 | B2 | CH3 d-def | 1477.4 | 1434.0 | -43.5 | -44.9 | -43.7 ± 4.9 | -1.5 | 1410 | 24.0 | 27.0 |
| 16 | A2 | CH3 d-def | 1481.0 | 1438.7 | -42.3 | -54.1 | -48.4 ± 10.0 | -11.8 | (1426) |  |  |
| 17 | B1 | CH3 d-def | 1504.6 | 1453.5 | -51.1 | -62.5 | -53.8 ± 8.4 | -11.4 | 1454 | -0.5 | -12.3 |
| 18 | A1 | C=O str | 1766.2 | 1720.4 | -45.9 | -35.8 | -40.4 ± 6.0 | 10.1 | 1731 | -10.6 | -4.4 |
| 19 | B2 | CH3 s-str | 3068.4 | 2962.8 | -105.6 | -67.2 | -91.5 ± 27.3 | 38.4 | 2937 | 25.8 | 59.1 |
| 20 | A1 | CH3 s-str | 3072.8 | 2965.7 | -107.0 | -77.3 | -91.0 ± 22.6 | 29.7 | 2937 | 28.7 | 56.3 |
| 21 | A2 | CH3 d-str | 3149.2 | 3003.1 | -146.0 | -115.6 | -126.1 ± 9.1 | 30.4 | (2963) |  |  |
| 22 | B1 | CH3 d-str | 3155.0 | 3009.1 | -145.9 | -112.0 | -127.0 ± 13.1 | 33.9 | 2972 | 37.1 | 67.7 |
| 23 | B2 | CH3 d-str | 3198.1 | 3052.9 | -145.2 | -113.9 | -123.9 ± 12.6 | 31.3 | 3019 | 33.9 | 61.7 |
| 24 | A1 | CH3 d-str | 3199.0 | 3052.9 | -146.1 | -111.0 | -126.8 ± 15.8 | 35.1 | 3019 | 33.9 | 65.6 |

### C–H stretches: model vs MP2 anharmonicity

| molecule | mode | MP2 harm. | MP2 shift | ML shift mean ± sd | ML/MP2 shift ratio | MP2 GVPT2 | ML GVPT2 (s1) | exp. |
|---|---|---|---|---|---|---|---|---|
| DCM | A1 CH2 s-str | 3144.5 | -118.4 | -108.6 ± 28.9 | 0.92 | 3026.1 | 3063.3 | 2999 |
| DCM | B1 CH2 a-str | 3227.5 | -145.1 | -149.5 ± 45.7 | 1.03 | 3082.5 | 3098.4 | 3040 |
| ACO | B2 CH3 s-str | 3068.4 | -105.6 | -91.5 ± 27.3 | 0.87 | 2962.8 | 2996.1 | 2937 |
| ACO | A1 CH3 s-str | 3072.8 | -107.0 | -91.0 ± 22.6 | 0.85 | 2965.7 | 2993.3 | 2937 |
| ACO | A2 CH3 d-str | 3149.2 | -146.0 | -126.1 ± 9.1 | 0.86 | 3003.1 | 3033.2 | (2963) |
| ACO | B1 CH3 d-str | 3155.0 | -145.9 | -127.0 ± 13.1 | 0.87 | 3009.1 | 3039.7 | 2972 |
| ACO | B2 CH3 d-str | 3198.1 | -145.2 | -123.9 ± 12.6 | 0.85 | 3052.9 | 3080.7 | 3019 |
| ACO | A1 CH3 d-str | 3199.0 | -146.1 | -126.8 ± 15.8 | 0.87 | 3052.9 | 3084.6 | 3019 |

### Zero-point energies

| system | model | ZPE harm. | ZPE VPT2 (incl. G0) | G0 |
|---|---|---|---|---|
| DCM, prod | s1 | 6562.7 | 6493.7 | 5.5 |
| DCM, prod | s0 | 6562.6 | 6493.4 | 3.4 |
| DCM, prod | s2 | 6572.2 | 6466.4 | -1.3 |
| DCM, prod | **RI-MP2** | 6563.0 | 6479.8 | -2.0 |
| DCM, r1 | s0 | 6562.5 | 6478.8 | 1.8 |
| DCM, r1 | s1 | 6562.4 | 6489.9 | 3.2 |
| DCM, r1 | s2 | 6561.7 | 6486.0 | 1.6 |
| ACO, all modes | s1 | 18463.6 | 18230.9 | 5.4 |
| ACO, all modes | s0 | 18465.0 | 18194.6 | 7.2 |
| ACO, all modes | s2 | 18501.7 | 18256.8 | 15.2 |
| ACO, torsions harmonic | s1 | 18463.6 | 18254.7 | 28.5 |
| ACO, torsions harmonic | s0 | 18465.0 | 18241.2 | 27.0 |
| ACO, torsions harmonic | s2 | 18501.7 | 18294.2 | 34.1 |
| ACO, torsions harmonic | **RI-MP2** | 18473.8 | 18232.1 | 32.1 |

### Speed

CPU only, 8 threads, float64, on a shared 32-core workstation. The load average was 28–36 during these
measurements, so absolute times are inflated and noisy. No GPU was available, either on the workstation or on the
CPU cluster, so GPU was not timed.

One cold `run_vpt2` per process (prod s1):

| molecule | force field | cold total (s) | optimise | Hessian | force field | algebra | max Δν vs exact (cm⁻¹) | load avg |
|---|---|---|---|---|---|---|---|---|
| DCM | autodiff δ=0.05 | 33.3 | 7.2 | 4.8 | 20.61 | 0.66 | 3e-12 | 32 |
| DCM | fd_hessian_richardson δ=0.05 | 12.2 | 6.7 | 4.7 | 0.20 | 0.57 | 5e-05 | 33 |
| DCM | fd_hessian_richardson δ=0.025 | 12.4 | 7.0 | 4.7 | 0.20 | 0.50 | 3e-06 | 33 |
| DCM | fd_hessian δ=0.0125 | 11.8 | 6.6 | 4.5 | 0.11 | 0.52 | 1e-02 | 31 |
| ACO | autodiff δ=0.05 | 33.7 | 6.6 | 4.4 | 21.85 | 0.84 | 3e-12 | 32 |
| ACO | fd_hessian_richardson δ=0.05 | 14.9 | 6.6 | 4.8 | 2.81 | 0.65 | 3e-06 | 32 |
| ACO | fd_hessian_richardson δ=0.025 | 14.8 | 6.6 | 4.8 | 2.77 | 0.65 | 2e-07 | 29 |
| ACO | fd_hessian δ=0.0125 | 13.1 | 6.4 | 4.7 | 1.42 | 0.62 | 6e-03 | 28 |

The default (Richardson FD) cold run takes 12–15 s, against 33 s for autodiff and 28–30 s for the previous
version. About 7 s of the cold run is the geometry optimisation, including compiling `value_and_grad`, and about 5 s
is compiling the Hessian.

Several checkpoints of the same architecture in one process reuse the compiled functions:

| molecule | default (Richardson FD) cold, first seed (s) | default, further seeds (s) | autodiff force field cold / warm (s) | Hessian cold / warm (s) |
|---|---|---|---|---|
| DCM | 15.1 | 0.2, 0.2 | 21.8 / 0.09 | 6.6 / 0.007 |
| ACO | 14.1 | 19.7, 3.0 | 25.8 / 2.14 | 5.8 / 0.040 |

Further seeds take 0.2 s (DCM) and about 3 s (ACO). The 19.7 s ACO value is one run under heavy CPU contention.

### Precision study

Which precision is needed?

| variant | DCM max Δω | DCM max Δx | DCM max Δν | DCM ΔZPE | ACO max Δω | ACO max Δx | ACO max Δν | ACO ΔZPE |
|---|---|---|---|---|---|---|---|---|
| mixed (float64 coords/params, PhysNet layers left float32), autodiff | 1.9e-05 | 1.2e-13 | 1.9e-05 | 3.8e-05 | 5.5e-05 | 1.8e-12 | 5.5e-05 | 3.2e-04 |
| float32 model (x64 on, partly promoted), autodiff, float64 algebra | 4.5e-04 | 2.9e-04 | 5.8e-04 | 3.5e-04 | 1.5e-03 | 4.8e-04 | 7.8e-04 | 2.6e-03 |
| float32 model + float32 Hessian/force constants/algebra, autodiff | 4.5e-04 | 3.2e-04 | 6.8e-04 | 2.5e-04 | 1.5e-03 | 4.7e-04 | 7.4e-04 | 2.4e-03 |
| pure float32 model and derivatives (x64 off), autodiff, float64 algebra | 2.3e-03 | 4.6e-03 | 0.01 | 5.9e-03 | 2.1e-03 | 1.1e-03 | 3.3e-03 | 5.6e-03 |
| float64 FD of Hessians, step=0.0125 | 0.0e+00 | 0.01 | 0.01 | 7.0e-03 | 0.0e+00 | 5.2e-03 | 6.3e-03 | 6.0e-03 |
| float64 FD of Hessians, step=0.025 | 0.0e+00 | 0.04 | 0.05 | 0.03 | 0.0e+00 | 0.02 | 0.03 | 0.02 |
| float64 FD of Hessians, step=0.05 | 0.0e+00 | 0.17 | 0.21 | 0.11 | 0.0e+00 | 0.08 | 0.10 | 0.10 |
| float64 FD of Hessians, step=0.1 | 0.0e+00 | 0.69 | 0.85 | 0.45 | 0.0e+00 | 0.33 | 0.41 | 0.38 |
| float64 FD of Hessians, step=0.2 | 0.0e+00 | 2.75 | 3.34 | 1.79 | 0.0e+00 | 1.34 | 1.62 | 1.54 |
| pure float32 FD of Hessians, step=0.0125 | 2.3e-03 | 2.96 | 5.92 | 4.83 | 2.1e-03 | 9.60 | 63.88 | 164.36 |
| pure float32 FD of Hessians, step=0.025 | 2.3e-03 | 1.12 | 1.67 | 1.19 | 2.1e-03 | 2.75 | 19.77 | 38.12 |
| pure float32 FD of Hessians, step=0.05 | 2.3e-03 | 0.27 | 0.26 | 0.15 | 2.1e-03 | 0.72 | 5.26 | 10.43 |
| pure float32 FD of Hessians, step=0.1 | 2.3e-03 | 0.65 | 0.87 | 0.33 | 2.1e-03 | 0.32 | 1.32 | 3.39 |
| pure float32 FD of Hessians, step=0.2 | 2.3e-03 | 2.73 | 3.37 | 1.79 | 2.1e-03 | 1.32 | 1.66 | 2.25 |

Maximum absolute differences (cm⁻¹) from float64 exact autodiff, prod s1 models at the same float64 geometry; ACO with torsions excluded; ν are DVPT2 fundamentals, ZPE resonance-free.

- **Autodiff is insensitive to precision.**
  - Float32 model evaluation, even with x64 off entirely, changes harmonic frequencies, x_ij, fundamentals and
    the ZPE by ≤ 0.011 cm⁻¹.
  - A float32 VPT2 algebra adds nothing measurable.
  - Float32 does not speed up the CPU runs (same wall time within noise).
- **Finite differences of Hessians need float64.**
  - With float32 Hessians the error is rounding noise amplified by 1/δ². It is at least 0.26 cm⁻¹ (DCM) and
    1.3 cm⁻¹ (ACO) at the best step, and up to 64 cm⁻¹ in ν and 164 cm⁻¹ in the ZPE at δ = 0.0125. The ACO ZPE
    sums many noisy φ_iijj.
  - With float64 the FD error is pure O(δ²) truncation (0.1–0.2 cm⁻¹ at δ = 0.05). Richardson extrapolation
    removes it.
- **The geometry optimisation needs float64.** Float32 gradients carry about 1e-7 Eh/bohr of noise, above the
  1e-8 Eh/bohr target.

Recommendation, which is also the default: float64 everywhere, with Richardson FD of exact Hessians. Float32
(`--precision float32`) is adequate only with `--force-field autodiff` at a geometry optimised in float64; it is
tested in `tests/unit/test_vpt2.py::test_precision_guard`.

## References

- P. M. Nelson, C. D. Sherrill, pyVPT2, <https://github.com/philipmnel/pyvpt2> (BSD-3-Clause). The x_ij, G0, Fermi
  and polyad code of `karml.vpt2.algebra` is a vectorised translation; see `THIRD_PARTY_NOTICES.md`.
- V. Barone, *J. Chem. Phys.* **122**, 014108 (2005), GVPT2.
- J. M. L. Martin, T. J. Lee, P. R. Taylor, J.-P. François, *J. Chem. Phys.* **103**, 2589 (1995), Fermi-resonance
  criterion.
- D. A. Clabo, W. D. Allen, R. B. Remington, Y. Yamaguchi, H. F. Schaefer, *Chem. Phys.* **123**, 187 (1988); M. S.
  Schuurman, W. D. Allen, H. F. Schaefer, *J. Comput. Chem.* **26**, 1106 (2005), the VPT2 ZPE and G0.
