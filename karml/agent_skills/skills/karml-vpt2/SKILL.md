---
name: karml-vpt2
description: Compute anharmonic vibrational frequencies of one molecule by second-order vibrational perturbation theory (VPT2) with a karml machine-learned potential or a PySCF reference. Use when the user asks for anharmonic fundamentals, anharmonic constants, Fermi resonances or an anharmonic zero-point energy.
---

# VPT2 with karml

`karml vpt2` returns harmonic frequencies, VPT2 fundamentals (deperturbed DVPT2, with Fermi polyads diagonalised
GVPT2, and without resonance treatment), the anharmonic constants x_ij, the Fermi resonances and the VPT2
zero-point energy. The force constants are derivatives of the model energy in float64.

## Run

```bash
export JAX_PLATFORMS=cpu          # a CPU is enough for small molecules
karml vpt2 --checkpoint model_best.json --xyz molecule.xyz --json vpt2.json
karml vpt2 --checkpoint model_best.json --xyz acetone.xyz --exclude-modes 1,2   # soft torsions kept harmonic
karml vpt2 --pyscf hf/def2-svp --xyz water.xyz                                  # PySCF reference, same code path
```

```python
import jax; jax.config.update("jax_enable_x64", True)   # required: the default path raises without float64
from karml.vpt2 import run_vpt2
res = run_vpt2("model_best.json", "molecule.xyz")
print(res.table())
res.nu_gvpt2, res.chi, res.fermi1, res.fermi2, res.zpe_vpt2
```

The input geometry is in Å. Frequencies, constants and the ZPE are in cm⁻¹.

## Before you trust the numbers

- **Geometry.** VPT2 expands around a minimum of the same potential. Use the geometry optimised with this model,
  and check that there are no unexpected imaginary modes. Imaginary modes are excluded automatically.
- **Large-amplitude modes.** VPT2 fails for near-free rotors such as methyl torsions: their fundamentals can come
  out negative and they create spurious Fermi resonances. Treat them harmonically with `--exclude-modes` (or
  `exclude_below` in Python) and report both the full and the reduced treatment.
- **Masses.** The default is the most abundant isotope, as in Gaussian, CFOUR and Psi4. ORCA uses average masses:
  pass `--masses average` when comparing with ORCA.
- **Which fundamentals.** Say whether a reported value is GVPT2 or DVPT2. They differ where a Fermi resonance acts.
- **Zero-point energy.** `zpe_vpt2` is the resonance-free VPT2 value and matches Gaussian's anharmonic ZPE. The
  deperturbed variant (`zpe_vpt2_deperturbed`, the pyvpt2 convention) can differ by a few cm⁻¹.
- **Close contacts.** The checkpoint provider refuses geometries with a pair distance below 0.65 Å.

## Reporting

Give harmonic and anharmonic values side by side with the mode assignment, name the model checkpoint and the
treatment of excluded modes, and compare with experiment only for fundamentals, not for harmonic frequencies.
A model error and a VPT2 error can cancel: agreement with experiment does not by itself validate the potential.

Check flags against `karml vpt2 --help` for the installed version.
