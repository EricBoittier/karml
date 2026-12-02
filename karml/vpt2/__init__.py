"""Second-order vibrational perturbation theory (VPT2) for karml potentials.

Pure JAX/NumPy: exact cubic and semi-diagonal quartic force constants of karml
ML checkpoints by autodiff in float64, or finite differences of analytic
Hessians/gradients for PySCF references. The VPT2 algebra (chi_ij, Fermi
resonances, GVPT2 polyads, G0) is a vectorised port of pyvpt2 (BSD-3-Clause).

Enable float64 before importing JAX arrays: ``JAX_ENABLE_X64=1``.

>>> from karml.vpt2 import run_vpt2
>>> res = run_vpt2("model_best.json", "molecule.xyz")   # doctest: +SKIP
>>> print(res.table())                                  # doctest: +SKIP
"""

from .algebra import VPT2Algebra, vpt2_algebra
from .harmonic import Harmonic, harmonic_analysis
from .run import VPT2Result, optimize_geometry, run_vpt2

__all__ = [
    "Harmonic",
    "VPT2Algebra",
    "VPT2Result",
    "harmonic_analysis",
    "optimize_geometry",
    "run_vpt2",
    "vpt2_algebra",
]
