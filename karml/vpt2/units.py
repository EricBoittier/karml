"""Constants and masses for the VPT2 module (CODATA 2018, full precision).

Internal working units are atomic units: Hartree, bohr, electron mass.
Public inputs/outputs use Angstrom, amu and cm^-1.

``karml.data.units`` rounds some factors to 6 digits, which is fine for MD but
not for finite-difference quartic force fields; this module keeps its own
full-precision values.
"""

from __future__ import annotations

import numpy as np

# CODATA 2018
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
HARTREE_TO_WAVENUMBER = 219474.6313632  # cm^-1
WAVENUMBER_TO_HARTREE = 1.0 / HARTREE_TO_WAVENUMBER
AMU_TO_ME = 1822.888486209  # atomic mass constant / electron mass
# B[cm^-1] = h / (8 pi^2 c I); in atomic units B[Eh] = 1 / (2 I[me bohr^2])
WAVENUMBER_TO_KCAL_MOL = 0.0028591441663694

# Most abundant isotope masses (amu), AME2016 / NIST. This matches the default
# of Gaussian, Psi4/pyvpt2 and CFOUR. ORCA defaults to IUPAC average masses.
ISOTOPE_MASSES = {
    1: 1.00782503223,
    2: 4.00260325413,
    3: 7.0160034366,
    5: 11.00930536,
    6: 12.0,
    7: 14.00307400443,
    8: 15.99491461957,
    9: 18.99840316273,
    11: 22.989769282,
    14: 27.97692653465,
    15: 30.97376199842,
    16: 31.9720711744,
    17: 34.968852682,
    35: 78.9183376,
    53: 126.9044719,
}


def masses_for(atomic_numbers, masses="isotope") -> np.ndarray:
    """Return atomic masses (amu).

    ``masses`` is ``"isotope"`` (most abundant isotope, default), ``"average"``
    (IUPAC standard atomic weights, as in ASE and ORCA) or an explicit array.
    """
    z = np.asarray(atomic_numbers, dtype=int).reshape(-1)
    if isinstance(masses, str):
        if masses == "isotope":
            missing = sorted(set(z.tolist()) - set(ISOTOPE_MASSES))
            if missing:
                raise KeyError(f"no isotope mass tabulated for Z={missing}; pass masses explicitly")
            return np.array([ISOTOPE_MASSES[int(a)] for a in z], dtype=np.float64)
        if masses == "average":
            from ase.data import atomic_masses

            return np.asarray(atomic_masses[z], dtype=np.float64)
        raise ValueError(f"unknown masses option {masses!r}")
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    if m.shape != z.shape:
        raise ValueError("masses must have one entry per atom")
    return m
