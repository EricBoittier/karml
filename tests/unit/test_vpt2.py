"""Unit tests for karml.vpt2 (VPT2 anharmonic frequencies).

References in ``fixtures/vpt2_reference.json``:
* ``*_pyvpt2``: force fields from karml.vpt2 fed to pyvpt2's own ``process_vpt2``
  (commit ab6b5b8d), giving DVPT2/GVPT2 fundamentals, chi and pyvpt2's ZPE.
* ``dcm_hf_gaussian``: Gaussian 16 reduced cubic/quartic constants (HF/def2-SVP
  dichloromethane, one Fermi resonance) with Gaussian's X matrix, GVPT2
  fundamentals and ZPE(anh).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

FIXTURE = Path(__file__).parent / "fixtures" / "vpt2_reference.json"


@pytest.fixture(scope="module", autouse=True)
def _x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _morse_provider(D=0.17, a=1.0, re=2.4):
    import jax.numpy as jnp

    from karml.vpt2.providers import JaxEnergyProvider

    def energy(x):
        r = jnp.linalg.norm(x[3:] - x[:3])
        return D * (1.0 - jnp.exp(-a * (r - re))) ** 2

    return JaxEnergyProvider([1, 17], energy)


def _triatomic_provider():
    """Bent AB2 toy: two Morse bonds + harmonic-cosine bend + weak bond-bond coupling (water-like)."""
    import jax.numpy as jnp

    from karml.vpt2.providers import JaxEnergyProvider

    def energy(x):
        o, h1, h2 = x[0:3], x[3:6], x[6:9]
        r1 = jnp.linalg.norm(h1 - o)
        r2 = jnp.linalg.norm(h2 - o)
        c = jnp.dot(h1 - o, h2 - o) / (r1 * r2)
        m = lambda r: 0.20 * (1.0 - jnp.exp(-1.2 * (r - 1.81))) ** 2
        return m(r1) + m(r2) + 0.08 * (c - np.cos(np.deg2rad(104.5))) ** 2 + 0.01 * (r1 - 1.81) * (r2 - 1.81)

    return JaxEnergyProvider([8, 1, 1], energy)


# --------------------------------------------------------------------------- units


def test_unit_round_trips():
    from karml.vpt2 import units as u

    assert u.BOHR_TO_ANGSTROM * u.ANGSTROM_TO_BOHR == pytest.approx(1.0, rel=1e-15)
    assert u.HARTREE_TO_EV * u.EV_TO_HARTREE == pytest.approx(1.0, rel=1e-15)
    assert u.HARTREE_TO_WAVENUMBER * u.WAVENUMBER_TO_HARTREE == pytest.approx(1.0, rel=1e-15)
    # 1 Eh = 27.211386 eV = 219474.63 cm^-1 -> 1 eV = 8065.544 cm^-1
    assert u.HARTREE_TO_WAVENUMBER / u.HARTREE_TO_EV == pytest.approx(8065.543937, rel=1e-9)
    assert u.masses_for([1, 6, 17])[2] == pytest.approx(34.968852682)
    assert u.masses_for([17], "average")[0] == pytest.approx(35.45, abs=0.01)


def test_eV_to_hartree_in_provider_energy():
    """A JAX energy in eV converted by the checkpoint convention gives the same frequencies as Hartree."""
    import jax.numpy as jnp

    from karml.vpt2.harmonic import harmonic_analysis
    from karml.vpt2.providers import JaxEnergyProvider
    from karml.vpt2.units import EV_TO_HARTREE, HARTREE_TO_EV

    def e_ha(x):
        return 0.3 * (jnp.linalg.norm(x[3:] - x[:3]) - 2.0) ** 2

    p1 = JaxEnergyProvider([1, 1], e_ha)
    p2 = JaxEnergyProvider([1, 1], lambda x: (e_ha(x) * HARTREE_TO_EV) * EV_TO_HARTREE)
    x = np.array([0, 0, 0, 0, 0, 2.0])
    w1 = harmonic_analysis(x, p1.hessian(x), [1.00782503223] * 2).omega_cm
    w2 = harmonic_analysis(x, p2.hessian(x), [1.00782503223] * 2).omega_cm
    assert np.allclose(w1, w2, atol=1e-9)


# --------------------------------------------------------------------------- Hessian / harmonic


def test_hessian_symmetric_and_tr_projected():
    from karml.vpt2.harmonic import harmonic_analysis
    from karml.vpt2.units import masses_for

    p = _triatomic_provider()
    x = np.array([0.0, 0.0, 0.12, 0.0, 1.43, -0.95, 0.0, -1.43, -0.95])
    H = np.asarray(p._h(x))  # raw autodiff Hessian, before explicit symmetrisation
    assert np.abs(H - H.T).max() < 1e-12
    # translation invariance: rows sum to zero per Cartesian direction
    assert np.abs(H.reshape(9, 3, 3).sum(axis=1)).max() < 1e-10
    harm = harmonic_analysis(x, p.hessian(x), masses_for([8, 1, 1]))
    assert harm.n_vib == 3
    assert harm.rotor == "nonlinear"
    # Normal-coordinate Hessian is diag(omega)
    from karml.vpt2.units import HARTREE_TO_WAVENUMBER

    Hq = harm.T.T @ harm.hessian @ harm.T * HARTREE_TO_WAVENUMBER
    assert np.allclose(Hq, np.diag(np.abs(harm.omega_cm)), atol=1e-6)


def test_morse_diatomic_exact():
    """VPT2 is exact for a Morse oscillator: nu = we - 2 wexe, ZPE = we/2 - wexe/4."""
    from karml.vpt2 import run_vpt2
    from karml.vpt2.units import AMU_TO_ME, HARTREE_TO_WAVENUMBER, masses_for

    D, a = 0.17, 1.0
    res = run_vpt2(_morse_provider(D, a), atomic_numbers=[1, 17], positions_angstrom=[[0, 0, 0], [0, 0, 1.3]], log=lambda *_: None)
    m = masses_for([1, 17])
    mu = m[0] * m[1] / m.sum() * AMU_TO_ME
    we = a * np.sqrt(2 * D / mu) * HARTREE_TO_WAVENUMBER
    wexe = a**2 / (2 * mu) * HARTREE_TO_WAVENUMBER
    assert res.rotor == "linear"
    assert res.omega[0] == pytest.approx(we, abs=1e-6)
    assert res.nu[0] == pytest.approx(we - 2 * wexe, abs=1e-6)
    assert res.zpe_vpt2 == pytest.approx(we / 2 - wexe / 4, abs=1e-6)
    assert res.max_residual_gradient < 1e-10


def test_autodiff_matches_fd_hessians():
    from karml.vpt2 import run_vpt2

    kw = dict(atomic_numbers=[8, 1, 1], positions_angstrom=[[0, 0, 0.07], [0, 0.76, -0.47], [0, -0.76, -0.47]], log=lambda *_: None)
    p = _triatomic_provider()
    a = run_vpt2(p, force_field="autodiff", **kw)
    b = run_vpt2(p, force_field="fd_hessian", fd_step=0.02, **kw)
    assert all(w > 0 for w in a.omega)
    assert np.allclose(a.omega, b.omega, atol=1e-8)
    assert np.allclose(a.nu, b.nu, atol=0.05)
    assert np.allclose(a.chi, b.chi, atol=0.05)


def test_fd_gradient_matches_autodiff():
    """The gradient-only scheme (used for PySCF MP2) reproduces the exact force field."""
    from karml.vpt2 import run_vpt2

    kw = dict(atomic_numbers=[8, 1, 1], positions_angstrom=[[0, 0, 0.07], [0, 0.76, -0.47], [0, -0.76, -0.47]], log=lambda *_: None)
    p = _triatomic_provider()
    a = run_vpt2(p, force_field="autodiff", **kw)
    b = run_vpt2(p, force_field="fd_gradient", fd_step=0.02, **kw)
    assert np.allclose(a.nu, b.nu, atol=0.1)
    assert np.allclose(a.chi, b.chi, atol=0.1)
    assert abs(a.zpe_vpt2 - b.zpe_vpt2) < 0.1


@pytest.mark.slow
def test_pyscf_provider_smoke():
    """HF (analytic Hessians) and frozen-core MP2 (gradients only) through the PySCF provider."""
    pytest.importorskip("pyscf")
    from karml.vpt2 import run_vpt2
    from karml.vpt2.providers import PySCFProvider

    geom = dict(atomic_numbers=[8, 1, 1], positions_angstrom=[[0, 0, 0.117], [0, 0.757, -0.469], [0, -0.757, -0.469]], log=lambda *_: None)
    hf = run_vpt2(PySCFProvider([8, 1, 1], "hf", "sto-3g"), gtol=1e-6, **geom)
    mp2 = run_vpt2(PySCFProvider([8, 1, 1], "mp2", "sto-3g"), gtol=1e-5, **geom)
    for res in (hf, mp2):
        assert res.n_imaginary == 0 and len(res.nu) == 3
        assert all(n < w for n, w in zip(res.nu, res.omega))  # all three fundamentals red-shifted
    assert mp2.force_field["method"] == "fd_gradient"


def test_default_force_field_matches_autodiff():
    """The default for JAX providers (Richardson FD of exact Hessians) reproduces exact autodiff."""
    from karml.vpt2 import run_vpt2

    kw = dict(atomic_numbers=[8, 1, 1], positions_angstrom=[[0, 0, 0.07], [0, 0.76, -0.47], [0, -0.76, -0.47]], log=lambda *_: None)
    p = _triatomic_provider()
    a = run_vpt2(p, force_field="autodiff", **kw)
    b = run_vpt2(p, **kw)
    assert b.force_field["method"] == "fd_hessian_richardson"
    assert np.allclose(a.nu, b.nu, atol=1e-3) and np.allclose(a.chi, b.chi, atol=1e-3)
    assert abs(a.zpe_vpt2 - b.zpe_vpt2) < 1e-3


def test_precision_guard():
    """Guards the precision choice (see docs/vpt2.md, precision study).

    float64 is the default model precision. float32 model evaluation is adequate for exact autodiff
    (sub-0.05 cm^-1 here; <0.02 cm^-1 for the ACO/DCM PhysNet models) but not for finite differences of
    Hessians, where float32 rounding is amplified by 1/step^2.
    """
    import inspect

    import jax.numpy as jnp

    from karml.vpt2 import vpt2_algebra
    from karml.vpt2.harmonic import harmonic_analysis
    from karml.vpt2.providers import JaxEnergyProvider, KarmlCheckpointProvider
    from karml.vpt2.units import HARTREE_TO_WAVENUMBER as W
    from karml.vpt2.units import masses_for

    assert inspect.signature(KarmlCheckpointProvider).parameters["precision"].default == "float64"
    p64 = _triatomic_provider()
    p32 = JaxEnergyProvider([8, 1, 1], lambda x: p64._energy_fn((), x.astype(jnp.float32)).astype(jnp.float32).astype(jnp.float64))
    x = np.array([0.0, 0.0, 0.1323, 0.0, 1.4362, -0.8863, 0.0, -1.4362, -0.8863])
    from karml.vpt2 import optimize_geometry

    x, _ = optimize_geometry(p64, x, masses_for([8, 1, 1]), log=lambda *_: None)
    h = harmonic_analysis(x, p64.hessian(x), masses_for([8, 1, 1]))
    T = np.kron(np.eye(3), h.rotation).T @ h.T

    def nu(p, method, step=0.05):
        _, p3, p4, _ = p.force_field(x, T, method=method, step=step)
        return vpt2_algebra(h.omega_cm, p3 * W, p4 * W, h.B_cm, h.zeta).nu

    ref = nu(p64, "autodiff")
    assert np.abs(nu(p32, "autodiff") - ref).max() < 0.05
    assert np.abs(nu(p64, "fd_hessian_richardson") - ref).max() < 1e-3
    assert np.abs(nu(p32, "fd_hessian", 0.0125) - ref).max() > 10 * np.abs(nu(p64, "fd_hessian", 0.0125) - ref).max()


# --------------------------------------------------------------------------- algebra vs references


def _load(case):
    data = json.loads(FIXTURE.read_text())[case]
    arr = {k: np.asarray(v) for k, v in data.items() if k != "ref"}
    return arr, {k: np.asarray(v) for k, v in data["ref"].items()}


@pytest.mark.parametrize("case", ["h2o_hf_pyvpt2", "dcm_ml_pyvpt2"])
def test_algebra_matches_pyvpt2(case):
    from karml.vpt2 import vpt2_algebra

    ff, ref = _load(case)
    res = vpt2_algebra(ff["omega"], ff["phi3"], ff["phi4"], ff["B"], ff["zeta"], fermi=True, gvpt2=True)
    assert np.allclose(res.chi, ref["chi"], atol=1e-6)
    assert np.allclose(res.nu, ref["nu_dvpt2"], atol=1e-6)
    assert np.allclose(res.nu_gvpt2, ref["nu_gvpt2"], atol=1e-6)
    assert res.zpe_vpt2 == pytest.approx(float(ref["zpe_deperturbed"]), abs=1e-6)
    assert len(res.fermi1) + 2 * len(res.fermi2) == int(ref["n_fermi"])


def test_algebra_matches_gaussian_shared_force_field():
    from karml.vpt2 import vpt2_algebra

    ff, ref = _load("dcm_hf_gaussian")
    res = vpt2_algebra(ff["omega"], ff["phi3"], ff["phi4"], ff["B"], ff["zeta"], fermi=True, gvpt2=True)
    res_free = vpt2_algebra(ff["omega"], ff["phi3"], ff["phi4"], ff["B"], ff["zeta"], fermi=False, gvpt2=False)
    # Gaussian prints constants to 5 decimals: agreement at the 1e-3 cm^-1 level
    assert np.allclose(res.chi, ref["X"], atol=2e-3)
    assert np.allclose(res.nu_gvpt2, ref["nu"], atol=2e-3)
    # Gaussian's ZPE(anh) is the resonance-free expression
    assert res_free.zpe_vpt2 == pytest.approx(float(ref["zpe"]), abs=2e-3)
    assert res.fermi1 == [(1, 2)]  # 2 nu3 ~ nu2 in Gaussian order (CH2 scissor overtone / CH sym stretch)


def test_inactive_modes_are_decoupled():
    from karml.vpt2 import vpt2_algebra

    ff, _ = _load("dcm_ml_pyvpt2")
    act = np.ones(ff["omega"].size, bool)
    act[0] = False
    res = vpt2_algebra(ff["omega"], ff["phi3"], ff["phi4"], ff["B"], ff["zeta"], active=act)
    assert res.nu[0] == ff["omega"][0]
    assert np.all(res.chi[0] == 0) and np.all(res.chi[:, 0] == 0)


def test_require_x64():
    from karml.vpt2.providers import require_x64

    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(RuntimeError):
            require_x64()
    finally:
        jax.config.update("jax_enable_x64", True)
