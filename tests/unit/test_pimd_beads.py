"""Gas-phase RPMD integrator (normal modes + PILE-L): harmonic-oscillator checks and P = 1 = classical."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from karml.generate.sample import pimd_beads as pb  # noqa: E402


@pytest.fixture
def x64():
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


K_SPRING = 9.57  # eV/A^2 with m = 1 amu -> hbar w ~ 0.2 eV (~1600 cm^-1): strongly quantum at 300 K
MASS = 1.0


def _harmonic(pos):
    import jax.numpy as jnp

    return 0.5 * K_SPRING * jnp.sum(pos ** 2), -K_SPRING * pos


def test_normal_mode_matrix_orthonormal():
    for P in (1, 2, 5, 8, 16):
        C, w = pb.normal_mode_matrix(P)
        np.testing.assert_allclose(C.T @ C, np.eye(P), atol=1e-12)
        if P == 1:
            continue
        # free ring-polymer spring matrix is diagonal in the normal modes with eigenvalues w^2
        A = np.zeros((P, P))
        for j in range(P):
            A[j, j] += 2.0
            A[j, (j + 1) % P] -= 1.0
            A[j, (j - 1) % P] -= 1.0
        np.testing.assert_allclose(C.T @ A @ C, np.diag(w ** 2), atol=1e-10)


def test_exact_finite_p_reference_converges_to_quantum():
    T = 300.0
    exact_inf = pb.harmonic_kinetic_quantum(K_SPRING, MASS, T)
    assert pb.harmonic_kcv_exact(K_SPRING, MASS, T, 1) == pytest.approx(1.5 * pb.KB_EV_K * T)
    assert pb.harmonic_kcv_exact(K_SPRING, MASS, T, 256) == pytest.approx(exact_inf, rel=2e-3)


def test_centroid_virial_matches_exact_harmonic(x64):
    T, P = 300.0, 8
    cfg = pb.PIMDConfig(n_beads=P, temperature=T, dt=0.25, n_steps=20000, stride=10, n_replicas=64,
                        tau_centroid=20.0, seed=1, equil_steps=2000)
    res = pb.run_pimd(_harmonic, np.zeros((1, 3)), np.array([MASS]), cfg)
    kcv = res.kcv.mean()
    exact = pb.harmonic_kcv_exact(K_SPRING, MASS, T, P)
    err = res.kcv.mean(axis=0).std() / np.sqrt(cfg.n_replicas)
    assert abs(kcv - exact) < max(4 * err, 0.01 * exact), (kcv, exact, err)
    # well above the classical value: the beads see the zero-point motion
    assert kcv > 2.5 * 1.5 * pb.KB_EV_K * T
    assert res.kprim_temp.mean() == pytest.approx(T, rel=0.03)


def test_p1_is_classical_langevin(x64):
    T = 300.0
    cfg = pb.PIMDConfig(n_beads=1, temperature=T, dt=0.5, n_steps=20000, stride=10, n_replicas=64,
                        tau_centroid=20.0, seed=2, equil_steps=1000)
    res = pb.run_pimd(_harmonic, np.zeros((1, 3)), np.array([MASS]), cfg)
    kT = pb.KB_EV_K * T
    assert res.epot.mean() == pytest.approx(1.5 * kT, rel=0.03)  # equipartition: <V> = 3 kT / 2
    assert res.kprim_temp.mean() == pytest.approx(T, rel=0.03)
    np.testing.assert_allclose(res.kcv, 1.5 * kT)  # centroid virial reduces to 3 kT / 2 at P = 1
    r2 = (res.frames[:, :, 0, 0] ** 2).sum(-1).mean()
    assert r2 == pytest.approx(3 * kT / K_SPRING, rel=0.04)


def test_ipi_reader_units(tmp_path):
    for b in range(2):
        (tmp_path / f"sim.pos_{b:02d}.xyz").write_text(
            "2\n# CELL(abcABC): 1 1 1 90 90 90 Step: 0 Bead: %d positions{atomic_unit} cell{atomic_unit}\n"
            "C 0.0 0.0 0.0\nH 0.0 0.0 2.0\n"
            "2\n# Step: 10 Bead: %d positions{atomic_unit}\nC 0.0 0.0 0.0\nH 0.0 0.0 2.1\n" % (b, b)
        )
    X, Z = pb.read_ipi_beads(sorted(tmp_path.glob("sim.pos_*.xyz")))
    assert X.shape == (2, 2, 2, 3)
    assert list(Z) == [6, 1]
    assert X[0, 0, 1, 2] == pytest.approx(2.0 * pb.BOHR_A)


def test_scoring_and_fps_selection(tmp_path):
    rng = np.random.default_rng(0)
    base = np.array([[0, 0, 0], [0, 0, 1.09], [1.0, 0, -0.4]], float)
    X = np.repeat(base[None], 200, 0) + 0.02 * rng.standard_normal((200, 3, 3))
    X[:20, 1, 2] = np.linspace(1.3, 1.9, 20)  # stretched C-H
    Z = np.array([6, 1, 1])
    sc = pb.score_configurations(X, Z, [(0, 1), (0, 2)], train_ranges={"C-H": {"min": 0.95, "max": 1.17}},
                                 hole_thresholds={(0, 1): 1.45})
    r = np.linalg.norm(X[:, 1] - X[:, 0], axis=-1)
    assert np.all(sc["excess"][:20] > 0) and np.array_equal(sc["in_hole"], r > 1.45)
    idx = pb.select_for_labelling(X, sc, 5, seed_X=base[None])
    assert len(idx) == 5 and set(idx) <= set(np.flatnonzero(sc["excess"] > 0))
    res = pb.write_selection(tmp_path, X, Z, idx, sc, pad=5)
    d = np.load(res["npz"])
    assert d["R"].shape == (5, 5, 3) and res["orca_inputs"] == 5


def test_descriptor_permutation_invariant_with_z():
    from karml.generate.sample.label_io import inverse_distance_descriptor

    rng = np.random.default_rng(3)
    R = rng.standard_normal((5, 3))
    Z = np.array([6, 1, 1, 17, 17])
    Rp = R[[0, 2, 1, 4, 3]]
    np.testing.assert_allclose(inverse_distance_descriptor(R, Z), inverse_distance_descriptor(Rp, Z))
    assert not np.allclose(inverse_distance_descriptor(R), inverse_distance_descriptor(Rp))


def test_ipi_reader_bare_unit_comment(tmp_path):
    """Older i-PI comments carry a bare ``{atomic_unit}`` before ``cell{...}``."""
    (tmp_path / "t.pos_0.xyz").write_text(
        "1\n# CELL(abcABC): 1 1 1 90 90 90  {atomic_unit}  cell{atomic_unit}\nO 0.0 1.0 2.0\n")
    X, _ = pb.read_ipi_beads([tmp_path / "t.pos_0.xyz"])
    assert X[0, 0, 0, 2] == pytest.approx(2.0 * pb.BOHR_A)
