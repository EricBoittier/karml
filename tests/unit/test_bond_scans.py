"""Hole-finding bond scans: topology, symmetry, geometry moves, defect detector, outputs.

Toy potentials only (no checkpoints): a planted false well must be flagged, a clean Morse must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from karml.generate.sample import bond_scans as bs
from karml.generate.sample.model_energy import numpy_energy


def _dcm_c2v():
    """CH2Cl2 in C2v: H in the xz plane, Cl in the yz plane."""
    def pair(r, th, axis):
        s, c = np.sin(np.radians(th / 2)), np.cos(np.radians(th / 2))
        if axis == "x":
            return [[r * s, 0, -r * c], [-r * s, 0, -r * c]]
        return [[0, r * s, r * c], [0, -r * s, r * c]]
    R = np.array([[0, 0, 0]] + pair(1.087, 112.0, "x") + pair(1.765, 112.5, "y"), float)
    return np.array([6, 1, 1, 17, 17]), R


def _acetone_c2v():
    """(CH3)2CO in C2v with one in-plane H per methyl (C0 carbonyl C, C1/C2 methyl, O3, H4-9)."""
    a = np.radians(121.5)
    C0 = np.zeros(3)
    O = np.array([0, 0, 1.21])
    C1 = 1.51 * np.array([np.sin(a), 0, np.cos(a)])
    C2 = C1 * np.array([-1, 1, 1])
    b = (C0 - C1) / np.linalg.norm(C0 - C1)
    e1 = np.cross(b, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(b, e1)
    t = np.radians(109.5)
    H1 = [C1 + 1.09 * (b * np.cos(t) + np.sin(t) * (np.cos(p) * e1 + np.sin(p) * e2))
          for p in np.radians([0.0, 120.0, 240.0])]
    H = [h * np.array([-1, 1, 1]) for h in H1] + H1  # C2 methyl = mirror image (x -> -x) of C1's
    R = np.array([C0, C1, C2, O] + H)
    return np.array([6, 6, 6, 8, 1, 1, 1, 1, 1, 1]), R


def _morse(r, D, a, r0):
    x = np.exp(-a * (r - r0))
    return D * (1 - x) ** 2, 2 * D * a * x * (1 - x)  # E, dE/dr


def _pair_toy(Z, R0, *, plant: tuple[float, float, float] | None = None, contact_well=None):
    """Morse on the reference bonds (+ optional Gaussian false well on X-H), soft repulsion elsewhere."""
    bonds = [(i, j) for i, j, _ in bs.detect_bonds(Z, R0)]
    r0 = {b: float(np.linalg.norm(R0[b[0]] - R0[b[1]])) for b in bonds}
    n = len(Z)
    others = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in r0]

    def ef(R):
        E, F = 0.0, np.zeros_like(R)
        for (i, j) in bonds:
            v = R[j] - R[i]
            r = np.linalg.norm(v)
            e, de = _morse(r, 4.5, 1.8, r0[(i, j)])
            if plant is not None and 1 in (Z[i], Z[j]):
                A, rc, w = plant
                g = -A * np.exp(-((r - rc) ** 2) / (2 * w * w))
                e, de = e + g, de + g * (-(r - rc) / (w * w))
            E += e
            F[j] -= de * v / r
            F[i] += de * v / r
        for (i, j) in others:
            v = R[j] - R[i]
            r = np.linalg.norm(v)
            e, de = 5.0 * np.exp(-r / 0.35), -5.0 / 0.35 * np.exp(-r / 0.35)
            if contact_well is not None:
                A, rc, w = contact_well
                g = -A * np.exp(-((r - rc) ** 2) / (2 * w * w))
                e, de = e + g, de + g * (-(r - rc) / (w * w))
            E += e
            F[j] -= de * v / r
            F[i] += de * v / r
        return E, F

    return numpy_energy(ef)


# ------------------------------------------------------------------ topology & symmetry


def test_bond_detection_dcm():
    Z, R = _dcm_c2v()
    bonds = bs.detect_bonds(Z, R)
    assert sorted((i, j) for i, j, _ in bonds) == [(0, 1), (0, 2), (0, 3), (0, 4)]
    cls = {(i, j): c for i, j, c in bonds}
    assert cls[(0, 1)] == cls[(0, 2)] == "X-H"
    assert cls[(0, 3)] == cls[(0, 4)] == "heavy-heavy"


def test_bond_detection_acetone():
    Z, R = _acetone_c2v()
    bonds = bs.detect_bonds(Z, R)
    assert len(bonds) == 9
    assert sum(c == "X-H" for *_, c in bonds) == 6
    assert sorted((i, j) for i, j, c in bonds if c == "heavy-heavy") == [(0, 1), (0, 2), (0, 3)]


def test_symmetry_classes_dcm_and_acetone():
    Z, R = _dcm_c2v()
    scans = bs.build_scans(Z, R, bs.ScanConfig(angles=True, grids=False))
    bonds = {s.label: sorted(s.equivalents) for s in scans if s.kind == "bond"}
    assert sorted(len(v) for v in bonds.values()) == [2, 2]
    angles = sorted(len(s.equivalents) for s in scans if s.kind == "angle")
    assert angles == [1, 1, 4]  # HCH, ClCCl, 4 x HCCl

    Z, R = _acetone_c2v()
    scans = bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False))
    ch = sorted(len(s.equivalents) for s in scans if s.kind == "bond" and s.bond_class == "X-H")
    assert ch == [2, 4]  # in-plane methyl H != out-of-plane (geometric, not topological, symmetry)
    hh = sorted(len(s.equivalents) for s in scans if s.kind == "bond" and s.bond_class == "heavy-heavy")
    assert hh == [1, 2]  # C=O, 2 x C-C


def test_symmetry_merged_bonds_give_identical_curves():
    Z, R = _acetone_c2v()
    ef = _pair_toy(Z, R)
    cfg = bs.ScanConfig(angles=False, grids=False, dr=0.1)
    merged = [s for s in bs.build_scans(Z, R, cfg) if s.kind == "bond"]
    every = {s.atoms: s for s in bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False, dr=0.1,
                                                                     dedupe=False)) if s.kind == "bond"}
    for s in merged:
        E0, _ = ef(s.R)
        for eq in s.equivalents:
            other = every[eq] if eq in every else every[eq[::-1]]
            E1, _ = ef(other.R)
            np.testing.assert_allclose(E0, E1, atol=1e-8)


def test_isometry_rejects_inequivalent_methyl_h():
    Z, R = _acetone_c2v()
    assert bs.find_isometry(Z, R, [(1, 1), (4, 4)]) is not None  # identity
    assert bs.find_isometry(Z, R, [(1, 1), (4, 5)]) is None  # in-plane H -> out-of-plane H


# ------------------------------------------------------------------ geometry moves


def test_stretch_and_bend_set_coordinates_and_tangents():
    Z, R = _dcm_c2v()
    Rs, T = bs.stretch(R, 0, 1, [1], 1.6)
    assert np.linalg.norm(Rs[1] - Rs[0]) == pytest.approx(1.6)
    np.testing.assert_allclose(Rs[2:], R[2:])
    Rb, Tb = bs.bend(R, 3, 0, 1, [1], 80.0)
    assert bs.angle_deg(Rb, 3, 0, 1) == pytest.approx(80.0, abs=1e-8)
    assert np.linalg.norm(Rb[1] - Rb[0]) == pytest.approx(np.linalg.norm(R[1] - R[0]))
    # tangent = finite-difference derivative of the move
    Rp, _ = bs.bend(R, 3, 0, 1, [1], 80.01)
    np.testing.assert_allclose((Rp - Rb) / 0.01, Tb, atol=1e-5)


def test_scan_derivative_matches_finite_difference():
    Z, R = _dcm_c2v()
    ef = _pair_toy(Z, R)
    s = [x for x in bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False)) if x.bond_class == "X-H"][0]
    E, F = ef(s.R)
    dEdq = -np.einsum("gni,gni->g", F, s.T)
    fd = np.gradient(E, s.q)
    np.testing.assert_allclose(dEdq[2:-2], fd[2:-2], atol=2e-3 * np.abs(dEdq).max())


# ------------------------------------------------------------------ defect detector


def test_planted_false_well_is_flagged():
    Z, R = _dcm_c2v()
    ef = _pair_toy(Z, R, plant=(3.5, 1.9, 0.12))
    scans = [s for s in bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False)) if s.kind == "bond"]
    rep = bs.run_scans(Z, R, scans, {"toy": ef})
    ch = next(s for s in rep["scans"] if s["bond_class"] == "X-H")
    d = ch["results"]["toy"]["defects"]
    assert d["defect"] and "false_well" in d["reasons"]
    assert 1.3 < d["outer"]["barrier_q"] < 1.9
    assert d["outer"]["well_q"] == pytest.approx(1.9, abs=0.1)
    assert d["outer"]["well_depth_eV"] > 0.3
    ccl = next(s for s in rep["scans"] if s["bond_class"] == "heavy-heavy")
    assert not ccl["results"]["toy"]["defects"]["defect"]
    assert any(r["scan"] == ch["id"] for r in rep["summary"])


def test_clean_morse_is_not_flagged():
    Z, R = _acetone_c2v()
    ef = _pair_toy(Z, R)
    scans = bs.build_scans(Z, R, bs.ScanConfig(dr=0.05))
    rep = bs.run_scans(Z, R, scans, {"morse": ef})
    for s in rep["scans"]:
        if s["kind"] in ("bond", "grid"):
            assert not s["results"]["morse"]["defects"]["defect"], s["id"]
    assert not [r for r in rep["summary"] if r["kind"] == "bond"]


def test_detector_on_analytic_curves():
    r = np.linspace(0.8, 3.0, 221)
    E, dE = _morse(r, 4.5, 1.8, 1.09)
    d = bs.detect_defects(r, E, dE, 1.09)
    assert not d["defect"] and d["q_basin"] == pytest.approx(1.09, abs=0.01)
    # wall collapse: energy below the minimum at short range
    E2 = E - 6.0 * np.exp(-((r - 0.85) ** 2) / 0.002)
    d2 = bs.detect_defects(r, E2, np.gradient(E2, r), 1.09)
    assert d2["defect"] and "below_equilibrium" in d2["reasons"]


def test_contact_hard_binding_flagged():
    """Two rigid diatomics; a planted short-range well (the 'bound O...O contact')."""
    Z = np.array([8, 6, 8, 6])
    R = np.array([[0, 0, 0], [0, 0, -1.2], [3.0, 0, 0], [3.0, 0, -1.2]], float)
    clean = _pair_toy(Z, R)
    holed = _pair_toy(Z, R, contact_well=(8.0, 1.5, 0.15))
    scans = [s for s in bs.build_scans(Z, R) if s.kind == "contact"]
    assert scans
    rep_c = bs.run_scans(Z, R, scans, {"m": clean})
    rep_h = bs.run_scans(Z, R, scans, {"m": holed})
    oo = next(i for i, s in enumerate(scans) if s.label.startswith("O0..O2"))
    assert not rep_c["scans"][oo]["results"]["m"]["defects"]["defect"]
    assert rep_h["scans"][oo]["results"]["m"]["defects"]["defect"]


# ------------------------------------------------------------------ outputs


def test_outputs_npz_contract_and_orca(tmp_path):
    Z, R = _dcm_c2v()
    ef = _pair_toy(Z, R, plant=(3.5, 1.9, 0.12))
    scans = [s for s in bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False)) if s.kind == "bond"]
    rep = bs.run_scans(Z, R, scans, {"toy": ef})
    files = bs.write_scan_outputs(rep, scans, tmp_path, pad=10, orca=True)
    d = np.load(tmp_path / "scans.npz")
    for k in ("R", "Z", "N", "E", "F"):
        assert k in d.files
    assert d["R"].shape[1:] == (10, 3) and np.all(d["N"] == 5) and np.all(np.isnan(d["E"]))
    f = np.load(tmp_path / "flagged.npz")
    assert files["n_flagged"] == len(f["N"]) > 0
    assert set(np.unique(f["scan_id"])) == {"bond:C0-H1"}
    inp = sorted((tmp_path / "orca").glob("*.inp"))
    assert len(inp) == files["n_flagged"]
    assert "RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad" in inp[0].read_text()
    assert (tmp_path / "report.json").exists()


def test_cli_bond_scan_geometry_only(tmp_path):
    """``karml sample bond-scan`` without checkpoints writes the scan geometries (labelling only)."""
    from ase import Atoms
    from ase.io import write

    from karml.cli.misc import sample

    Z, R = _dcm_c2v()
    write(tmp_path / "dcm.xyz", Atoms(numbers=Z, positions=R))
    rc = sample.main(["bond-scan", "--geometry", str(tmp_path / "dcm.xyz"), "--out", str(tmp_path / "o"),
                      "--no-grids", "--pad", "10"])
    assert rc == 0
    d = np.load(tmp_path / "o" / "scans.npz")
    assert d["R"].shape[1] == 10 and len(np.unique(d["scan_id"])) == 5  # 2 bonds + 3 bends
    assert sample.build_parser().parse_args(["pimd-beads", "--geometry", "x.xyz", "--out", "o"]).beads == 16


def test_training_ranges_use_reference_topology(tmp_path):
    """A C-Cl stretched past the 1.3 x r_cov cutoff still counts; intermolecular contacts do not."""
    Z, R = _dcm_c2v()
    R_str, _ = bs.stretch(R, 0, 3, [3], 2.6)
    other = R + np.array([0, 0, 3.2])  # second monomer of a dimer, H...Cl contact ~1.5 A would not matter
    Rd = np.concatenate([R, other])
    Rpad = np.zeros((2, 10, 3))
    Zpad = np.zeros((2, 10), int)
    Rpad[0, :5], Zpad[0, :5] = R_str, Z
    Rpad[1], Zpad[1] = Rd, np.concatenate([Z, Z])
    np.savez(tmp_path / "t.npz", R=Rpad, Z=Zpad, N=np.array([5, 10]))
    rr = bs.training_bond_ranges([tmp_path / "t.npz"], reference=(Z, R))
    assert set(rr) == {"C-H", "C-Cl"}
    assert rr["C-Cl"]["max"] == pytest.approx(2.6)
    naive = bs.training_bond_ranges([tmp_path / "t.npz"])
    assert naive["C-Cl"]["max"] < 2.4  # censored by the detection cutoff


def test_relaxed_scan_holds_bond_and_lowers_energy():
    Z, R = _dcm_c2v()
    ef = _pair_toy(Z, R, plant=(3.5, 1.9, 0.12))
    s = [x for x in bs.build_scans(Z, R, bs.ScanConfig(angles=False, grids=False, dr=0.1)) if x.bond_class == "X-H"][0]
    Rr, Er, ok = bs.relaxed_bond_scan(Z, s, ef)
    assert ok.all()
    np.testing.assert_allclose(np.linalg.norm(Rr[:, 1] - Rr[:, 0], axis=-1), s.q, atol=1e-6)
    E_rigid, _ = ef(s.R)
    assert np.all(Er <= E_rigid + 0.01)  # BFGS fmax tolerance; warm starts may pick a neighbouring basin
    rep = bs.run_scans(Z, R, [s], {"toy": ef}, relaxed=True)
    assert rep["scans"][0]["results"]["toy"]["relaxed"]["defects"]["defect"]


def test_training_ranges_robust_to_permuted_h(tmp_path):
    Z, R = _acetone_c2v()
    Rp = R.copy()
    Rp[[4, 7]] = Rp[[7, 4]]  # swap an H between the two methyls (label permutation, same molecule)
    np.savez(tmp_path / "p.npz", R=np.stack([R, Rp]), Z=np.stack([Z, Z]), N=np.array([10, 10]))
    rr = bs.training_bond_ranges([tmp_path / "p.npz"], reference=(Z, R))
    assert rr["C-H"]["max"] == pytest.approx(1.09, abs=1e-6)
