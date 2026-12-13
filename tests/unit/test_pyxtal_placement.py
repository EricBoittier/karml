"""Unit tests for PyXtal placement helpers (mocked; no pyxtal required)."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest


def test_have_pyxtal_false_when_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyxtal" or name.startswith("pyxtal."):
            raise ImportError("no pyxtal")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from karml.interfaces.pyxtal_placement import have_pyxtal

    assert have_pyxtal() is False


def test_parse_supercell_reps():
    from karml.interfaces.pyxtal_placement import parse_supercell_reps

    assert parse_supercell_reps("2,2,2") == (2, 2, 2)
    assert parse_supercell_reps("2x1x3") == (2, 1, 3)


def test_parse_stoichiometry_defaults_and_repeat():
    from karml.interfaces.pyxtal_placement import parse_stoichiometry

    assert parse_stoichiometry(["a.xyz", "b.xyz"], None, [3]) == [3, 3]
    assert parse_stoichiometry(["a.xyz"], None, None) == [2]


def test_resolve_pyxtal_dcm_defaults() -> None:
    from karml.interfaces.pyxtal_placement import (
        resolve_pyxtal_molecule_spec,
        resolve_pyxtal_space_group,
        resolve_pyxtal_supercell_for_composition,
        resolve_pyxtal_unit_stoichiometry,
    )

    comp = [("DCM", 52)]
    assert resolve_pyxtal_unit_stoichiometry(comp, None) == [4]
    assert resolve_pyxtal_space_group(comp, None) == 60
    assert resolve_pyxtal_space_group(comp, 60) == 60
    assert resolve_pyxtal_supercell_for_composition(comp, [4]) == (3, 3, 3)
    spec = resolve_pyxtal_molecule_spec("DCM")
    assert spec is not None
    assert spec.endswith(".xyz")


def test_crystal_mass_density_and_scale():
    from ase import Atoms

    from karml.interfaces.pyxtal_placement import (
        crystal_mass_density_g_cm3,
        scale_atoms_cell_to_density,
    )

    atoms = Atoms("C4", positions=[[0, 0, 0]] * 4, cell=[5, 5, 5], pbc=True)
    rho0 = crystal_mass_density_g_cm3(atoms)
    target = rho0 / 2.0
    scale_atoms_cell_to_density(atoms, target)
    rho1 = crystal_mass_density_g_cm3(atoms)
    assert rho1 == pytest.approx(target, rel=1e-9)
    assert atoms.get_volume() == pytest.approx((5.0 * (rho0 / target) ** (1 / 3)) ** 3, rel=1e-6)


def test_scale_atoms_cell_rejects_bad_density():
    from ase import Atoms

    from karml.interfaces.pyxtal_placement import scale_atoms_cell_to_density

    atoms = Atoms("C", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    with pytest.raises(ValueError, match="positive"):
        scale_atoms_cell_to_density(atoms, 0.0)


def test_build_molecular_crystal_random_mock(tmp_path, monkeypatch):
    from ase import Atoms

    from karml.interfaces.pyxtal_placement import (
        MolecularCrystalBuildRequest,
        build_molecular_crystal_random,
    )

    seen: list[int] = []

    class FakePyxtal:
        valid = True
        formula = "C2H2"
        group = mock.Mock(number=14)

        def __init__(self, molecular=True):
            self.molecular = molecular

        def from_random(self, dim, spg, mols, zs, factor, *, seed, random_state):
            # Keyword only: a seed passed sixth positionally lands in ``thickness``.
            assert dim == 3 and spg == 14 and mols == ["x.xyz"] and zs == [2]
            assert isinstance(random_state, int) and seed == random_state
            seen.append(random_state)

        def to_ase(self, resort=True, center_only=False):
            return Atoms(
                symbols="CC",
                positions=[[0, 0, 0], [1.3, 0, 0]],
                cell=np.diag([5.0, 5.0, 5.0]),
                pbc=True,
            )

    monkeypatch.setattr(
        "karml.interfaces.pyxtal_placement._import_pyxtal",
        lambda: FakePyxtal,
    )
    req = MolecularCrystalBuildRequest(
        molecules=["x.xyz"],
        stoichiometry=[2],
        space_group=14,
        seed=1,
        max_attempts=3,
    )
    result = build_molecular_crystal_random(req)
    assert result.attempts == 1
    assert len(result.atoms) == 2
    assert result.atoms.pbc.all()
    build_molecular_crystal_random(req)
    assert len(seen) == 2 and seen[0] == seen[1]


_AMMONIA_XYZ = """4
ammonia
N   0.0000   0.0000   0.1173
H   0.0000   0.9377  -0.2737
H   0.8121  -0.4689  -0.2737
H  -0.8121  -0.4689  -0.2737
"""


def test_build_molecular_crystal_random_seed_is_deterministic(tmp_path):
    pytest.importorskip("pyxtal")
    from karml.interfaces.pyxtal_placement import (
        MolecularCrystalBuildRequest,
        build_molecular_crystal_random,
    )

    xyz = tmp_path / "nh3.xyz"
    xyz.write_text(_AMMONIA_XYZ)

    def build(seed):
        req = MolecularCrystalBuildRequest(
            molecules=[str(xyz)], stoichiometry=[4], space_group=198, seed=seed, resort=False
        )
        atoms = build_molecular_crystal_random(req).atoms
        return atoms.get_positions(), atoms.cell.array

    pos_a, cell_a = build(1)
    pos_b, cell_b = build(1)
    pos_c, _ = build(2)
    assert np.array_equal(pos_a, pos_b)
    assert np.array_equal(cell_a, cell_b)
    assert not np.allclose(pos_a, pos_c, atol=1e-3)


def test_write_ase_structure_accepts_pdb_format_name(tmp_path):
    from ase import Atoms
    from ase.io import read

    from karml.interfaces.pyxtal_placement import write_ase_structure

    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=[8, 8, 8], pbc=True)
    out = write_ase_structure(atoms, tmp_path / "w.pdb", format="pdb")
    back = read(out)
    assert back.get_chemical_symbols() == ["O", "H", "H"]
    assert np.allclose(back.cell.lengths(), 8.0)


def test_unwrap_traj_writes_pdb(tmp_path):
    from ase import Atoms

    from karml.cli.misc.unwrap_traj import _infer_format, _write_frames

    out = tmp_path / "t.pdb"
    frames = iter([Atoms("He", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)])
    assert _write_frames(out, frames, _infer_format(out, None), fast=False) == 1
    assert "HETATM" in out.read_text() or "ATOM" in out.read_text()


def test_atoms_to_reference_npz(tmp_path):
    from ase import Atoms

    from karml.interfaces.pyxtal_placement import atoms_to_reference_npz

    atoms = Atoms(
        symbols="HOH",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=True,
    )
    out = atoms_to_reference_npz(atoms, tmp_path / "ref.npz")
    data = np.load(out)
    assert data["R"].shape == (3, 3)
    assert data["Z"].tolist() == [1, 8, 1]
    assert "cell" in data


def test_optimize_ase_atoms_emt():
    from ase import Atoms

    from karml.interfaces.pyxtal_optimize import optimize_ase_atoms

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10], pbc=True)

    class FakeCalc:
        def get_forces(self, atoms=None):
            return np.zeros((2, 3))

        def get_potential_energy(self):
            return 0.0

    class FakeOpt:
        nsteps = 3

        def __init__(self, atoms, logfile=None):
            self.atoms = atoms

        def run(self, fmax=0.05, steps=200):
            return None

    def attach(a):
        a.calc = FakeCalc()
        return a

    with mock.patch(
        "karml.interfaces.pyxtal_optimize.attach_emt_calculator",
        side_effect=attach,
    ), mock.patch(
        "karml.interfaces.pyxtal_optimize._optimizer_class",
        return_value=FakeOpt,
    ):
        result = optimize_ase_atoms(atoms, use_emt=True, max_steps=5)
    assert result.optimizer == "bfgs"
    assert result.n_steps == 3
