"""The molecule-pair MM fast path is the default for periodic NVT/NVE, with an opt-out and an explicit opt-in."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _parse(*argv):
    from karml.cli.run.md_pbc_suite import jaxmd

    return jaxmd.build_parser().parse_known_args(list(argv))[0]


def test_flag_is_three_state():
    assert _parse().molpair_mm is None
    assert _parse("--jaxmd-molpair-mm").molpair_mm is True
    assert _parse("--no-jaxmd-molpair-mm").molpair_mm is False


@pytest.mark.parametrize(
    "molpair_mm, ensemble, expected",
    [
        (None, "nvt", True),
        (None, "nve", True),
        (None, "npt", False),   # NpT only on request
        (True, "npt", True),
        (False, "nvt", False),
    ],
)
def test_fast_path_selection(molpair_mm, ensemble, expected):
    from karml.cli.run.jaxmd_runner import _molpair_fast_requested

    assert _molpair_fast_requested(SimpleNamespace(molpair_mm=molpair_mm, ensemble=ensemble)) is expected


def test_default_declined_run_stays_on_atom_pairs():
    from karml.cli.run.jaxmd_runner import _molpair_fast_requested

    args = SimpleNamespace(molpair_mm=None, ensemble="nvt", _molpair_default_declined=True)
    assert _molpair_fast_requested(args) is False


def test_callers_without_the_attribute_keep_atom_pairs():
    from karml.cli.run.jaxmd_runner import _molpair_fast_requested

    assert _molpair_fast_requested(SimpleNamespace(ensemble="nvt")) is False


def test_python_cell_list_fallback_warns_once(monkeypatch, capsys):
    import numpy as np

    from karml.interfaces.pycharmmInterface import nl_backend

    monkeypatch.setattr(nl_backend, "have_vesin", lambda: False)
    monkeypatch.setattr(nl_backend, "_PY_CELL_LIST_WARNED", [False])
    rng = np.random.default_rng(0)
    n_mol, box = 12, 12.0
    pos = rng.uniform(0.0, box, size=(3 * n_mol, 3))
    kw = dict(
        positions=pos,
        box=np.diag([box] * 3),
        monomer_offsets=np.arange(0, 3 * n_mol + 1, 3),
        cutoff=4.0,
    )
    with pytest.warns(RuntimeWarning, match="vesin is not installed"):
        nl_backend.build_mm_pairs_with_backend("auto", **kw)
    assert "pip install 'vesin>=0.6.1'" in capsys.readouterr().out
    nl_backend.build_mm_pairs_with_backend("auto", **kw)   # second build: silent
    assert "vesin" not in capsys.readouterr().out


def test_launch_affinity_is_restored(monkeypatch, capsys):
    import os

    from karml.utils import cpu_affinity

    launch = cpu_affinity.launch_affinity()
    if launch is None or len(launch) < 2:
        pytest.skip("needs an OS with CPU affinity and more than one CPU")
    try:
        os.sched_setaffinity(0, {min(launch)})
        monkeypatch.setenv("KARML_KEEP_CPU_AFFINITY", "1")
        assert cpu_affinity.restore_launch_affinity() is False
        assert os.sched_getaffinity(0) == {min(launch)}
        monkeypatch.delenv("KARML_KEEP_CPU_AFFINITY")
        assert cpu_affinity.restore_launch_affinity() is True
        assert frozenset(os.sched_getaffinity(0)) == launch
        assert "launch CPU set restored" in capsys.readouterr().out
        assert cpu_affinity.restore_launch_affinity() is False   # nothing left to undo
    finally:
        os.sched_setaffinity(0, launch)


def test_ml_only_fast_path_needs_the_explicit_flag(capsys):
    """--no-include-mm alone keeps the ML-only atom-pair path; with --jaxmd-molpair-mm the MM builder stays on and the
    fast path skips LJ and Coulomb."""
    import argparse

    from karml.cli.run.jaxmd_runner import resolve_molpair_ml_only

    a = argparse.Namespace(include_mm=False, molpair_mm=None)
    assert resolve_molpair_ml_only(a) is False and a.include_mm is False
    assert "--jaxmd-molpair-mm" in capsys.readouterr().out
    a = argparse.Namespace(include_mm=False, molpair_mm=True)
    assert resolve_molpair_ml_only(a) is True and a.include_mm is True and a.molpair_ml_only is True
    a = argparse.Namespace(include_mm=False, molpair_mm=False)
    assert resolve_molpair_ml_only(a) is False and a.include_mm is False
    a = argparse.Namespace(include_mm=True, molpair_mm=True)
    assert resolve_molpair_ml_only(a) is False and a.include_mm is True
    assert capsys.readouterr().out == ""
