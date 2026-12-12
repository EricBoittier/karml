"""Receptive-field (d_min < r_c) criterion for the sparse ML dimer set."""

import numpy as np
import pytest

from karml.interfaces.pycharmmInterface.mlpot.ml_pair_criterion import (
    active_dimer_mask,
    count_active_dimers,
    dimer_min_distance,
    receptive_cutoff_from_config,
    resolve_ml_pair_criterion,
)

# rigid CH2Cl2-like monomer (A)
_MOL = np.array([[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [1.0, -1.0, -0.9], [-1.0, 1.0, -0.9]])


def _box(centres, L=None):
    pos = np.concatenate([_MOL + c for c in centres])
    if L is not None:
        pos = np.mod(pos, L)  # broken molecules across the boundary must be handled
    return pos, np.arange(len(centres) + 1) * len(_MOL)


def test_resolve(monkeypatch):
    monkeypatch.delenv("KARML_ML_PAIR_CRITERION", raising=False)
    assert resolve_ml_pair_criterion() == "com"
    monkeypatch.setenv("KARML_ML_PAIR_CRITERION", "DMIN")
    assert resolve_ml_pair_criterion() == "dmin"
    assert resolve_ml_pair_criterion("com") == "com"
    with pytest.raises(ValueError):
        resolve_ml_pair_criterion("halo")


def test_receptive_cutoff_refuses_long_range():
    assert receptive_cutoff_from_config({"cutoff": 6.0, "charges": False, "zbl": True, "zbl_cutoff": 0.6}) == 6.0
    with pytest.raises(ValueError):
        receptive_cutoff_from_config({"cutoff": 6.0, "charges": True})
    with pytest.raises(ValueError):
        receptive_cutoff_from_config({"cutoff": 6.0, "efa": True})


def test_dmin_prunes_only_pairs_out_of_reach():
    # pair (0,1): R_COM 5.0 (inside switch 9, in reach); (0,2): R_COM 8.5 along x, d_min ~6.5 > r_c 6 -> pruned
    # by dmin only; (1,2): R_COM 3.5; with switch 6 the COM rule alone already removes (0,2)
    centres = [np.zeros(3), np.array([5.0, 0, 0]), np.array([8.5, 0, 0])]
    L = 30.0
    pos, off = _box([c + 14.0 for c in centres], L)
    I, J, r, dmin, act = active_dimer_mask(pos, off, L, r_on=9.0, r_c=None)
    assert act.tolist() == [True, True, True]
    _, _, _, _, act_d = active_dimer_mask(pos, off, L, r_on=9.0, r_c=6.0)
    k = int(np.nonzero((I == 0) & (J == 2))[0][0])
    assert dmin[k] >= 6.0 and not act_d[k]
    assert act_d.sum() == 2
    # switch-on <= r_c: dmin changes nothing (d_min < R_COM for these molecules)
    assert count_active_dimers(pos, off, L, 6.0, 6.0) == count_active_dimers(pos, off, L, 6.0, None)
    assert np.all(dmin[np.isfinite(dmin)] < r[np.isfinite(dmin)])


def test_periodic_image_and_jax_agree():
    jnp = pytest.importorskip("jax.numpy")
    import jax

    L = 20.0
    centres = [np.array([1.0, 10.0, 10.0]), np.array([18.0, 10.0, 10.0])]  # 3 A apart through the boundary
    pos, off = _box(centres, L)
    I, J, r, dmin, act = active_dimer_mask(pos, off, L, r_on=6.0, r_c=6.0)
    assert act.tolist() == [True] and abs(r[0] - 3.0) < 1e-9
    # same dimer as the calculator builds it: B shifted into A's image, padding rows far away
    a = _MOL + centres[0]
    b = _MOL + centres[1] - np.array([L, 0, 0])
    pad = np.array([[100.0, 200.0, 300.0]] * 3)
    pd = jnp.asarray(np.concatenate([a, b, pad]))
    got = jax.vmap(dimer_min_distance, in_axes=(0, 0, 0))(pd[None], jnp.array([5]), jnp.array([5]))
    assert abs(float(got[0]) - dmin[0]) < 1e-5
