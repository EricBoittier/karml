"""L=1 -> L=0 PhysNet weight transfer (karml.models.physnetjax.physnetjax.utils.convert_degree)."""
from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
e3x = pytest.importorskip("e3x")
import jax.numpy as jnp  # noqa: E402

from karml.models.physnetjax.physnetjax.models.model import PhysNet  # noqa: E402
from karml.models.physnetjax.physnetjax.utils.convert_degree import (  # noqa: E402
    _flat,
    _unflat,
    convert_checkpoint,
    reduce_params_degree,
)

N = 10
Z = jnp.array([6, 17, 17, 1, 1] * 2)


def _model(L):
    return PhysNet(features=8, max_degree=L, num_iterations=2, num_basis_functions=4, cutoff=6.0,
                   max_atomic_number=17, charges=False, max_padded_atoms=N, n_refinement_blocks=2,
                   zbl=True, use_energy_bias=True)


def _geom(seed=0):
    R = np.random.default_rng(seed).normal(size=(N, 3)) * 1.5
    R[5:] += np.array([4.5, 0.0, 0.0])
    return jnp.asarray(R, jnp.float32)


def _init(L):
    d, s = e3x.ops.sparse_pairwise_indices(N)
    m = _model(L)
    return m, m.init(jax.random.PRNGKey(1), atomic_numbers=Z, positions=_geom(), dst_idx=d, src_idx=s)


def _energy(m, p, R):
    d, s = e3x.ops.sparse_pairwise_indices(N)
    out = m.apply(p, atomic_numbers=Z, positions=R, dst_idx=d, src_idx=s,
                  batch_segments=jnp.zeros(N, jnp.int32), batch_size=1,
                  batch_mask=jnp.ones(len(d)), atom_mask=jnp.ones(N))
    return np.asarray(out["energy"]).reshape(-1)[0], np.asarray(out["forces"])


def test_actions_and_shapes():
    _, p1 = _init(1)
    m0, p0 = _init(0)
    new, rows = reduce_params_degree(dict(p1), dict(p0))
    acts = {r["leaf"]: r["action"] for r in rows}
    assert any(a == "dropped" and "1-" in k for k, a in acts.items())
    assert all(a == "sliced" for k, a in acts.items() if k.endswith("tensor/kernel"))
    assert all(a == "copied" for k, a in acts.items() if "Embed" in k or "energy_bias" in k or "0+" in k)
    f_new, f_t = _flat(new), _flat(dict(p0))
    assert f_new.keys() == f_t.keys()
    for k in f_t:
        assert np.shape(f_new[k]) == np.shape(f_t[k])
    # copied leaves are value-identical; tensor kernels keep the (0,0->0) entry
    f1 = _flat(dict(p1))
    for k, v in f_new.items():
        if acts["/".join(map(str, k))] == "copied":
            np.testing.assert_array_equal(v, np.asarray(f1[k]))
        else:
            np.testing.assert_array_equal(v.reshape(-1, v.shape[-1])[0], np.asarray(f1[k])[0, 0, 0, 0, 0, 0])
    e, f = _energy(m0, _unflat(f_new), _geom(3))
    assert np.isfinite(e) and np.isfinite(f).all()


def test_exact_when_higher_degree_weights_vanish():
    """With every degree>0 path zeroed in the L=1 parent, the converted L=0 model reproduces it exactly."""
    m1, p1 = _init(1)
    m0, p0 = _init(0)
    f1 = _flat(jax.tree_util.tree_map(np.asarray, dict(p1)))
    for k, v in f1.items():
        if "1-" in k:
            f1[k] = np.zeros_like(v)
        elif k[-2:] == ("tensor", "kernel"):
            w = v.copy()
            w[:, 1:] = 0; w[:, :, :, 1:] = 0; w[:, :, :, :, :, 1:] = 0
            f1[k] = w
    p1z = _unflat(f1)
    new, _ = reduce_params_degree(p1z, dict(p0))
    for seed in (3, 4):
        R = _geom(seed)
        e1, F1 = _energy(m1, p1z, R)
        e0, F0 = _energy(m0, new, R)
        assert e0 == pytest.approx(e1, rel=1e-5, abs=1e-5)
        np.testing.assert_allclose(F0, F1, rtol=1e-4, atol=1e-5)


def test_convert_checkpoint_json_roundtrip(tmp_path):
    from karml.utils.model_checkpoint import normalize_flax_params_for_apply

    m1, p1 = _init(1)
    inner = normalize_flax_params_for_apply(p1, backend="jax")["params"]
    src = tmp_path / "parent.json"
    src.write_text(json.dumps({"params": jax.tree_util.tree_map(lambda x: np.asarray(x).tolist(), inner),
                               "config": m1.return_attributes()}, default=str))
    dst = tmp_path / "child.json"
    rows = convert_checkpoint(src, dst, max_degree=0, natoms=N, verbose=False)
    d = json.loads(dst.read_text())
    assert d["config"]["max_degree"] == 0 and d["config"]["features"] == 8
    assert d["degree_reduction"]["counts"]["dropped"] == sum(r["action"] == "dropped" for r in rows) > 0
    from karml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

    _, params, model = _load_physnet_checkpoint(dst, N, use_ema=True)
    e, f = _energy(model, params, _geom(5))
    assert np.isfinite(e)
