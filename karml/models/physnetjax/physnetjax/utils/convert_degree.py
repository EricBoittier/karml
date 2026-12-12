"""Reduce the angular degree (``max_degree``) of a trained PhysNet (e3x) checkpoint, e.g. L=1 -> L=0.

The lower-degree model has the same features / iterations / n_res / basis / cutoff. Its parameter tree is a
subset of the higher-degree one up to degree axes, so every leaf of the target is obtained from the source by

* **copy**   -- identical shape (embeddings, radial filters and dense layers of the even-scalar ``0+`` channels,
  readout, ZBL, energy bias);
* **slice**  -- same rank, smaller along degree axes: keep the leading (degree-0 / even-parity) entries. For the
  ``MessagePass_*/tensor`` kernels, shape (P1, L1+1, P2, L2+1, Pout, Lout+1, F), this keeps exactly the
  (0, 0 -> 0) coupling path;
* **drop**   -- source leaves with no counterpart (the ``1-`` vector-channel kernels of dense and filter layers).

The converted model is NOT equivalent to its parent: in the L=1 model the scalar channels also receive
(1, 1 -> 0) contributions, which are removed. It is a warm start, to be fine-tuned. The conversion is exact when
those contributions vanish (all degree>0 weights zero), which the unit test checks.

  python -m karml.models.physnetjax.physnetjax.utils.convert_degree parent_best.json child_L0.json --max-degree 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _flat(tree: Any, prefix: tuple = ()) -> dict[tuple, Any]:
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flat(v, prefix + (k,)))
    else:
        out[prefix] = tree
    return out


def _unflat(flat: dict[tuple, Any]) -> dict:
    root: dict = {}
    for path, v in flat.items():
        d = root
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = v
    return root


def reduce_params_degree(src_params: dict, template: dict) -> tuple[dict, list[dict]]:
    """Map ``src_params`` onto the leaf shapes of ``template`` (same nesting). Returns (params, report rows)."""
    fs, ft = _flat(src_params), _flat(template)
    out, rows = {}, []
    for path, tleaf in ft.items():
        tshape = tuple(np.shape(tleaf))
        if path not in fs:
            raise KeyError(f"target leaf {'/'.join(map(str, path))} has no source counterpart")
        s = np.asarray(fs[path])
        if s.shape == tshape:
            out[path] = s.copy()
            rows.append(dict(leaf="/".join(map(str, path)), action="copied", src=s.shape, dst=tshape))
            continue
        if s.ndim != len(tshape) or any(t > q for t, q in zip(tshape, s.shape)):
            raise ValueError(f"incompatible leaf {'/'.join(map(str, path))}: source {s.shape} -> target {tshape}")
        out[path] = s[tuple(slice(0, t) for t in tshape)].copy()
        rows.append(dict(leaf="/".join(map(str, path)), action="sliced", src=s.shape, dst=tshape))
    for path, s in fs.items():
        if path not in ft:
            rows.append(dict(leaf="/".join(map(str, path)), action="dropped", src=np.shape(s), dst=None))
    return _unflat(out), rows


def format_report(rows: list[dict]) -> str:
    w = max(len(r["leaf"]) for r in rows)
    lines = [f"{'leaf':{w}s}  {'action':8s}  source -> target"]
    for r in sorted(rows, key=lambda r: (r["action"], r["leaf"])):
        lines.append(f"{r['leaf']:{w}s}  {r['action']:8s}  {r['src']} -> {r['dst']}")
    n = {a: sum(r["action"] == a for r in rows) for a in ("copied", "sliced", "dropped")}
    lines.append(f"copied {n['copied']}, sliced {n['sliced']}, dropped {n['dropped']}")
    return "\n".join(lines)


def build_template(config: dict, max_degree: int, natoms: int = 20):
    """(model, params template) of the reduced-degree model built from a checkpoint config."""
    import e3x
    import jax
    import jax.numpy as jnp

    from karml.models.physnetjax.physnetjax.models.model import PhysNet
    from karml.utils.model_checkpoint import build_physnet_from_config

    cfg = dict(config, max_degree=int(max_degree))
    model = build_physnet_from_config(cfg, model_cls=PhysNet, max_padded_atoms=natoms)
    z = jnp.ones((natoms,), jnp.int32)
    R = jnp.asarray(np.random.default_rng(0).normal(size=(natoms, 3)) * 2.0, jnp.float32)
    dst, src = e3x.ops.sparse_pairwise_indices(natoms)
    params = model.init(jax.random.PRNGKey(0), atomic_numbers=z, positions=R, dst_idx=dst, src_idx=src)
    return model, params


def convert_checkpoint(src: str | Path, dst: str | Path, max_degree: int = 0, natoms: int = 20, verbose: bool = True):
    """Portable ``{params, config}`` JSON -> reduced-degree portable JSON. Returns the report rows."""
    from karml.utils.model_checkpoint import json_to_params, normalize_flax_params_for_apply

    loaded = json_to_params(Path(src), backend="jax")
    config = loaded["config"]
    src_params = normalize_flax_params_for_apply(loaded["params"], backend="jax")
    model, template = build_template(config, max_degree, natoms)
    new, rows = reduce_params_degree(
        {k: v for k, v in src_params.items()}, {k: v for k, v in template.items()}
    )
    inner = new["params"] if "params" in new else new
    payload = {"params": _jsonable(inner), "config": _jsonable(model.return_attributes()),
               "degree_reduction": {"source": str(src), "source_max_degree": int(config.get("max_degree", -1)),
                                    "max_degree": int(max_degree),
                                    "counts": {a: sum(r["action"] == a for r in rows) for a in ("copied", "sliced", "dropped")}}}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as fh:
        json.dump(payload, fh)
    if verbose:
        print(format_report(rows))
    return rows


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return np.asarray(x).tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--max-degree", type=int, default=0)
    ap.add_argument("--natoms", type=int, default=20, help="padding used only to build the template")
    a = ap.parse_args(argv)
    convert_checkpoint(a.src, a.dst, a.max_degree, a.natoms)


if __name__ == "__main__":
    main()
