"""Receptive-field criterion for the sparse ML dimer set (opt-in).

Dimer-wise ML evaluation forms each molecule pair as an isolated graph and uses
``E_int = E_AB - E_A - E_B``. A message-passing model with a smooth radial
cutoff ``r_c`` and no long-range channel (no learned charges / electrostatics)
builds no edge between A and B when every intermolecular atom pair is at least
``r_c`` apart. Then every atom of AB sees exactly the neighbourhood it has in A
or B alone, for any number of message passes T, so ``E_int`` and its gradient
are exactly zero. The ML dimer term is ``s(R_COM) * E_int``, so a pair needs ML
evaluation only if

    s(R_COM) > 0   (R_COM < mm_switch_on)   AND   d_min(A, B) < r_c.

Criteria (``--ml-pair-criterion`` / env ``KARML_ML_PAIR_CRITERION``):

* ``com`` (default): R_COM < mm_switch_on only (the historical behaviour).
* ``dmin``: additionally require d_min < r_c, with ``r_c`` the model's
  ``cutoff``. d_min is computed in-graph every step on the wrapped dimer
  coordinates the model sees, so no skin is needed for it.

When R_COM < mm_switch_on already implies d_min < r_c (any rigid molecule whose
atoms surround its centroid, and mm_switch_on <= r_c), ``dmin`` selects the
same set; it prunes only when mm_switch_on is larger than the receptive field.
(The T * r_c halo applies to whole-system graphs, which the dimer-wise path
does not build.)
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import numpy as np

ML_PAIR_CRITERIA = ("com", "dmin")
ENV_ML_PAIR_CRITERION = "KARML_ML_PAIR_CRITERION"


def resolve_ml_pair_criterion(value: Optional[str] = None) -> str:
    """``value`` if given, else env ``KARML_ML_PAIR_CRITERION``, else ``com``."""
    v = value if value is not None else (os.environ.get(ENV_ML_PAIR_CRITERION) or "com")
    v = str(v).strip().lower()
    if v not in ML_PAIR_CRITERIA:
        raise ValueError(f"ML pair criterion must be one of {ML_PAIR_CRITERIA}, got {v!r}")
    return v


def receptive_cutoff_from_config(config: Any) -> float:
    """Distance beyond which two molecules cannot interact through the model.

    ``config`` is a model instance or a config mapping. Refuses models with a
    channel that reaches past the graph cutoff (learned charges with
    electrostatics, EFA), for which d_min >= cutoff does not imply E_int = 0.
    """
    get = (lambda k, d=None: config.get(k, d)) if isinstance(config, dict) else (lambda k, d=None: getattr(config, k, d))
    rc = get("cutoff")
    if rc is None:
        raise ValueError("--ml-pair-criterion dmin needs a model with a 'cutoff' (PhysNet-type)")
    if bool(get("charges", False)):
        raise ValueError("--ml-pair-criterion dmin: model has learned charges (long-range electrostatics); "
                         "d_min >= cutoff does not make E_int zero. Use the com criterion.")
    if bool(get("efa", False)):
        raise ValueError("--ml-pair-criterion dmin: model uses EFA (long-range); use the com criterion.")
    zc = get("zbl_cutoff", None)
    rc = float(rc)
    if bool(get("zbl", False)) and zc is not None:
        rc = max(rc, float(zc))
    return rc


def dimer_min_distance(pos_d, na, nb):
    """Minimum A-B atom distance of one padded dimer (jax; vmap over dimers).

    ``pos_d`` (max_atoms, 3): atoms ``[0, na)`` are A, ``[na, na + nb)`` are B
    (already in one periodic image, as the model sees them); other rows are
    padding and are masked out.
    """
    import jax.numpy as jnp

    n = pos_d.shape[0]
    i = jnp.arange(n)
    ma = i < na
    mb = (i >= na) & (i < na + nb)
    d = pos_d[:, None, :] - pos_d[None, :, :]
    r2 = jnp.sum(d * d, axis=-1)
    big = jnp.asarray(1e30, r2.dtype)
    r2 = jnp.where(ma[:, None] & mb[None, :], r2, big)
    return jnp.sqrt(jnp.min(r2))


def _whole_molecules(pos: np.ndarray, off: np.ndarray, L: Optional[float]):
    mols, com = [], []
    for m in range(len(off) - 1):
        x = pos[off[m] : off[m + 1]]
        if L is not None:
            x = x - L * np.round((x - x[0]) / L)
        mols.append(x)
        com.append(x.mean(axis=0))
    return mols, np.asarray(com)


def active_dimer_mask(
    positions,
    monomer_offsets: Sequence[int],
    box_L: Optional[float],
    r_on: float,
    r_c: Optional[float] = None,
):
    """Host reference of the ML dimer set (cubic box or free space).

    Returns ``(i, j, r_com, d_min, active)`` over all pairs i < j, with the
    molecule B image chosen by the centroid minimum image (as the calculator
    wraps dimers). ``active`` = R_COM < r_on, and d_min < r_c when ``r_c`` is set.
    """
    pos = np.asarray(positions, dtype=np.float64)
    off = np.asarray(monomer_offsets, dtype=np.int64)
    L = None if box_L is None else float(box_L)
    mols, com = _whole_molecules(pos, off, L)
    M = len(mols)
    I, J = np.triu_indices(M, k=1)
    dc = com[J] - com[I]
    shift = np.zeros_like(dc) if L is None else -L * np.round(dc / L)
    r_com = np.linalg.norm(dc + shift, axis=-1)
    d_min = np.full(len(I), np.inf)
    cand = np.nonzero(r_com < float(r_on))[0]
    for k in cand:
        a = mols[I[k]]
        b = mols[J[k]] + shift[k]
        d_min[k] = np.sqrt(np.min(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)))
    active = r_com < float(r_on)
    if r_c is not None:
        active &= d_min < float(r_c)
    return I, J, r_com, d_min, active


def count_active_dimers(positions, monomer_offsets, box_L, r_on, r_c=None) -> int:
    """Count of :func:`active_dimer_mask` (for ``--ml-dimer-cap-auto``)."""
    return int(np.sum(active_dimer_mask(positions, monomer_offsets, box_L, r_on, r_c)[-1]))


def receptive_cutoff_from_checkpoint(path) -> Optional[float]:
    """``receptive_cutoff_from_config`` of a portable JSON checkpoint (``{"config": ...}``); None if unreadable.

    Used only to size the sparse slot cap; the calculator takes r_c from the loaded model.
    """
    import json
    from pathlib import Path

    try:
        p = Path(path)
        if p.is_dir():
            js = sorted(p.glob("*.json"))
            p = js[0] if js else p
        cfg = json.loads(p.read_text()).get("config")
    except Exception:
        return None
    return None if not isinstance(cfg, dict) else receptive_cutoff_from_config(cfg)
