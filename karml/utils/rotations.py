"""Utilities for SO(3) rotational data augmentation."""

from __future__ import annotations

import e3x
import jax
import jax.numpy as jnp


def sample_random_rotations(
    key: jax.Array,
    num: int,
    perturbation: float = 1.0,
) -> jax.Array:
    """Sample ``num`` random 3x3 rotation matrices."""
    return e3x.so3.rotations.random_rotation(
        key,
        perturbation=float(perturbation),
        num=int(num),
    )


def rotate_batched_vectors(vectors: jax.Array, rotations: jax.Array) -> jax.Array:
    """Rotate vectors with per-example rotations.

    Parameters
    ----------
    vectors
        Array with shape ``(B, ..., 3)``.
    rotations
        Rotation matrices with shape ``(B, 3, 3)``.
    """
    return jnp.einsum("bij,b...j->b...i", rotations, vectors)


def rotate_batched_rank2_tensors(
    tensors: jax.Array,
    rotations: jax.Array,
) -> jax.Array:
    """Rotate rank-2 tensors with ``Q' = R Q R^T``.

    Parameters
    ----------
    tensors
        Array with shape ``(B, 3, 3)``.
    rotations
        Rotation matrices with shape ``(B, 3, 3)``.
    """
    return jnp.einsum("bij,bjk,bkl->bil", rotations, tensors, jnp.swapaxes(rotations, -1, -2))


def rotate_batched_quadrupoles(q: jax.Array, rotations: jax.Array) -> jax.Array:
    """Rotate per-structure rank-2 labels (quadrupoles) ``Q' = R Q R^T``; accepts ``(B, 3, 3)`` or flattened ``(B, 9)``."""
    q = jnp.asarray(q)
    flat = q.ndim == 2 and q.shape[-1] == 9
    q3 = q.reshape(q.shape[0], 3, 3) if flat else q
    out = rotate_batched_rank2_tensors(q3, rotations)
    return out.reshape(q.shape[0], 9) if flat else out


def is_quadrupole_label(q) -> bool:
    shp = getattr(q, "shape", ())
    return (len(shp) == 3 and tuple(shp[1:]) == (3, 3)) or (len(shp) == 2 and shp[-1] == 9)


FIXED_ROTATION_SEED = 12345


def fixed_rotations(num: int, copy: int = 0, seed: int = FIXED_ROTATION_SEED) -> "np.ndarray":
    """Deterministic uniform SO(3) rotations for rotated validation / test evaluation.

    Structure ``i`` of rotated copy ``copy`` always gets the matrix drawn from
    ``fold_in(fold_in(PRNGKey(seed), copy), i)``, so the same seed gives the same matrices on every
    call, independent of batching or of how many structures follow.  Returns ``(num, 3, 3)`` float64.
    """
    import numpy as np

    base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), int(copy))
    rots = jax.vmap(
        lambda i: e3x.so3.rotations.random_rotation(jax.random.fold_in(base, i), perturbation=1.0)
    )(jnp.arange(int(num)))
    return np.asarray(rots, dtype=np.float64)


def rotate_structure_data(data: dict, rotations, keys=("R", "F", "D", "Q", "F_int")) -> dict:
    """Copy of a per-structure data dict (numpy, leading axis = structure) with vectors rotated.

    ``R``/``F``/``F_int`` ``(n, A, 3)`` -> ``R v``; ``D`` ``(n, 3)`` -> ``R D``; ``Q`` ``(n, 3, 3)`` or ``(n, 9)``
    -> ``R Q R^T``.  All other entries (E, Z, N, ...) are shared unchanged.  Padding atoms stay at zero.
    """
    import numpy as np

    rot = np.asarray(rotations, dtype=np.float64)
    out = dict(data)
    for k in keys:
        if k not in data:
            continue
        v = np.asarray(data[k])
        if k == "Q":
            if not is_quadrupole_label(v):
                continue
            q3 = v.reshape(v.shape[0], 3, 3)
            r = np.einsum("bij,bjk,blk->bil", rot, q3, rot)
            out[k] = r.reshape(v.shape).astype(v.dtype)
        elif k == "D":
            if v.ndim == 2 and v.shape[-1] == 3:
                out[k] = np.einsum("bij,bj->bi", rot, v).astype(v.dtype)
            elif v.ndim == 3 and v.shape[1:] == (1, 3):
                out[k] = np.einsum("bij,baj->bai", rot, v).astype(v.dtype)
            else:
                raise ValueError(f"rotate_structure_data: dipole label D has shape {v.shape}, expected (n, 3)")
        elif v.ndim == 3 and v.shape[-1] == 3:
            out[k] = np.einsum("bij,baj->bai", rot, v).astype(v.dtype)
    return out
