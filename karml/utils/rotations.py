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
