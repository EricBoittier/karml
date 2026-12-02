"""Energy/force callables for the hole-finding samplers (bond scans, ring-polymer beads).

Every sampler in this package works with a plain batched callable

    energy_forces(R) -> (E, F)     R: (B, n, 3) Angstrom, E: (B,) eV, F: (B, n, 3) eV/Angstrom

so toy potentials (tests) and trained checkpoints plug in the same way.  This module provides
the PhysNet adapter for karml checkpoints (portable ``{params, config}`` JSON or Orbax), evaluated
in float64 by default.  Float64 needs ``jax_enable_x64``; it is switched on by
:func:`enable_x64` (called by the CLI and by :func:`load_physnet_energy`), never at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

EnergyForces = Callable[[np.ndarray], "tuple[np.ndarray, np.ndarray]"]


def enable_x64() -> None:
    """Turn on JAX float64 globally (needed before float64 model evaluation)."""
    import jax

    jax.config.update("jax_enable_x64", True)


@dataclass
class PhysNetEnergy:
    """Batched float64 (or float32) PhysNet energy/forces for one fixed composition.

    ``jax_fn`` is the jitted single-geometry ``positions -> (E, F)`` function in JAX, exposed so
    the JAX ring-polymer integrator can call it inside ``lax.scan`` without host round trips.
    """

    name: str
    Z: np.ndarray
    jax_fn: Callable
    jax_batch: Callable
    dtype: str = "float64"

    def __call__(self, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import jax.numpy as jnp

        R = np.asarray(R, dtype=np.float64)
        single = R.ndim == 2
        Rb = R[None] if single else R
        E, F = self.jax_batch(jnp.asarray(Rb, dtype=self.dtype))
        E, F = np.asarray(E, dtype=np.float64), np.asarray(F, dtype=np.float64)
        return (E[0], F[0]) if single else (E, F)


def load_physnet_energy(checkpoint: str | Path, Z, *, dtype: str = "float64", use_ema: bool = True,
                        name: str | None = None) -> PhysNetEnergy:
    """Load a karml PhysNet checkpoint as a :class:`PhysNetEnergy` for atomic numbers ``Z``.

    Uses the same loader as ``karml physnet-evaluate`` (``_load_physnet_checkpoint``), with the
    model padded to exactly ``len(Z)`` atoms and a dense neighbour list (no padding atoms), so the
    energy is that of the isolated monomer/dimer in the training convention of the checkpoint.
    """
    import jax
    import jax.numpy as jnp
    from e3x import ops

    from karml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

    if dtype == "float64":
        enable_x64()
    Z = np.asarray(Z, dtype=np.int32).reshape(-1)
    n = len(Z)
    _, params, model = _load_physnet_checkpoint(Path(checkpoint), n, use_ema=use_ema)
    ftype = jnp.float64 if dtype == "float64" else jnp.float32
    params = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, ftype) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x, params
    )
    dst, src = ops.sparse_pairwise_indices(n)
    Zj = jnp.asarray(Z)
    dstj, srcj = jnp.asarray(dst, jnp.int32), jnp.asarray(src, jnp.int32)

    def energy(pos):
        out = model.apply(params, atomic_numbers=Zj, positions=pos, dst_idx=dstj, src_idx=srcj)
        return out["energy"].reshape(())

    def e_and_f(pos):
        e, g = jax.value_and_grad(energy)(pos)
        return e, -g

    batch = jax.jit(jax.vmap(e_and_f))
    return PhysNetEnergy(name=name or Path(checkpoint).stem, Z=Z, jax_fn=e_and_f, jax_batch=batch, dtype=dtype)


def numpy_energy(fn_single: Callable[[np.ndarray], tuple[float, np.ndarray]]) -> EnergyForces:
    """Wrap a single-geometry ``R -> (E, F)`` numpy function into the batched convention."""

    def batched(R):
        R = np.asarray(R, dtype=np.float64)
        if R.ndim == 2:
            return fn_single(R)
        out = [fn_single(r) for r in R]
        return np.array([o[0] for o in out], dtype=np.float64), np.stack([o[1] for o in out])

    return batched


def call_batched(energy_forces: EnergyForces, R: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``energy_forces`` over ``R`` (B, n, 3) in chunks (keeps vmap memory bounded)."""
    R = np.asarray(R, dtype=np.float64)
    Es, Fs = [], []
    for i in range(0, len(R), batch):
        chunk = R[i:i + batch]
        m = len(chunk)
        if len(R) > batch and m < batch:  # pad the tail so a jitted vmap sees one shape only
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], batch - m, axis=0)])
        e, f = energy_forces(chunk)
        Es.append(np.asarray(e, dtype=np.float64).reshape(-1)[:m])
        Fs.append(np.asarray(f, dtype=np.float64).reshape(-1, R.shape[1], 3)[:m])
    if not Es:
        return np.zeros(0), np.zeros((0, R.shape[1], 3))
    return np.concatenate(Es), np.concatenate(Fs)
