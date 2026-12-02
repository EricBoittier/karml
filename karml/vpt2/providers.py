"""Derivative providers for VPT2: energy / gradient / Hessian in atomic units.

A provider exposes ``atomic_numbers`` and, in Hartree and bohr on flat (3N,)
float64 coordinates:

* ``energy(x)``, ``gradient(x)``, ``hessian(x)``
* ``force_field(x0, T)`` -> ``(phi2, phi3, phi4_iijj, info)`` in Hartree along
  ``x = x0 + T q`` (dimensionless normal coordinates).

:class:`JaxEnergyProvider` (and :class:`KarmlCheckpointProvider`) differentiate
the energy exactly with JAX. :class:`PySCFProvider` uses analytic PySCF
Hessians (HF/DFT) or gradients (MP2) and finite differences along the modes.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable

import numpy as np

from .units import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, EV_TO_HARTREE


def require_x64():
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "VPT2 needs float64: set JAX_ENABLE_X64=1 (or jax.config.update('jax_enable_x64', True)) "
            "before any JAX array is created."
        )


class JaxEnergyProvider:
    """Exact-derivative provider around a JAX energy function ``E(x_bohr_flat) -> Eh``."""

    kind = "autodiff"

    def __init__(self, atomic_numbers, energy_fn: Callable, *, label: str = "jax"):
        import jax

        require_x64()
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.label = label
        self._e = jax.jit(energy_fn)
        self._g = jax.jit(jax.grad(energy_fn))
        self._h = jax.jit(jax.hessian(energy_fn))
        self._energy_fn = energy_fn

    def energy(self, x):
        return float(self._e(np.asarray(x, dtype=np.float64).reshape(-1)))

    def gradient(self, x):
        return np.asarray(self._g(np.asarray(x, dtype=np.float64).reshape(-1)))

    def hessian(self, x):
        H = np.asarray(self._h(np.asarray(x, dtype=np.float64).reshape(-1)))
        return 0.5 * (H + H.T)

    def force_field(self, x0, T, *, method: str = "autodiff", step: float = 0.05, modes=None):
        from .forcefield import autodiff_force_field, fd_hessian_force_field

        if method == "autodiff":
            phi2, phi3, phi4 = autodiff_force_field(self._energy_fn, x0, T)
            return phi2, phi3, phi4, {"method": "autodiff"}
        if method == "fd_hessian":
            phi2, phi3, phi4, asym = fd_hessian_force_field(self.hessian, x0, T, step=step, modes=modes)
            return phi2, phi3, phi4, {"method": "fd_hessian", "step": step, "max_cubic_route_diff_Eh": asym}
        if method == "fd_gradient":
            from .forcefield import fd_gradient_force_field

            phi3, phi4 = fd_gradient_force_field(self.gradient, x0, T, step=step, modes=modes)
            return None, phi3, phi4, {"method": "fd_gradient", "step": step}
        raise ValueError(f"unknown force-field method {method!r}")


# ---------------------------------------------------------------------------
# karml PhysNet checkpoints
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _physnet_float64():
    """Make PhysNet's hard-coded float32 layer dtype float64 while tracing."""
    import jax.numpy as jnp

    import karml.models.physnetjax.physnetjax.models.model as physnet_model

    old = physnet_model.DTYPE
    physnet_model.DTYPE = jnp.float64
    try:
        yield
    finally:
        physnet_model.DTYPE = old


class KarmlCheckpointProvider(JaxEnergyProvider):
    """A karml PhysNet checkpoint (portable JSON or Orbax) as an exact-derivative provider.

    The model energy (eV, ``E = E_total - n E_ref``) is converted to Hartree;
    the constant offset does not affect VPT2. All parameters are cast to
    float64 and PhysNet's layer dtype is switched to float64 during tracing.
    The ZBL term stays float32 inside its 0.6 A switching window; it is
    exactly zero for all pair distances beyond ``zbl_cutoff`` (checked).
    """

    def __init__(self, checkpoint, atomic_numbers, *, use_ema: bool = True):
        import jax
        import jax.numpy as jnp

        require_x64()
        from karml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

        z = np.asarray(atomic_numbers, dtype=int)
        n = int(z.size)
        path, params, model = _load_physnet_checkpoint(Path(checkpoint), n, use_ema=use_ema)
        params = jax.tree_util.tree_map(
            lambda a: jnp.asarray(a, jnp.float64) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a,
            params,
        )
        ii, jj = np.nonzero(~np.eye(n, dtype=bool))
        dst, src = jnp.asarray(ii), jnp.asarray(jj)
        zj = jnp.asarray(z)
        seg = jnp.zeros(n, dtype=jnp.int32)
        bmask = jnp.ones(ii.size, dtype=jnp.float64)
        amask = jnp.ones(n, dtype=jnp.float64)
        self.checkpoint = str(path)
        self.model = model
        self.zbl_cutoff = float(getattr(model, "zbl_cutoff", 0.0) or 0.0) if getattr(model, "zbl", False) else 0.0

        def energy_fn(x_bohr):
            r = (x_bohr * BOHR_TO_ANGSTROM).reshape(n, 3)
            out = model.apply(
                params,
                atomic_numbers=zj,
                positions=r,
                dst_idx=dst,
                src_idx=src,
                batch_segments=seg,
                batch_size=1,
                batch_mask=bmask,
                atom_mask=amask,
                compute_forces=False,
            )
            return jnp.sum(out["energy"]) * EV_TO_HARTREE

        self._dtype_ctx = _physnet_float64
        with _physnet_float64():
            super().__init__(z, energy_fn, label=f"karml:{Path(checkpoint).name}")

    def _check_zbl(self, x):
        if self.zbl_cutoff <= 0:
            return
        r = np.asarray(x).reshape(-1, 3) * BOHR_TO_ANGSTROM
        d = np.linalg.norm(r[:, None] - r[None], axis=-1)[np.triu_indices(len(r), 1)]
        if d.min() < self.zbl_cutoff + 0.05:
            raise RuntimeError(f"pair distance {d.min():.3f} A inside the float32 ZBL window")

    def energy(self, x):
        with self._dtype_ctx():
            return super().energy(x)

    def gradient(self, x):
        self._check_zbl(x)
        with self._dtype_ctx():
            return super().gradient(x)

    def hessian(self, x):
        self._check_zbl(x)
        with self._dtype_ctx():
            return super().hessian(x)

    def force_field(self, x0, T, **kw):
        self._check_zbl(x0)
        with self._dtype_ctx():
            return super().force_field(x0, T, **kw)


# ---------------------------------------------------------------------------
# PySCF (CPU)
# ---------------------------------------------------------------------------


class PySCFProvider:
    """PySCF reference provider (CPU) for VPT2 validation.

    A direct PySCF driver rather than ``karml.interfaces.qc_backends.PySCFBackend``:
    that backend evaluates DFT energies/gradients through gpu4pyscf batch code and has
    no Hessian or MP2 gradient, both of which VPT2 needs.

    ``method``: ``"hf"``, ``"mp2"`` or a DFT functional name (e.g. ``"b3lyp"``).
    HF/DFT have analytic Hessians: the quartic force field comes from finite
    differences of Hessians (2 n Hessians). PySCF has no MP2 Hessian: the
    reference Hessian is a central difference of analytic gradients and the
    cubic/quartic constants come from gradients at normal-mode displacements
    (4 n + 2 n (n-1) gradients). MP2 is conventional (PySCF has no DF-MP2
    gradient) with frozen core; ``density_fit=True`` density-fits the SCF.
    """

    kind = "pyscf"

    def __init__(
        self,
        atomic_numbers,
        method: str = "hf",
        basis: str = "def2-svp",
        *,
        charge: int = 0,
        spin: int = 0,
        conv_tol: float = 1e-11,
        grid_level: int = 5,
        density_fit: bool = False,
        verbose: int = 0,
        max_memory: int = 8000,
        frozen_core: bool = True,
    ):
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.method = method.lower()
        self.basis = basis
        self.charge, self.spin = charge, spin
        self.conv_tol = conv_tol
        self.grid_level = grid_level
        self.density_fit = density_fit
        self.verbose = verbose
        self.max_memory = max_memory
        self.frozen_core = frozen_core
        self.label = f"pyscf:{self.method}/{basis}"
        self.n_calls = {"energy": 0, "gradient": 0, "hessian": 0}

    def _mol(self, x):
        from pyscf import gto

        atoms = [(int(z), tuple(r)) for z, r in zip(self.atomic_numbers, np.asarray(x).reshape(-1, 3))]
        return gto.M(
            atom=atoms,
            unit="Bohr",
            basis=self.basis,
            charge=self.charge,
            spin=self.spin,
            verbose=self.verbose,
            max_memory=self.max_memory,
            symmetry=False,
        )

    def _scf(self, x):
        from pyscf import dft, scf

        mol = self._mol(x)
        if self.method in ("hf", "mp2"):
            mf = scf.RHF(mol)
        else:
            mf = dft.RKS(mol)
            mf.xc = self.method
            mf.grids.level = self.grid_level
        if self.density_fit:
            mf = mf.density_fit()
        mf.conv_tol = self.conv_tol
        mf.conv_tol_grad = np.sqrt(self.conv_tol) * 0.1
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("SCF did not converge")
        return mf

    def _mp2(self, mf):
        # Conventional (non-RI) MP2: PySCF's DF-MP2 has no analytic gradient. Frozen core by
        # default, as ORCA/Gaussian/CFOUR (density_fit only affects the SCF part).
        from pyscf import mp
        from pyscf.data.elements import chemcore

        pt = mp.MP2(mf, frozen=chemcore(mf.mol) if self.frozen_core else None)
        pt.kernel()
        return pt

    def energy(self, x):
        self.n_calls["energy"] += 1
        mf = self._scf(x)
        if self.method == "mp2":
            return float(self._mp2(mf).e_tot)
        return float(mf.e_tot)

    def gradient(self, x):
        self.n_calls["gradient"] += 1
        mf = self._scf(x)
        if self.method == "mp2":
            return np.asarray(self._mp2(mf).nuc_grad_method().kernel()).reshape(-1)
        return np.asarray(mf.nuc_grad_method().kernel()).reshape(-1)

    def hessian(self, x, *, fd_step_bohr: float = 0.005):
        if self.method == "mp2":
            x = np.asarray(x, dtype=np.float64).reshape(-1)
            H = np.zeros((x.size, x.size))
            for a in range(x.size):
                d = np.zeros_like(x)
                d[a] = fd_step_bohr
                H[a] = (self.gradient(x + d) - self.gradient(x - d)) / (2 * fd_step_bohr)
            return 0.5 * (H + H.T)
        self.n_calls["hessian"] += 1
        mf = self._scf(x)
        h = mf.Hessian().kernel()
        n = h.shape[0]
        H = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        return 0.5 * (H + H.T)

    def force_field(self, x0, T, *, method: str | None = None, step: float = 0.05, modes=None):
        from .forcefield import fd_gradient_force_field, fd_hessian_force_field

        method = method or ("fd_gradient" if self.method == "mp2" else "fd_hessian")
        if method == "fd_hessian":
            phi2, phi3, phi4, asym = fd_hessian_force_field(self.hessian, x0, T, step=step, modes=modes)
            return phi2, phi3, phi4, {"method": method, "step": step, "max_cubic_route_diff_Eh": asym}
        if method == "fd_gradient":
            phi3, phi4 = fd_gradient_force_field(self.gradient, x0, T, step=step, modes=modes)
            return None, phi3, phi4, {"method": method, "step": step}
        raise ValueError(f"unknown force-field method {method!r}")


def angstrom_to_bohr(x):
    return np.asarray(x, dtype=np.float64) * ANGSTROM_TO_BOHR
