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


_JIT_CACHE: dict = {}


def _jitted(energy_fn: Callable, key=None):
    """Jitted energy/gradient/Hessian/force-field functions of ``energy_fn(params, x)``.

    Cached per ``key`` (default: the function object), so several checkpoints of the
    same architecture and molecule (e.g. training seeds) share one XLA compilation:
    the parameters are traced arguments, not baked-in constants.
    """
    import jax
    import jax.numpy as jnp

    key = energy_fn if key is None else key
    if key in _JIT_CACHE:
        return _JIT_CACHE[key]

    def ff(params, x0, T):
        n = T.shape[1]
        hess_q = jax.hessian(lambda q: energy_fn(params, x0 + T @ q))
        q0 = jnp.zeros(n, dtype=x0.dtype)

        def along(e):
            # one nested forward pass per mode e: cubic row phi[e, :, :] and its derivative along e,
            # whose diagonal is the semi-diagonal quartic phi[a, a, e, e]
            row = lambda q: jax.jvp(hess_q, (q,), (e,))[1]
            c, d = jax.jvp(row, (q0,), (e,))
            return c, jnp.diagonal(d)

        phi3, p4 = jax.vmap(along)(jnp.eye(n, dtype=x0.dtype))
        return hess_q(q0), phi3, p4.T

    fns = {
        "energy": jax.jit(energy_fn),
        "gradient": jax.jit(jax.grad(energy_fn, argnums=1)),
        "value_and_grad": jax.jit(jax.value_and_grad(energy_fn, argnums=1)),
        "hessian": jax.jit(jax.hessian(energy_fn, argnums=1)),
        "force_field": jax.jit(ff),
    }
    _JIT_CACHE[key] = fns
    return fns


class JaxEnergyProvider:
    """Exact-derivative provider around a JAX energy function.

    ``energy_fn(x_bohr_flat) -> Eh``, or ``energy_fn(params, x)`` with ``params`` given.
    Energy, gradient, Hessian and the normal-coordinate force field are each jitted
    once (cached across providers that share ``cache_key``).
    """

    kind = "autodiff"

    def __init__(self, atomic_numbers, energy_fn: Callable, *, params=None, label: str = "jax", cache_key=None,
                 check_x64: bool = True):
        if check_x64:
            require_x64()
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.label = label
        if params is None:
            f = energy_fn
            energy_fn = lambda p, x: f(x)  # noqa: E731
            params = ()
        self.params = params
        self._energy_fn = energy_fn
        self._fns = _jitted(energy_fn, cache_key)
        self._x_dtype = np.float64

    def _x(self, x):
        return np.asarray(x, dtype=np.float64).reshape(-1)

    def energy(self, x):
        return float(self._fns["energy"](self.params, self._x(x)))

    def gradient(self, x):
        return np.asarray(self._fns["gradient"](self.params, self._x(x)), dtype=np.float64)

    def value_and_grad(self, x):
        e, g = self._fns["value_and_grad"](self.params, self._x(x))
        return float(e), np.asarray(g, dtype=np.float64)

    def hessian(self, x):
        H = np.asarray(self._fns["hessian"](self.params, self._x(x)), dtype=np.float64)
        return 0.5 * (H + H.T)

    def _h(self, x):  # raw (unsymmetrised) Hessian, for tests
        return np.asarray(self._fns["hessian"](self.params, self._x(x)))

    def force_field(self, x0, T, *, method: str = "autodiff", step: float = 0.05, modes=None):
        from .forcefield import _symmetrize3, fd_hessian_force_field

        if method == "autodiff":
            phi2, phi3, phi4 = self._fns["force_field"](self.params, self._x(x0), np.asarray(T, dtype=np.float64))
            phi3 = _symmetrize3(np.asarray(phi3, dtype=np.float64))
            phi4 = np.asarray(phi4, dtype=np.float64)
            return np.asarray(phi2, dtype=np.float64), phi3, 0.5 * (phi4 + phi4.T), {"method": "autodiff"}
        if method == "fd_hessian":
            phi2, phi3, phi4, asym = fd_hessian_force_field(self.hessian, x0, T, step=step, modes=modes)
            return phi2, phi3, phi4, {"method": "fd_hessian", "step": step, "max_cubic_route_diff_Eh": asym}
        if method == "fd_hessian_richardson":
            from .forcefield import fd_hessian_richardson_force_field

            phi2, phi3, phi4, asym = fd_hessian_richardson_force_field(self.hessian, x0, T, step=step, modes=modes)
            return phi2, phi3, phi4, {"method": method, "step": step, "max_cubic_route_diff_Eh": asym}
        if method == "fd_gradient":
            from .forcefield import fd_gradient_force_field

            phi3, phi4 = fd_gradient_force_field(self.gradient, x0, T, step=step, modes=modes)
            return None, phi3, phi4, {"method": "fd_gradient", "step": step}
        raise ValueError(f"unknown force-field method {method!r}")


# ---------------------------------------------------------------------------
# karml PhysNet checkpoints
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _physnet_dtype(dtype):
    """Set PhysNet's module-level layer dtype (hard-coded float32) while tracing."""
    import karml.models.physnetjax.physnetjax.models.model as physnet_model

    old = physnet_model.DTYPE
    physnet_model.DTYPE = dtype
    try:
        yield
    finally:
        physnet_model.DTYPE = old


PRECISIONS = ("float64", "mixed", "float32")


class KarmlCheckpointProvider(JaxEnergyProvider):
    """A karml PhysNet checkpoint (portable JSON or Orbax) as an exact-derivative provider.

    The model energy (eV, ``E = E_total - n E_ref``) is converted to Hartree; the
    constant offset does not affect VPT2.

    ``precision``:

    * ``"float64"`` (default): parameters cast to float64 and PhysNet's hard-coded
      float32 ``Dense``/``Embed`` dtype switched to float64 while tracing.
    * ``"mixed"``: float64 coordinates and parameters, but PhysNet's float32 layers
      left as they are (karml's normal inference setting).
    * ``"float32"``: parameters, coordinates and layers in float32. With
      ``jax_enable_x64`` on, some constants inside e3x/PhysNet still promote part of
      the graph to float64; with x64 off the model runs fully in float32. Results are
      returned as float64 NumPy arrays either way.

    The ZBL term keeps float32 inside its 0.6 A switching window; it is exactly
    zero for all pair distances beyond ``zbl_cutoff`` (checked).

    Providers built from checkpoints with the same architecture, molecule and
    precision share one compilation (parameters are traced arguments).
    """

    def __init__(self, checkpoint, atomic_numbers, *, use_ema: bool = True, precision: str = "float64"):
        import json

        import jax
        import jax.numpy as jnp

        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if precision != "float32":
            require_x64()
        from karml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

        z = np.asarray(atomic_numbers, dtype=int)
        n = int(z.size)
        path, params, model = _load_physnet_checkpoint(Path(checkpoint), n, use_ema=use_ema)
        pdt = jnp.float32 if precision == "float32" else jnp.float64
        params = jax.tree_util.tree_map(
            lambda a: jnp.asarray(a, pdt) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a,
            params,
        )
        cdt = jnp.float32 if precision == "float32" else jnp.float64
        ii, jj = np.nonzero(~np.eye(n, dtype=bool))
        dst, src = jnp.asarray(ii), jnp.asarray(jj)
        zj = jnp.asarray(z)
        seg = jnp.zeros(n, dtype=jnp.int32)
        bmask = jnp.ones(ii.size, dtype=cdt)
        amask = jnp.ones(n, dtype=cdt)
        self.checkpoint = str(path)
        self.model = model
        self.precision = precision
        self.zbl_cutoff = float(getattr(model, "zbl_cutoff", 0.0) or 0.0) if getattr(model, "zbl", False) else 0.0
        to_ang = jnp.asarray(BOHR_TO_ANGSTROM, cdt)
        ev_to_ha = jnp.asarray(EV_TO_HARTREE, cdt)

        def energy_fn(p, x_bohr):
            r = (x_bohr.astype(cdt) * to_ang).reshape(n, 3)
            out = model.apply(
                p,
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
            return (jnp.sum(out["energy"]) * ev_to_ha).astype(jnp.float64)

        try:
            arch = json.dumps(model.return_attributes(), sort_keys=True, default=str)
        except Exception:  # pragma: no cover - unusual model classes
            arch = str(id(model))
        key = ("karml-physnet", arch, tuple(z.tolist()), precision)
        self._layer_dtype = jnp.float32 if precision in ("mixed", "float32") else jnp.float64
        super().__init__(
            z, energy_fn, params=params, label=f"karml:{Path(checkpoint).name}", cache_key=key, check_x64=precision != "float32"
        )

    def _check_zbl(self, x):
        if self.zbl_cutoff <= 0:
            return
        r = np.asarray(x).reshape(-1, 3) * BOHR_TO_ANGSTROM
        d = np.linalg.norm(r[:, None] - r[None], axis=-1)[np.triu_indices(len(r), 1)]
        if d.min() < self.zbl_cutoff + 0.05:
            raise RuntimeError(f"pair distance {d.min():.3f} A inside the float32 ZBL window")

    def energy(self, x):
        with _physnet_dtype(self._layer_dtype):
            return super().energy(x)

    def gradient(self, x):
        self._check_zbl(x)
        with _physnet_dtype(self._layer_dtype):
            return super().gradient(x)

    def value_and_grad(self, x):
        with _physnet_dtype(self._layer_dtype):
            return super().value_and_grad(x)

    def hessian(self, x):
        self._check_zbl(x)
        with _physnet_dtype(self._layer_dtype):
            return super().hessian(x)

    def _h(self, x):
        with _physnet_dtype(self._layer_dtype):
            return super()._h(x)

    def force_field(self, x0, T, **kw):
        self._check_zbl(x0)
        with _physnet_dtype(self._layer_dtype):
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
