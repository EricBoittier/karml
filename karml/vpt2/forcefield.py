"""Cubic and semi-diagonal quartic force constants in dimensionless normal coordinates.

Two routes:

* :func:`autodiff_force_field` - exact derivatives of a JAX energy function
  ``E(x_bohr) -> Eh`` along ``x = x0 + T q`` (jax.hessian, jacfwd, nested jvp).
* :func:`fd_hessian_force_field` / :func:`fd_gradient_force_field` - finite
  differences of Cartesian Hessians (or gradients) at displaced geometries along
  the normal modes, the standard recipe used by pyvpt2, CFOUR, Gaussian and ORCA
  for electronic-structure methods. Default step 0.05 in reduced coordinates
  (pyvpt2 ``DISP_SIZE``; ORCA ``AnharmDisp``).

All returned constants are in Hartree; multiply by HARTREE_TO_WAVENUMBER for cm^-1.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def autodiff_force_field(energy_fn: Callable, x0_bohr, T):
    """Exact (phi2, phi3, phi4_iijj) in Hartree from autodiff of ``energy_fn(x_bohr_flat) -> Eh``.

    ``T`` is (3N, n) bohr per unit dimensionless coordinate. One nested forward-mode
    pass per normal mode (vmapped) gives the cubic row phi[e, :, :] and the
    semi-diagonal quartic phi[:, :, e, e]; no Cartesian 3rd/4th-order tensors are formed.
    For repeated use, prefer :class:`karml.vpt2.providers.JaxEnergyProvider`, which caches the compilation.
    """
    from .providers import JaxEnergyProvider

    p = JaxEnergyProvider(np.zeros(np.asarray(T).shape[0] // 3, dtype=int), energy_fn, label="autodiff")
    phi2, phi3, phi4, _ = p.force_field(x0_bohr, T, method="autodiff")
    return phi2, phi3, phi4


def _symmetrize3(phi3):
    out = np.zeros_like(phi3)
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        out += np.transpose(phi3, perm)
    return out / 6.0


def fd_hessian_richardson_force_field(hessian_fn: Callable, x0_bohr, T, *, step: float = 0.025, modes=None, hessian0=None):
    """Richardson-extrapolated FD of Hessians: (4 F(step/2) - F(step)) / 3, error O(step^4).

    4 n Hessians. With exact float64 Hessians (JAX autodiff) this reproduces the exact
    autodiff force field to ~1e-4 cm^-1 without compiling third/fourth-derivative graphs.
    Returns (phi2, phi3, phi4_iijj, max_asym) like :func:`fd_hessian_force_field`.
    """
    H0 = hessian_fn(np.asarray(x0_bohr, dtype=np.float64).reshape(-1)) if hessian0 is None else hessian0
    p2, a3, a4, s1 = fd_hessian_force_field(hessian_fn, x0_bohr, T, step=step, modes=modes, hessian0=H0)
    _, b3, b4, s2 = fd_hessian_force_field(hessian_fn, x0_bohr, T, step=0.5 * step, modes=modes, hessian0=H0)
    return p2, (4.0 * b3 - a3) / 3.0, (4.0 * b4 - a4) / 3.0, max(s1, s2)


def fd_hessian_force_field(hessian_fn: Callable, x0_bohr, T, *, step: float = 0.05, modes=None, hessian0=None):
    """(phi2, phi3, phi4_iijj, max_asym) in Hartree from central differences of Cartesian Hessians.

    ``hessian_fn(x_flat_bohr) -> (3N, 3N)`` Eh/bohr^2. Requires 2 n Hessians.
    ``max_asym`` is the largest disagreement (Eh) between the independent
    finite-difference routes to the same phi_ijk, a numerical-noise diagnostic
    (pyvpt2's ``check_cubic``).
    """
    x0 = np.asarray(x0_bohr, dtype=np.float64).reshape(-1)
    T = np.asarray(T, dtype=np.float64)
    n = T.shape[1]
    modes = list(range(n)) if modes is None else list(modes)
    H0 = hessian_fn(x0) if hessian0 is None else np.asarray(hessian0)
    Hq0 = T.T @ H0 @ T
    hp, hn = {}, {}
    for i in modes:
        hp[i] = T.T @ np.asarray(hessian_fn(x0 + step * T[:, i])) @ T
        hn[i] = T.T @ np.asarray(hessian_fn(x0 - step * T[:, i])) @ T
    phi3 = np.zeros((n, n, n))
    phi4 = np.zeros((n, n))
    for i in modes:
        phi3[i] = (hp[i] - hn[i]) / (2.0 * step)
        for j in modes:
            phi4[j, i] = (hp[i][j, j] + hn[i][j, j] - 2.0 * Hq0[j, j]) / step**2
    sym = _symmetrize3(phi3)
    sel = np.ix_(modes, modes, modes)
    max_asym = float(np.abs(phi3[sel] - sym[sel]).max()) * 2.0
    phi4 = 0.5 * (phi4 + phi4.T)
    return Hq0, sym, phi4, max_asym


def fd_gradient_force_field(gradient_fn: Callable, x0_bohr, T, *, step: float = 0.05, modes=None, gradient0=None):
    """(phi3, phi4_iijj) in Hartree from gradients at normal-mode displacements.

    Second-order scheme of pyvpt2 ``FD="GRADIENT"`` (Schneider & Thiel 1989 type):
    single displacements +-1, +-3 and double displacements (+-1, +-1).
    Needs 4 n + 2 n (n - 1) gradients. ``gradient_fn(x_flat_bohr) -> (3N,)`` Eh/bohr.
    """
    x0 = np.asarray(x0_bohr, dtype=np.float64).reshape(-1)
    T = np.asarray(T, dtype=np.float64)
    n = T.shape[1]
    modes = list(range(n)) if modes is None else list(modes)
    d = step

    def gq(disp):
        x = x0.copy()
        for i, s in disp:
            x = x + s * d * T[:, i]
        return T.T @ np.asarray(gradient_fn(x)).reshape(-1)

    g0 = T.T @ (np.asarray(gradient_fn(x0)).reshape(-1) if gradient0 is None else np.asarray(gradient0).reshape(-1))
    g1 = {(i, s): gq([(i, s)]) for i in modes for s in (-3, -1, 1, 3)}
    g2 = {}
    for a_idx, i in enumerate(modes):
        for j in modes[a_idx + 1 :]:
            for si in (-1, 1):
                for sj in (-1, 1):
                    g = gq([(i, si), (j, sj)])
                    g2[(i, si, j, sj)] = g
                    g2[(j, sj, i, si)] = g
    phi3 = np.zeros((n, n, n))
    phi4 = np.zeros((n, n))
    for i in modes:
        phi4[i, i] = (g1[(i, 3)][i] - 3 * g1[(i, 1)][i] + 3 * g1[(i, -1)][i] - g1[(i, -3)][i]) / (8 * d**3)
        phi3[i, i, i] = (g1[(i, 1)][i] + g1[(i, -1)][i] - 2 * g0[i]) / d**2
    for i in modes:
        for j in modes:
            if i == j:
                continue
            v = (g1[(j, 1)][i] + g1[(j, -1)][i] - 2 * g0[i]) / d**2
            phi3[i, j, j] = phi3[j, j, i] = phi3[j, i, j] = v
            q = g2[(i, 1, j, 1)][i] + g2[(i, 1, j, -1)][i] - 2 * g1[(i, 1)][i]
            q -= g2[(i, -1, j, 1)][i] + g2[(i, -1, j, -1)][i] - 2 * g1[(i, -1)][i]
            phi4[i, j] = q / (2 * d**3)
    for i in modes:
        for j in modes:
            for k in modes:
                if len({i, j, k}) < 3:
                    continue
                v = g2[(j, 1, k, 1)][i] + g2[(j, -1, k, -1)][i] + 2 * g0[i]
                v -= g1[(j, 1)][i] + g1[(k, 1)][i] + g1[(j, -1)][i] + g1[(k, -1)][i]
                phi3[i, j, k] = v / (2 * d**2)
    return _symmetrize3(phi3), 0.5 * (phi4 + phi4.T)
