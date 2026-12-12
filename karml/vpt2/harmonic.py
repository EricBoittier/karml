"""Harmonic analysis: projected mass-weighted Hessian, normal modes, rotational constants, Coriolis zetas.

All arrays are in atomic units (Hartree, bohr, electron mass) unless the name
ends in ``_cm`` (wavenumbers).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .units import AMU_TO_ME, HARTREE_TO_WAVENUMBER


@dataclass
class Harmonic:
    """Result of :func:`harmonic_analysis`."""

    x0: np.ndarray  # (N, 3) bohr, centred at the centre of mass, principal-axis frame
    masses_amu: np.ndarray  # (N,)
    omega_cm: np.ndarray  # (n_vib,) signed: negative = imaginary
    L: np.ndarray  # (3N, n_vib) orthonormal mass-weighted normal modes (principal-axis frame)
    T: np.ndarray  # (3N, n_vib) Cartesian bohr displacement per unit dimensionless q
    hessian: np.ndarray  # (3N, 3N) Cartesian Hessian, Eh/bohr^2 (principal-axis frame)
    rotor: str  # "atom", "linear" or "nonlinear"
    B_cm: np.ndarray  # (3,) rotational constants (0 for a zero moment)
    zeta: np.ndarray  # (3, n_vib, n_vib) Coriolis coupling constants
    rotation: np.ndarray  # (3, 3) input frame -> principal frame (rows are the axes)
    com: np.ndarray  # (3,) centre of mass of the input geometry (bohr)
    tr_residual: float  # max |projected TR block| of the mass-weighted Hessian

    @property
    def n_vib(self) -> int:
        return int(self.omega_cm.size)


def principal_frame(x_bohr: np.ndarray, masses_amu: np.ndarray):
    """Centre on the COM and rotate to principal axes (ascending moments).

    Returns ``(x_principal, rotation, com, moments_me_bohr2)`` where
    ``x_principal = (x - com) @ rotation.T``.
    """
    x = np.asarray(x_bohr, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(masses_amu, dtype=np.float64) * AMU_TO_ME
    com = (m[:, None] * x).sum(0) / m.sum()
    xc = x - com
    inertia = np.zeros((3, 3))
    for mi, r in zip(m, xc):
        inertia += mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    moments, vecs = np.linalg.eigh(inertia)
    rotation = vecs.T
    if np.linalg.det(rotation) < 0:
        rotation[2] *= -1.0
    return xc @ rotation.T, rotation, com, moments


def _tr_basis(x: np.ndarray, sqrt_m: np.ndarray, linear_tol: float = 1e-6):
    """Orthonormal mass-weighted translation/rotation vectors (columns)."""
    n = x.shape[0]
    vecs = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = sqrt_m
        vecs.append(v.reshape(-1))
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        v = np.cross(e[None, :], x) * sqrt_m[:, None]
        vecs.append(v.reshape(-1))
    V = np.array(vecs).T
    # Gram-Schmidt via SVD; drops the null rotation of a linear molecule
    U, s, _ = np.linalg.svd(V, full_matrices=False)
    keep = s > linear_tol * s.max()
    return U[:, keep]


def harmonic_analysis(
    x_bohr: np.ndarray,
    hessian: np.ndarray,
    masses_amu: np.ndarray,
    *,
    hessian_in_principal_frame: bool = False,
) -> Harmonic:
    """Normal-mode analysis of a Cartesian Hessian (Eh/bohr^2) at ``x_bohr``.

    Translations and rotations are projected out (Eckart, at the given
    geometry). The returned geometry, modes and Hessian are in the principal-
    axis frame, which the Coriolis constants require.
    """
    x = np.asarray(x_bohr, dtype=np.float64).reshape(-1, 3)
    n = x.shape[0]
    m_amu = np.asarray(masses_amu, dtype=np.float64)
    H = np.asarray(hessian, dtype=np.float64).reshape(3 * n, 3 * n)
    H = 0.5 * (H + H.T)
    xp, rot, com, moments = principal_frame(x, m_amu)
    if not hessian_in_principal_frame:
        R = np.kron(np.eye(n), rot)
        H = R @ H @ R.T

    m = m_amu * AMU_TO_ME
    sqrt_m = np.sqrt(m)
    inv_sqrt_m3 = np.repeat(1.0 / sqrt_m, 3)
    Hmw = H * np.outer(inv_sqrt_m3, inv_sqrt_m3)

    if n == 1:
        rotor = "atom"
    elif np.sum(moments < 1e-6 * max(moments.max(), 1.0)) >= 1:
        rotor = "linear"
    else:
        rotor = "nonlinear"

    Ptr = _tr_basis(xp, sqrt_m)
    P = np.eye(3 * n) - Ptr @ Ptr.T
    tr_residual = float(np.abs(Ptr.T @ Hmw @ Ptr).max()) if Ptr.size else 0.0
    Hp = P @ Hmw @ P
    w, V = np.linalg.eigh(Hp)
    # Drop the n_tr eigenvectors that live in the TR space (largest overlap)
    n_tr = Ptr.shape[1]
    overlap = np.sum((Ptr.T @ V) ** 2, axis=0)
    vib = np.sort(np.argsort(overlap)[: 3 * n - n_tr])
    w, L = w[vib], V[:, vib]
    order = np.argsort(w)
    w, L = w[order], L[:, order]
    # Deterministic sign: largest-|component| positive
    for k in range(L.shape[1]):
        j = np.argmax(np.abs(L[:, k]))
        if L[j, k] < 0:
            L[:, k] *= -1.0

    omega_au = np.sign(w) * np.sqrt(np.abs(w))
    omega_cm = omega_au * HARTREE_TO_WAVENUMBER
    with np.errstate(divide="ignore"):
        scale = 1.0 / np.sqrt(np.abs(omega_au))
    T = inv_sqrt_m3[:, None] * L * scale[None, :]

    with np.errstate(divide="ignore"):
        B_au = np.where(moments > 1e-6 * max(moments.max(), 1.0), 1.0 / (2.0 * moments), 0.0)
    B_cm = B_au * HARTREE_TO_WAVENUMBER

    zeta = coriolis_zeta(L, n)
    return Harmonic(
        x0=xp,
        masses_amu=m_amu,
        omega_cm=omega_cm,
        L=L,
        T=T,
        hessian=H,
        rotor=rotor,
        B_cm=B_cm,
        zeta=zeta,
        rotation=rot,
        com=com,
        tr_residual=tr_residual,
    )


def coriolis_zeta(L: np.ndarray, n_atoms: int) -> np.ndarray:
    """zeta^alpha_ij = sum_a (l_ia x l_ja)_alpha for mass-weighted modes in the principal frame."""
    l3 = L.reshape(n_atoms, 3, -1)  # (atom, xyz, mode)
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    return np.einsum("abc,nbi,ncj->aij", eps, l3, l3)
