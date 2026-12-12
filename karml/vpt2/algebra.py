"""VPT2 algebra for asymmetric (and non-degenerate) tops, vectorised in JAX.

Given harmonic frequencies, the cubic force constants phi_ijk and the
semi-diagonal quartic constants phi_iijj in dimensionless normal coordinates
(all in cm^-1), the rotational constants B and the Coriolis zetas, compute the
anharmonic constants chi_ij, the Fermi-resonance list, the VPT2 fundamentals,
overtones and two-quantum combination bands, and the VPT2 zero-point energy
including the G0 term.

Conventions follow the Watson Hamiltonian
H = sum_i w_i/2 (p_i^2 + q_i^2) + 1/6 sum phi_ijk q_i q_j q_k + 1/24 sum phi_ijkl q_i q_j q_k q_l + Coriolis,
as used by pyvpt2 (Nelson & Sherrill), CFOUR, Gaussian (Barone 2005) and SPECTRO.

Port notice: the chi_ij / G0 expressions, the Fermi-resonance detection
(Martin et al. 1995 criterion |phi|^4 / (256 d^3) for 2w_i ~ w_j and
|phi|^4 / (64 d^3) for w_i + w_j ~ w_k), the deperturbation of the resonant
denominators and the polyad (GVPT2) solver are translated from pyvpt2
(https://github.com/philipmnel/pyvpt2, files ``pyvpt2/vpt2.py`` and
``pyvpt2/fermi_solver.py``, commit ab6b5b8d), Copyright 2021-2024 Philip Nelson,
BSD 3-Clause licence; see LICENSE-pyvpt2 in this directory and THIRD_PARTY_NOTICES.md. The loops were rewritten as
masked array expressions; degenerate (linear/symmetric-top) modes are not
handled here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class VPT2Algebra:
    """Output of :func:`vpt2_algebra` (cm^-1, mode indices 0-based over the vibrational modes)."""

    omega: np.ndarray
    active: np.ndarray
    chi: np.ndarray
    nu: np.ndarray  # fundamentals with the chosen Fermi treatment (deperturbed when fermi=True)
    overtone: np.ndarray  # 2 nu_i (absolute)
    combination: np.ndarray  # nu_i + nu_j (absolute), i != j
    zpe_harmonic: float
    zpe_vpt2: float
    g0: float
    fermi1: list = field(default_factory=list)  # (k, i): 2 w_i ~ w_k
    fermi2: list = field(default_factory=list)  # (k, i, j): w_i + w_j ~ w_k, i < j
    nu_gvpt2: np.ndarray | None = None  # variational polyad treatment (GVPT2)
    gvpt2_updated: list = field(default_factory=list)


def _resonance_tensor(w, phi3, act, fermi, omega_thresh, k_thresh):
    """R[t, a, b] = True if (t, (a, b)) is a Fermi resonance, as in pyvpt2's fermi_list."""
    n = w.shape[0]
    eye = jnp.eye(n, dtype=bool)
    actpair = act[:, None] & act[None, :]
    # type 1: 2 w_i ~ w_j, stored at R[j, i, i]
    phi_iij = jnp.einsum("iij->ij", phi3)
    d1 = jnp.abs(2.0 * w[:, None] - w[None, :])
    k1 = phi_iij**4 / (256.0 * d1**3)
    f1 = (d1 <= omega_thresh) & (k1 >= k_thresh) & actpair & ~eye  # [i, j]
    # type 2: w_i + w_j ~ w_k (distinct), stored at R[k, i, j]
    d2 = jnp.abs(w[:, None, None] + w[None, :, None] - w[None, None, :])  # [i, j, k]
    k2 = phi3**4 / (64.0 * d2**3)
    distinct = ~eye[:, :, None] & ~eye[:, None, :] & ~eye[None, :, :]
    act3 = act[:, None, None] & act[None, :, None] & act[None, None, :]
    f2 = (d2 <= omega_thresh) & (k2 >= k_thresh) & distinct & act3  # [i, j, k]
    R = jnp.transpose(f2, (2, 0, 1))  # [k, i, j]
    diag_idx = jnp.arange(n)
    R = R.at[:, diag_idx, diag_idx].set(f1.T)  # R[j, i, i] = f1[i, j]
    return jnp.where(fermi, R, jnp.zeros_like(R)), f1, f2


@jax.jit
def _vpt2_core(omega, phi3, phi4, B, zeta, act, fermi, linear, omega_thresh, k_thresh):
    n = omega.shape[0]
    a = act.astype(omega.dtype)
    w = jnp.where(act, omega, 1.0)
    phi3 = phi3 * a[:, None, None] * a[None, :, None] * a[None, None, :]
    phi4 = phi4 * a[:, None] * a[None, :]
    eye = jnp.eye(n, dtype=bool)

    R, f1, f2 = _resonance_tensor(w, phi3, act, fermi, omega_thresh, k_thresh)

    # ---- chi_ii -------------------------------------------------------------
    phi_iik = jnp.einsum("iik->ik", phi3)  # [i, k]
    wi = w[:, None]
    wk = w[None, :]
    res_ii = jnp.einsum("kii->ik", R)  # (k, (i, i))
    t_res = phi_iik**2 / 2.0 * (1.0 / (2.0 * wi + wk) + 4.0 / wk)
    t_non = (8.0 * wi**2 - 3.0 * wk**2) * phi_iik**2 / (wk * (4.0 * wi**2 - wk**2))
    t_ii = jnp.where(res_ii, t_res, t_non) * a[None, :]
    chi_diag = (jnp.diagonal(phi4) - jnp.sum(t_ii, axis=1)) / 16.0

    # ---- chi_ij, i != j -------------------------------------------------------
    Wi = w[:, None, None]
    Wj = w[None, :, None]
    Wk = w[None, None, :]
    S = Wi + Wj + Wk
    A_ = Wi + Wj - Wk
    B_ = -Wi + Wj + Wk
    C_ = Wi - Wj + Wk
    D = A_ * S * C_ * (Wi - Wj - Wk)
    c1 = jnp.transpose(R, (1, 2, 0))  # R[k, i, j] -> [i, j, k]
    c2 = R  # R[i, j, k]
    c3 = jnp.transpose(R, (1, 0, 2))  # R[j, i, k] -> [i, j, k]
    d_c1 = -0.5 * (1.0 / S + 1.0 / B_ + 1.0 / C_)
    d_c2 = -0.5 * (1.0 / S - 1.0 / A_ + 1.0 / C_)
    d_c3 = -0.5 * (1.0 / S - 1.0 / A_ + 1.0 / B_)
    d_non = 2.0 * Wk * (Wi**2 + Wj**2 - Wk**2) / D
    delta_ij = jnp.where(c1, d_c1, jnp.where(c2, d_c2, jnp.where(c3, d_c3, d_non)))
    e_c1 = 1.0 / S - 1.0 / C_ - 1.0 / B_
    e_c2 = 1.0 / S - 1.0 / A_ - 1.0 / C_
    e_c3 = 1.0 / S - 1.0 / A_ - 1.0 / B_
    e_non = -8.0 * Wi * Wj * Wk / D
    delta_0 = jnp.where(c1, e_c1, jnp.where(c2, e_c2, jnp.where(c3, e_c3, e_non)))

    ak = a[None, None, :]
    cubic_sum = jnp.sum(jnp.where(ak > 0, phi3**2 * delta_ij, 0.0), axis=2)
    ii_jj = jnp.einsum("ik,jk,k->ij", phi_iik, phi_iik, a / w)
    rot = jnp.einsum("a,aij->ij", B, zeta**2)
    cor = 4.0 * (w[:, None] ** 2 + w[None, :] ** 2) / (w[:, None] * w[None, :]) * rot
    chi_off = (phi4 - ii_jj + cor + cubic_sum) / 4.0
    pair = (a[:, None] * a[None, :]) > 0
    chi = jnp.where(eye, jnp.diag(chi_diag), jnp.where(pair, chi_off, 0.0))
    chi = jnp.where(pair, chi, 0.0)

    # ---- G0 -------------------------------------------------------------------
    phi_iii = jnp.einsum("iii->i", phi3)
    g = jnp.sum(a * (jnp.diagonal(phi4) - 7.0 / 9.0 * phi_iii**2 / w))
    phi_ijj = jnp.einsum("ijj->ij", phi3)
    res_ijj = jnp.einsum("ijj->ij", R)  # (i, (j, j))
    g_res = -3.0 * w[None, :] * phi_ijj**2 / (4.0 * w[:, None] ** 2 + 2.0 * w[:, None] * w[None, :])
    g_non = 3.0 * w[:, None] * phi_ijj**2 / (4.0 * w[None, :] ** 2 - w[:, None] ** 2)
    offdiag = pair & ~eye
    g += jnp.sum(jnp.where(offdiag, jnp.where(res_ijj, g_res, g_non), 0.0))
    idx = jnp.arange(n)
    ordered = (idx[:, None, None] < idx[None, :, None]) & (idx[None, :, None] < idx[None, None, :])
    act3 = (a[:, None, None] * a[None, :, None] * a[None, None, :]) > 0
    g += jnp.sum(jnp.where(ordered & act3, 2.0 * phi3**2 * delta_0, 0.0))
    upper = (idx[:, None] < idx[None, :]) & pair
    zsum = jnp.sum(jnp.where(upper[None], zeta**2, 0.0), axis=(1, 2))
    g += jnp.where(linear, 0.0, -16.0 * jnp.sum(B * (1.0 + 2.0 * zsum)))
    g0 = g / 64.0

    # ---- energies -------------------------------------------------------------
    real = omega > 0
    zpe_h = 0.5 * jnp.sum(jnp.where(real, omega, 0.0))
    chi_upper = jnp.sum(jnp.where(upper, chi, 0.0))
    inactive_real = (~act) & real
    zpe = g0 + jnp.sum(a * 0.5 * (omega + 0.5 * chi_diag)) + 0.25 * chi_upper
    zpe += 0.5 * jnp.sum(jnp.where(inactive_real, omega, 0.0))

    chi_row = jnp.sum(jnp.where(offdiag, chi, 0.0), axis=1)
    nu = jnp.where(act, omega + 2.0 * chi_diag + 0.5 * chi_row, omega)
    overtone = jnp.where(act, 2.0 * omega + 6.0 * chi_diag + chi_row, 2.0 * omega)
    band = nu[:, None] + nu[None, :] + chi
    band = jnp.where(offdiag, band, 0.0)
    return dict(chi=chi, nu=nu, overtone=overtone, band=band, zpe_h=zpe_h, zpe=zpe, g0=g0, f1=f1, f2=f2)


def vpt2_algebra(
    omega_cm,
    phi3_cm,
    phi4_iijj_cm,
    B_cm,
    zeta,
    *,
    active=None,
    linear: bool = False,
    fermi: bool = True,
    gvpt2: bool = True,
    fermi_omega_thresh: float = 200.0,
    fermi_k_thresh: float = 1.0,
) -> VPT2Algebra:
    """Second-order vibrational perturbation theory from a quartic force field.

    Parameters
    ----------
    omega_cm : (n,) harmonic frequencies (cm^-1).
    phi3_cm : (n, n, n) cubic force constants in dimensionless normal coordinates (cm^-1).
    phi4_iijj_cm : (n, n) semi-diagonal quartic constants phi_iijj (cm^-1).
    B_cm : (3,) equilibrium rotational constants (cm^-1).
    zeta : (3, n, n) Coriolis coupling constants (principal axes).
    active : (n,) bool; modes treated harmonically and decoupled when False
        (pyvpt2's ``VPT2_OMEGA_THRESH`` omission; use for imaginary or near-free rotor modes).
    fermi : deperturb the resonant terms (DVPT2), as pyvpt2's ``FERMI=True``.
    gvpt2 : additionally diagonalise the Fermi polyads (pyvpt2's ``GVPT2=True``).
    """
    from .providers import require_x64

    require_x64()
    omega = np.asarray(omega_cm, dtype=np.float64)
    n = omega.size
    act = np.ones(n, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    out = _vpt2_core(
        jnp.asarray(omega),
        jnp.asarray(phi3_cm, dtype=jnp.float64),
        jnp.asarray(phi4_iijj_cm, dtype=jnp.float64),
        jnp.asarray(B_cm, dtype=jnp.float64),
        jnp.asarray(zeta, dtype=jnp.float64),
        jnp.asarray(act),
        jnp.asarray(bool(fermi)),
        jnp.asarray(bool(linear)),
        jnp.asarray(float(fermi_omega_thresh)),
        jnp.asarray(float(fermi_k_thresh)),
    )
    out = {k: np.asarray(v) for k, v in out.items()}
    f1 = [(int(j), int(i)) for i, j in zip(*np.nonzero(out["f1"]))] if fermi else []
    f2 = [(int(k), int(i), int(j)) for i, j, k in zip(*np.nonzero(out["f2"])) if i < j] if fermi else []
    res = VPT2Algebra(
        omega=omega,
        active=act,
        chi=out["chi"],
        nu=out["nu"],
        overtone=out["overtone"],
        combination=out["band"],
        zpe_harmonic=float(out["zpe_h"]),
        zpe_vpt2=float(out["zpe"]),
        g0=float(out["g0"]),
        fermi1=sorted(f1),
        fermi2=sorted(f2),
    )
    if fermi and gvpt2:
        phi3 = np.asarray(phi3_cm, dtype=np.float64)
        res.nu_gvpt2, res.gvpt2_updated = _gvpt2(res, phi3)
    return res


# ---------------------------------------------------------------------------
# GVPT2 polyads (translated from pyvpt2/fermi_solver.py, BSD-3-Clause)
# ---------------------------------------------------------------------------


def _gvpt2(res: VPT2Algebra, phi3: np.ndarray):
    """Diagonalise the Fermi polyads built from the deperturbed levels."""
    interactions = []  # (left_state, nu_left, right_state, nu_right, coupling)
    for k, i in res.fermi1:
        interactions.append(((k,), res.nu[k], (i, i), res.overtone[i], phi3[k, i, i] / 4.0))
    for k, i, j in res.fermi2:
        interactions.append(((k,), res.nu[k], (i, j), res.combination[i, j], phi3[k, i, j] / (2.0 * np.sqrt(2.0))))
    polyads: list[dict] = []
    for left, nl, right, nr, c in interactions:
        hits = [p for p in polyads if left in p["nu"] or right in p["nu"]]
        if not hits:
            polyads.append({"nu": {left: nl, right: nr}, "c": {(left, right): c}})
            continue
        target = hits[0]
        for other in hits[1:]:
            target["nu"].update(other["nu"])
            target["c"].update(other["c"])
            polyads.remove(other)
        target["nu"].update({left: nl, right: nr})
        target["c"][(left, right)] = c
    nu = res.nu.copy()
    updated = []
    for p in polyads:
        states = list(p["nu"])
        index = {s: i for i, s in enumerate(states)}
        H = np.diag([p["nu"][s] for s in states])
        for (s1, s2), c in p["c"].items():
            H[index[s1], index[s2]] = H[index[s2], index[s1]] = c
        evals, evecs = np.linalg.eigh(H)
        weight = evecs**2
        assign = {}
        for _ in range(len(evals)):
            row, col = np.unravel_index(np.argmax(weight), weight.shape)
            assign[row] = evals[col]
            weight[row, :] = -1.0
            weight[:, col] = -1.0
        for s, i in index.items():
            if len(s) == 1:
                nu[s[0]] = assign[i]
                updated.append(s[0])
    return nu, sorted(updated)
