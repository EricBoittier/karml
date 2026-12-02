"""High-level VPT2 driver: optimise -> harmonic analysis -> quartic force field -> VPT2."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .algebra import vpt2_algebra
from .harmonic import _tr_basis, harmonic_analysis
from .units import (
    AMU_TO_ME,
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    HARTREE_TO_WAVENUMBER,
    masses_for,
)


@dataclass
class VPT2Result:
    """Everything :func:`run_vpt2` computes. Frequencies and energies in cm^-1."""

    label: str
    atomic_numbers: list
    masses_amu: list
    geometry_angstrom: list  # optimised, input frame
    energy_hartree: float
    max_residual_gradient: float  # Eh/bohr, Cartesian, at the final geometry
    rms_residual_gradient: float
    omega: list  # harmonic (signed; negative = imaginary)
    nu: list  # VPT2 fundamentals, deperturbed (DVPT2) when fermi=True
    nu_gvpt2: list | None  # Fermi polyads diagonalised (GVPT2)
    nu_no_fermi: list  # plain VPT2, no resonance treatment
    chi: list  # anharmonic constants x_ij (cm^-1)
    active: list  # modes included in the anharmonic treatment
    fermi1: list  # (k, i): 2 w_i ~ w_k, 0-based mode indices
    fermi2: list  # (k, i, j): w_i + w_j ~ w_k
    zpe_harmonic: float
    zpe_vpt2: float  # resonance-free VPT2 ZPE incl. G0 (= Gaussian's ZPE(anh))
    zpe_vpt2_deperturbed: float  # pyvpt2's ZPE: Fermi-deperturbed chi and G0
    g0: float  # G0 of the resonance-free expression
    rotational_constants: list
    rotor: str
    n_imaginary: int
    low_frequency_modes: list  # flagged (< low_freq_flag), VPT2 unreliable for large-amplitude motion
    force_field: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    harmonic_modes: list | None = None  # (3N, n) mass-weighted modes, input frame
    phi3: list | None = None
    phi4_iijj: list | None = None

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    def table(self) -> str:
        lines = [f"# {self.label}", f"{'mode':>4} {'harm':>9} {'DVPT2':>9} {'GVPT2':>9} {'noFermi':>9}  flags"]
        f_modes = {}
        for k, i in self.fermi1:
            f_modes.setdefault(k, []).append(f"2v{i + 1}")
            f_modes.setdefault(i, []).append(f"->v{k + 1}")
        for k, i, j in self.fermi2:
            f_modes.setdefault(k, []).append(f"v{i + 1}+v{j + 1}")
        for m in range(len(self.omega)):
            flags = []
            if not self.active[m]:
                flags.append("harmonic-only")
            if m in self.low_frequency_modes:
                flags.append("low-freq")
            if m in f_modes:
                flags.append("Fermi:" + ",".join(f_modes[m]))
            g = self.nu_gvpt2[m] if self.nu_gvpt2 is not None else float("nan")
            lines.append(
                f"{m + 1:>4} {self.omega[m]:9.2f} {self.nu[m]:9.2f} {g:9.2f} {self.nu_no_fermi[m]:9.2f}  {' '.join(flags)}"
            )
        lines.append(
            f"ZPE harmonic {self.zpe_harmonic:.2f}  VPT2 {self.zpe_vpt2:.2f} (G0 {self.g0:.2f}) cm^-1; "
            f"max|grad| {self.max_residual_gradient:.2e} Eh/bohr"
        )
        return "\n".join(lines)


def _newton_step(x, g, H, masses_amu, min_eig=1e-8, max_step=0.3):
    """Newton step restricted to the vibrational subspace with positive curvature."""
    xr = x.reshape(-1, 3)
    m = masses_amu * AMU_TO_ME
    sm = np.sqrt(m)
    com = (m[:, None] * xr).sum(0) / m.sum()
    Ptr = _tr_basis(xr - com, sm)
    P = np.eye(x.size) - Ptr @ Ptr.T
    inv3 = np.repeat(1.0 / sm, 3)
    Hmw = P @ (H * np.outer(inv3, inv3)) @ P
    gmw = P @ (g * inv3)
    w, V = np.linalg.eigh(Hmw)
    keep = w > min_eig
    step_mw = -V[:, keep] @ ((V[:, keep].T @ gmw) / w[keep])
    dx = step_mw * inv3
    s = np.abs(dx).max()
    if s > max_step:
        dx *= max_step / s
    return dx, int((w < -min_eig).sum())


def optimize_geometry(provider, x0_bohr, masses_amu, *, gtol=1e-8, maxiter=2000, newton_iters=8, bfgs=True, log=print):
    """Minimise with BFGS on the provider gradient, then Newton-polish with its Hessian.

    Returns ``(x_bohr, info)``; ``gtol`` is the target max |gradient| (Eh/bohr).
    """
    from scipy.optimize import minimize

    x = np.asarray(x0_bohr, dtype=np.float64).reshape(-1)
    info = {"bfgs_iterations": 0, "newton_iterations": 0}
    if bfgs:
        if hasattr(provider, "value_and_grad"):
            fun, jac = provider.value_and_grad, True
        else:
            fun, jac = (lambda v: provider.energy(v)), (lambda v: provider.gradient(v))
        res = minimize(
            fun,
            x,
            jac=jac,
            method="BFGS",
            options={"gtol": gtol * 10, "maxiter": maxiter},
        )
        x = res.x
        info["bfgs_iterations"] = int(res.nit)
    for it in range(newton_iters):
        g = provider.gradient(x)
        if np.abs(g).max() < gtol:
            break
        H = provider.hessian(x)
        dx, n_neg = _newton_step(x, g, H, masses_amu)
        x = x + dx
        info["newton_iterations"] = it + 1
        info["negative_curvature_modes"] = n_neg
    g = provider.gradient(x)
    info["max_grad"] = float(np.abs(g).max())
    info["rms_grad"] = float(np.sqrt(np.mean(g**2)))
    log(f"[vpt2] optimised: max|g| {info['max_grad']:.2e} Eh/bohr after {info['bfgs_iterations']} BFGS + "
        f"{info['newton_iterations']} Newton steps")
    return x, info


def run_vpt2(
    provider_or_checkpoint,
    xyz=None,
    *,
    atomic_numbers=None,
    positions_angstrom=None,
    masses="isotope",
    optimize: bool = True,
    gtol: float = 1e-8,
    force_field: str | None = None,
    fd_step: float = 0.05,
    exclude_below: float = 1.0,
    exclude_modes=(),
    low_freq_flag: float = 200.0,
    fermi: bool = True,
    gvpt2: bool = True,
    fermi_omega_thresh: float = 200.0,
    fermi_k_thresh: float = 1.0,
    keep_force_field: bool = False,
    log=print,
) -> VPT2Result:
    """Optimise the geometry, then compute harmonic and VPT2 frequencies.

    Parameters
    ----------
    provider_or_checkpoint : a provider (see :mod:`karml.vpt2.providers`) or a path to a
        karml PhysNet checkpoint (portable JSON / Orbax), loaded with float64 autodiff.
    xyz : path of an XYZ file (first frame); or pass ``atomic_numbers`` + ``positions_angstrom``.
    masses : ``"isotope"`` (default; most abundant isotopes as Gaussian/CFOUR/Psi4), ``"average"`` or an array.
    force_field : ``"fd_hessian_richardson"`` (default for JAX providers: Richardson-extrapolated finite
        differences of exact float64 Hessians, error O(step^4), < 1e-4 cm^-1 at step 0.05), ``"autodiff"``
        (exact; compiles 3rd/4th-derivative graphs once per model architecture), ``"fd_hessian"`` or
        ``"fd_gradient"`` (defaults for PySCF HF/DFT and MP2).
    exclude_below : harmonic frequency (cm^-1) below which modes, including imaginary ones, are
        treated harmonically and decoupled (pyvpt2's VPT2_OMEGA_THRESH; default 1).
    exclude_modes : extra 0-based mode indices to treat harmonically (e.g. methyl torsions).
    low_freq_flag : modes below this (cm^-1) are flagged as large-amplitude.
    """
    from .providers import KarmlCheckpointProvider, require_x64

    require_x64()
    t_start = time.perf_counter()
    if xyz is not None:
        from ase.io import read

        atoms = read(str(xyz), index=0)
        atomic_numbers = atoms.get_atomic_numbers()
        positions_angstrom = atoms.get_positions()
    if atomic_numbers is None or positions_angstrom is None:
        raise ValueError("give xyz or atomic_numbers + positions_angstrom")
    z = np.asarray(atomic_numbers, dtype=int)
    provider = provider_or_checkpoint
    if isinstance(provider, (str, Path)):
        provider = KarmlCheckpointProvider(provider, z)
    if not np.array_equal(np.asarray(provider.atomic_numbers), z):
        raise ValueError("provider atomic numbers differ from the structure")
    m = masses_for(z, masses)
    x = np.asarray(positions_angstrom, dtype=np.float64).reshape(-1) * ANGSTROM_TO_BOHR
    timings = {}

    t = time.perf_counter()
    opt_info = {}
    if optimize:
        x, opt_info = optimize_geometry(provider, x, m, gtol=gtol, bfgs=getattr(provider, "kind", "") != "pyscf", log=log)
    timings["optimize_s"] = time.perf_counter() - t

    t = time.perf_counter()
    H = provider.hessian(x)
    g = provider.gradient(x)
    e = provider.energy(x)
    harm = harmonic_analysis(x, H, m)
    timings["hessian_s"] = time.perf_counter() - t
    omega = harm.omega_cm
    n_imag = int((omega < 0).sum())
    log(f"[vpt2] harmonic: {harm.n_vib} modes, lowest {omega[:3].round(2).tolist()} cm^-1, {n_imag} imaginary")

    active = omega >= exclude_below
    for k in exclude_modes:
        active[int(k)] = False
    low = [int(i) for i in np.nonzero(omega < low_freq_flag)[0]]

    t = time.perf_counter()
    # JAX providers: Richardson-extrapolated FD of exact float64 Hessians is the default. It matches exact
    # autodiff to <1e-4 cm^-1 and skips compiling 3rd/4th-derivative graphs (2-3x faster for a single cold run);
    # "autodiff" is faster when one compiled model is reused (e.g. several seeds in one process).
    ff_method = force_field or ("fd_hessian_richardson" if getattr(provider, "kind", "") == "autodiff" else None)
    kwargs = {"step": fd_step}
    if ff_method is not None:
        kwargs["method"] = ff_method
    if getattr(provider, "kind", "") != "autodiff":
        kwargs["modes"] = [int(i) for i in np.nonzero(active)[0]]
    # harm.T is in the principal-axis frame; x_input = com + R^T x_principal maps it back
    R = np.kron(np.eye(len(z)), harm.rotation)
    T_in = R.T @ harm.T
    phi2, phi3, phi4, ff_info = provider.force_field(x, T_in, **kwargs)
    timings["force_field_s"] = time.perf_counter() - t
    to_cm = HARTREE_TO_WAVENUMBER
    phi3_cm = phi3 * to_cm
    phi4_cm = phi4 * to_cm
    if phi2 is not None:
        diag = np.diag(phi2) * to_cm
        ff_info["max_phi2_offdiag_cm"] = float(np.abs(phi2 - np.diag(np.diag(phi2))).max() * to_cm)
        ff_info["max_phi2_diag_minus_omega_cm"] = float(np.abs(diag - np.abs(omega)).max())

    t = time.perf_counter()
    rotor_linear = harm.rotor == "linear"
    common = dict(
        active=active,
        linear=rotor_linear,
        fermi_omega_thresh=fermi_omega_thresh,
        fermi_k_thresh=fermi_k_thresh,
    )
    res = vpt2_algebra(omega, phi3_cm, phi4_cm, harm.B_cm, harm.zeta, fermi=fermi, gvpt2=gvpt2, **common)
    res_nf = vpt2_algebra(omega, phi3_cm, phi4_cm, harm.B_cm, harm.zeta, fermi=False, gvpt2=False, **common)
    timings["algebra_s"] = time.perf_counter() - t
    timings["total_s"] = time.perf_counter() - t_start

    # modes back in the input frame
    L_in = R.T @ harm.L
    x_out = (x.reshape(-1, 3)) * BOHR_TO_ANGSTROM
    ff_info.update(opt_info)
    ff_info["tr_residual"] = harm.tr_residual
    out = VPT2Result(
        label=getattr(provider, "label", "provider"),
        atomic_numbers=z.tolist(),
        masses_amu=m.tolist(),
        geometry_angstrom=x_out.tolist(),
        energy_hartree=float(e),
        max_residual_gradient=float(np.abs(g).max()),
        rms_residual_gradient=float(np.sqrt(np.mean(g**2))),
        omega=omega.tolist(),
        nu=res.nu.tolist(),
        nu_gvpt2=None if res.nu_gvpt2 is None else res.nu_gvpt2.tolist(),
        nu_no_fermi=res_nf.nu.tolist(),
        chi=res.chi.tolist(),
        active=active.tolist(),
        fermi1=res.fermi1,
        fermi2=res.fermi2,
        zpe_harmonic=res.zpe_harmonic,
        zpe_vpt2=res_nf.zpe_vpt2,
        zpe_vpt2_deperturbed=res.zpe_vpt2,
        g0=res_nf.g0,
        rotational_constants=harm.B_cm.tolist(),
        rotor=harm.rotor,
        n_imaginary=n_imag,
        low_frequency_modes=low,
        force_field=ff_info,
        timings=timings,
        harmonic_modes=L_in.tolist(),
        phi3=phi3_cm.tolist() if keep_force_field else None,
        phi4_iijj=phi4_cm.tolist() if keep_force_field else None,
    )
    return out
