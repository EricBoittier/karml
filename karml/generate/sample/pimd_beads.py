"""Ring-polymer (path-integral) bead sampling as an active-learning probe for model holes.

Why: nuclear quantum effects spread each atom over a ring of P beads.  For a C-H stretch at
300 K the bead cloud reaches well past the classical turning point, so beads visit stretched
bonds that classical MD at the same temperature (and near-equilibrium training data) never
does.  If the model has a hole there (a false well beyond a barrier), the beads find it.
Collected bead configurations are scored (committee force disagreement, bond lengths beyond the
training range, X-H bonds past a scan-detected barrier) and a diverse subset is picked by FPS for
labelling.

Contents

* :func:`run_pimd` - minimal gas-phase RPMD/PIMD integrator in JAX: normal-mode free ring-polymer
  propagation (exact), PILE-L thermostat (Ceriotti et al., J. Chem. Phys. 133, 124104 (2010)),
  OBABO splitting, independent replicas batched with ``vmap``.  P = 1 is classical Langevin MD
  with the same code path.  Convention: every bead feels the full potential V and the ring
  polymer is sampled at T_P = P T (omega_P = P k_B T / hbar).
* :func:`read_ipi_beads` - read i-PI per-bead xyz trajectories instead (``*.pos_<bead>.xyz``).
* :func:`score_configurations`, :func:`select_for_labelling` - committee/extrapolation scores and
  FPS selection; :func:`write_selection` writes npz (training contract) + ORCA inputs.

Units: Angstrom, fs, eV, amu, K.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

HBAR_EV_FS = 0.6582119569  # eV fs
KB_EV_K = 8.617333262e-5  # eV / K
ACC = 0.009648533212  # (eV / A) / amu -> A / fs^2
BOHR_A = 0.529177210903


def masses_for(Z, isotopes: Mapping[int, float] | None = None) -> np.ndarray:
    """Most-abundant-isotope masses (amu); ``isotopes`` overrides per element, e.g. ``{1: 2.014101778}`` (D)."""
    from ase.data import atomic_masses

    table = {1: 1.00782503223, 6: 12.0, 7: 14.00307400443, 8: 15.99491461957, 17: 34.968852682}
    m = np.array([table.get(int(z), float(atomic_masses[int(z)])) for z in Z], float)
    for z, mz in (isotopes or {}).items():
        m[np.asarray(Z) == int(z)] = float(mz)
    return m


def normal_mode_matrix(P: int) -> tuple[np.ndarray, np.ndarray]:
    """Real orthonormal bead -> normal-mode matrix ``C`` (P, P) (q_nm = C.T @ q) and the
    dimensionless free ring-polymer frequencies ``2 sin(k pi / P)`` (multiply by omega_P)."""
    j = np.arange(P)
    C = np.zeros((P, P))
    C[:, 0] = 1.0 / np.sqrt(P)
    for k in range(1, P):
        if k < P / 2:
            C[:, k] = np.sqrt(2.0 / P) * np.cos(2 * np.pi * j * k / P)
        elif k == P / 2:
            C[:, k] = (-1.0) ** j / np.sqrt(P)
        else:
            C[:, k] = np.sqrt(2.0 / P) * np.sin(2 * np.pi * j * k / P)
    # i-PI ordering pairs cos/sin modes of the same |k|: frequencies follow the |k| of each column
    kk = np.array([min(k, P - k) for k in range(P)])
    w = 2.0 * np.sin(kk * np.pi / P)
    return C, w


@dataclass
class PIMDConfig:
    n_beads: int = 16
    temperature: float = 300.0
    dt: float = 0.25
    n_steps: int = 40000
    stride: int = 20
    n_replicas: int = 1
    tau_centroid: float = 100.0  # fs; PILE-L centroid friction 1/tau
    seed: int = 0
    equil_steps: int = 0  # steps discarded before recording
    init_noise: float = 0.0  # A, random bead displacement at start


@dataclass
class PIMDResult:
    frames: np.ndarray  # (n_frames, n_rep, P, N, 3) float32
    time_fs: np.ndarray
    kcv: np.ndarray  # (n_frames, n_rep) centroid-virial kinetic energy, eV
    kprim_temp: np.ndarray  # (n_frames, n_rep) bead kinetic temperature / P, K (thermostat check)
    epot: np.ndarray  # (n_frames, n_rep) bead-averaged potential, eV
    config: PIMDConfig
    masses: np.ndarray
    wall_s: float = 0.0
    n_force_evals: int = 0
    meta: dict = field(default_factory=dict)


def run_pimd(force_fn: Callable, R0, masses, cfg: PIMDConfig, *, progress: Callable | None = None) -> PIMDResult:
    """Run gas-phase PIMD (``n_beads`` > 1) or classical Langevin MD (``n_beads`` = 1).

    ``force_fn(pos (N, 3)) -> (E, F)`` must be a JAX-traceable single-geometry function
    (e.g. :attr:`PhysNetEnergy.jax_fn`).  Replicas start from ``R0`` with independent velocities.
    """
    import time

    import jax
    import jax.numpy as jnp

    P, nrep = int(cfg.n_beads), int(cfg.n_replicas)
    R0 = np.asarray(R0, float)
    N = R0.shape[0]
    m = np.asarray(masses, float)
    kT = KB_EV_K * cfg.temperature
    kTP = kT * P
    omega_P = kTP / HBAR_EV_FS  # 1/fs
    C, wk = normal_mode_matrix(P)
    wk = wk * omega_P
    dt = float(cfg.dt)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    Cj = jnp.asarray(C, dtype)
    wkj = jnp.asarray(wk, dtype)
    # exact free ring-polymer propagator per mode
    cw = jnp.cos(wkj * dt)
    sw = jnp.sin(wkj * dt)
    sw_over_w = jnp.where(wkj > 0, sw / jnp.where(wkj > 0, wkj, 1.0), dt)
    # PILE-L friction per mode
    gam = np.where(wk > 0, 2.0 * wk, 1.0 / cfg.tau_centroid)
    c1 = jnp.asarray(np.exp(-gam * dt / 2), dtype)
    c2 = jnp.sqrt(1.0 - c1 ** 2)
    mj = jnp.asarray(m, dtype)
    sig_v = jnp.sqrt(kTP / mj * ACC)  # (N,) thermal velocity std at T_P, A/fs
    inv_m = jnp.asarray(ACC / m, dtype)[:, None]

    def forces(q):  # q (rep, P, N, 3)
        flat = q.reshape(-1, N, 3)
        e, f = jax.vmap(force_fn)(flat)
        return e.reshape(nrep, P), f.reshape(nrep, P, N, 3)

    def to_nm(x):
        return jnp.einsum("jk,rjna->rkna", Cj, x)

    def from_nm(x):
        return jnp.einsum("jk,rkna->rjna", Cj, x)

    def o_step(v, key):
        vn = to_nm(v)
        xi = jax.random.normal(key, vn.shape, dtype)
        vn = c1[None, :, None, None] * vn + c2[None, :, None, None] * sig_v[None, None, :, None] * xi
        return from_nm(vn)

    def a_step(q, v):
        qn, vn = to_nm(q), to_nm(v)
        c = cw[None, :, None, None]
        s = sw_over_w[None, :, None, None]
        w = wkj[None, :, None, None]
        qn2 = c * qn + s * vn
        vn2 = -w * jnp.sin(w * dt) * qn + c * vn
        return from_nm(qn2), from_nm(vn2)

    def step(carry, _):
        q, v, f, e, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        v = o_step(v, k1)
        v = v + 0.5 * dt * f * inv_m
        q, v = a_step(q, v)
        e, f = forces(q)
        v = v + 0.5 * dt * f * inv_m
        v = o_step(v, k2)
        return (q, v, f, e, key), None

    def observe(q, v, f, e):
        qc = q.mean(axis=1, keepdims=True)
        kcv = 1.5 * N * kT - 0.5 / P * jnp.sum((q - qc) * f, axis=(1, 2, 3))
        ke = 0.5 * jnp.sum(mj[None, None, :, None] * v ** 2, axis=(1, 2, 3)) / ACC
        tkin = 2.0 * ke / (3 * N * P * KB_EV_K) / P
        return kcv, tkin, e.mean(axis=1)

    @jax.jit
    def advance(carry):
        carry, _ = jax.lax.scan(step, carry, None, length=cfg.stride)
        q, v, f, e, _ = carry
        return carry, (q, *observe(q, v, f, e))

    @jax.jit
    def burn(carry):
        carry, _ = jax.lax.scan(step, carry, None, length=max(1, cfg.equil_steps))
        return carry

    rng = np.random.default_rng(cfg.seed)
    q0 = np.broadcast_to(R0, (nrep, P, N, 3)).copy()
    if cfg.init_noise > 0:
        q0 += cfg.init_noise * rng.standard_normal(q0.shape)
    v0 = rng.standard_normal((nrep, P, N, 3)) * np.sqrt(kTP / m * ACC)[None, None, :, None]
    q = jnp.asarray(q0, dtype)
    v = jnp.asarray(v0, dtype)
    e, f = forces(q)
    carry = (q, v, f, e, jax.random.PRNGKey(cfg.seed))
    t0 = time.time()
    if cfg.equil_steps > 0:
        carry = burn(carry)
    n_frames = cfg.n_steps // cfg.stride
    frames = np.zeros((n_frames, nrep, P, N, 3), np.float32)
    kcv = np.zeros((n_frames, nrep))
    tk = np.zeros((n_frames, nrep))
    ep = np.zeros((n_frames, nrep))
    done = 0
    for i in range(n_frames):
        carry, (qf, k, t, e_) = advance(carry)
        frames[i], kcv[i], tk[i], ep[i] = np.asarray(qf), np.asarray(k), np.asarray(t), np.asarray(e_)
        done = i + 1
        if not np.all(np.isfinite(frames[i])):
            break
        if progress is not None:
            progress(i, n_frames)
    wall = time.time() - t0
    return PIMDResult(
        frames=frames[:done], time_fs=(np.arange(done) + 1) * cfg.stride * dt, kcv=kcv[:done], kprim_temp=tk[:done],
        epot=ep[:done], config=cfg, masses=m, wall_s=wall,
        n_force_evals=int((cfg.equil_steps + done * cfg.stride) * P * nrep),
    )


def harmonic_kcv_exact(k_spring: float, mass: float, T: float, P: int, dof: int = 3) -> float:
    """Exact finite-P ring-polymer average of the centroid-virial kinetic energy, isotropic harmonic V = k r^2 / 2.

    <K_cv> = dof [ kT/2 + (k / 2P) sum_{n>=1} <Q_n^2> ],  <Q_n^2> = k_B T_P / (k + m w_n^2 / ACC).
    """
    kT = KB_EV_K * T
    kTP = kT * P
    _, w = normal_mode_matrix(P)
    w = w * kTP / HBAR_EV_FS
    Q2 = kTP / (k_spring + mass * w[1:] ** 2 / ACC)
    return dof * (0.5 * kT + 0.5 * k_spring / P * Q2.sum())


def harmonic_kinetic_quantum(k_spring: float, mass: float, T: float, dof: int = 3) -> float:
    """P -> infinity limit: dof * (hbar w / 4) coth(beta hbar w / 2)."""
    w = np.sqrt(k_spring * ACC / mass)
    x = HBAR_EV_FS * w / (2 * KB_EV_K * T)
    return dof * HBAR_EV_FS * w / 4 / np.tanh(x)


# --------------------------------------------------------------------------- i-PI input


_UNIT_RE = re.compile(r"(\w*)\{(\w+)\}")


def read_ipi_xyz(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Frames (F, N, 3) in Angstrom and symbols from one i-PI xyz file (honours ``positions{unit}``)."""
    frames, syms = [], None
    with open(path) as fh:
        while True:
            line = fh.readline()
            if not line.strip():
                break
            n = int(line)
            comment = fh.readline()
            # first "<quantity>{unit}" that is not the cell's (i-PI: "positions{angstrom}  cell{atomic_unit}")
            units = [u for q, u in _UNIT_RE.findall(comment) if q != "cell"]
            scale = BOHR_A if (units and units[0] in ("atomic_unit", "bohr")) else 1.0
            rows = [fh.readline().split() for _ in range(n)]
            syms = [r[0] for r in rows]
            frames.append(np.array([[float(x) for x in r[1:4]] for r in rows]) * scale)
    return np.array(frames), syms or []


def read_ipi_beads(paths: Sequence[str | Path]) -> tuple[np.ndarray, np.ndarray]:
    """Stack i-PI per-bead files (one per bead, e.g. ``sim.pos_00.xyz`` ...) -> (F, P, N, 3), Z."""
    from ase.data import atomic_numbers

    data = [read_ipi_xyz(p) for p in sorted(map(str, paths))]
    nf = min(len(d[0]) for d in data)
    X = np.stack([d[0][:nf] for d in data], axis=1)
    Z = np.array([atomic_numbers[s] for s in data[0][1]])
    return X, Z


# --------------------------------------------------------------------------- analysis & scoring


def bond_lengths(X: np.ndarray, bonds: Sequence[tuple[int, int]]) -> np.ndarray:
    """Bond lengths (..., n_bonds) for configurations X (..., N, 3) and a fixed (reference) topology."""
    a = np.array([b[0] for b in bonds])
    b = np.array([b[1] for b in bonds])
    return np.linalg.norm(X[..., b, :] - X[..., a, :], axis=-1)


def first_passage(r: np.ndarray, threshold: float, time_fs: np.ndarray) -> np.ndarray:
    """Per replica: first time (fs) any bead/bond exceeds ``threshold``; NaN if never.  r: (F, rep, ...)."""
    hit = (r > threshold).reshape(r.shape[0], r.shape[1], -1).any(-1)
    out = np.full(r.shape[1], np.nan)
    for k in range(r.shape[1]):
        idx = np.flatnonzero(hit[:, k])
        if len(idx):
            out[k] = time_fs[idx[0]]
    return out


def committee_spread(X: np.ndarray, committee: Sequence[Callable], batch: int = 256) -> dict:
    """Committee disagreement on configurations X (M, N, 3): max-atom |std F| and std E (eV)."""
    from karml.generate.sample.model_energy import call_batched

    Es, Fs = [], []
    for ef in committee:
        e, f = call_batched(ef, X, batch=batch)
        Es.append(e)
        Fs.append(f)
    Es, Fs = np.array(Es), np.array(Fs)
    sf = np.linalg.norm(Fs.std(axis=0), axis=-1).max(axis=-1)
    return {"sigma_F": sf, "sigma_E": Es.std(axis=0), "E": Es, "mean_F": Fs.mean(axis=0)}


def score_configurations(X: np.ndarray, Z, bonds: Sequence[tuple[int, int]], *, train_ranges: Mapping | None = None,
                         hole_thresholds: Mapping[tuple[int, int], float] | None = None,
                         committee: Sequence[Callable] | None = None) -> dict:
    """Scores for candidate configurations X (M, N, 3).

    * ``excess``: largest bond length beyond the training max for its element pair (A, 0 if inside);
    * ``in_hole``: any bond past its scan-detected barrier location (``hole_thresholds[(i, j)]``);
    * ``sigma_F`` / ``sigma_E``: committee disagreement (if ``committee`` is given).
    """
    from ase.data import chemical_symbols

    Z = np.asarray(Z)
    r = bond_lengths(X, bonds)
    out = {"r_bonds": r}
    if train_ranges:
        ex = np.zeros(len(X))
        for k, (i, j) in enumerate(bonds):
            key = "-".join(sorted((chemical_symbols[int(Z[i])], chemical_symbols[int(Z[j])]),
                                  key=lambda s: (s == "H", s)))
            if key in train_ranges:
                ex = np.maximum(ex, r[:, k] - train_ranges[key]["max"])
                ex = np.maximum(ex, train_ranges[key]["min"] - r[:, k])
        out["excess"] = np.maximum(ex, 0.0)
    if hole_thresholds:
        hit = np.zeros(len(X), bool)
        for k, b in enumerate(bonds):
            th = hole_thresholds.get(tuple(b))
            if th is not None:
                hit |= r[:, k] > th
        out["in_hole"] = hit
    if committee:
        out.update(committee_spread(X, committee))
    return out


def select_for_labelling(X: np.ndarray, scores: Mapping, n_select: int, *, sigma_threshold: float | None = None,
                         seed_X: np.ndarray | None = None, seed: int = 0, Z=None) -> np.ndarray:
    """Pick ``n_select`` candidates: keep configurations that are uncertain (sigma_F > threshold) or
    extrapolating (excess > 0 or in_hole), then farthest-point sampling on inverse distances,
    seeded with ``seed_X`` (e.g. the training monomers) so picks fill gaps in the existing data.
    Pass ``Z`` to sort the descriptor within element-pair groups (robust to permuted H labels)."""
    from karml.acquisition.selection import farthest_point_sampling
    from karml.generate.sample.label_io import inverse_distance_descriptor

    keep = np.zeros(len(X), bool)
    if "sigma_F" in scores and sigma_threshold is not None:
        keep |= scores["sigma_F"] > sigma_threshold
    if "excess" in scores:
        keep |= scores["excess"] > 0
    if "in_hole" in scores:
        keep |= scores["in_hole"]
    cand = np.flatnonzero(keep)
    if len(cand) == 0:
        return cand
    D = inverse_distance_descriptor(X[cand], Z)
    if seed_X is not None and len(seed_X):
        S = inverse_distance_descriptor(seed_X, Z)
        allD = np.concatenate([S, D])
        pick = farthest_point_sampling(allD, len(S) + min(n_select, len(cand)), selected=list(range(len(S))),
                                       seed=seed)
        pick = pick[len(S):] - len(S)
    else:
        pick = farthest_point_sampling(D, min(n_select, len(cand)), seed=seed)
    return cand[np.asarray(pick, int)]


def write_selection(out_dir: str | Path, X: np.ndarray, Z, idx: np.ndarray, scores: Mapping, *, pad: int | None = None,
                    orca: bool = True, stem: str = "pimd_sel", **orca_kw) -> dict:
    """npz (training contract, unlabelled) + optional ORCA inputs for the selected rows."""
    from karml.generate.sample.label_io import write_label_npz, write_orca_inputs

    out = Path(out_dir)
    Z = np.asarray(Z)
    extra = {k: np.asarray(v)[idx] for k, v in scores.items()
             if k in ("sigma_F", "sigma_E", "excess", "in_hole") and np.asarray(v).shape[:1] == (len(X),)}
    p = write_label_npz(out / f"{stem}.npz", list(X[idx]), [Z] * len(idx), pad=pad, source_index=idx, **extra)
    res = {"npz": str(p), "n": int(len(idx))}
    if orca and len(idx):
        d = np.load(p)
        res["orca_inputs"] = len(write_orca_inputs(out / "orca", d["R"], d["Z"], d["N"], stem=stem, **orca_kw))
    return res
