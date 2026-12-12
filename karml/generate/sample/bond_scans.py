"""Hole-finding scans: rigid/relaxed bond stretches, bends, stretch x bend grids and dimer contacts.

Why: a model trained on near-equilibrium data (normal-mode sampling, MD) can have *holes* just
outside the data: a bond stretched past the largest training value can turn over into a false
well, and a short intermolecular contact can bind instead of repel.  MD at the training
temperature rarely visits these regions, so the error stays invisible until a long, hot or
path-integral simulation falls in.  A 1-D scan of every bond finds them in seconds.

Workflow (see ``docs/hole-scans.md`` and ``karml sample bond-scan --help``)::

    specs = build_scans(Z, R)                         # bonds, angles, 2-D grids, dimer contacts
    report = run_scans(Z, R, specs, {"s0": model})    # evaluate, detect defects
    write_scan_outputs(report, specs, out_dir)        # report.json, scans.npz, flagged.npz, ORCA

Conventions: Angstrom, eV, degrees for angles.  All core functions take a batched callable
``energy_forces(R: (B, n, 3)) -> (E: (B,), F: (B, n, 3))`` (see :mod:`model_energy`).

Defect detector (:func:`detect_defects`), applied to every 1-D curve E(q):

* the reference basin is the local minimum of E nearest the reference value q_ref
  (r_eq for bonds, theta_eq for bends; for contacts the outermost minimum);
* walking away from the basin on either side, E must not drop below its running maximum by
  more than ``etol`` (a drop means a turnover: a local maximum followed by a minimum, i.e. a
  false well).  Reported per side: barrier height (running max - E_basin), its location, the
  well depth (running max - well minimum), the well location and E_well - E_basin;
* ``below_equilibrium``: any point below E_basin - etol;
* ``turnover``: the first q where the analytic derivative dE/dq has the wrong sign by more than
  ``ftol`` (dE/dq < 0 on the stretched side, > 0 on the compressed side/wall);
* ``non_monotonic``: the number of sign changes of dE/dq (beyond ``ftol``) on each side.

Contacts only check the inner (repulsive) wall: the outer side legitimately flattens.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from karml.generate.sample.label_io import (
    DEFAULT_ORCA_KEYWORDS,
    write_label_npz,
    write_orca_inputs,
)
from karml.generate.sample.model_energy import EnergyForces, call_batched

# --------------------------------------------------------------------------- topology


def _covalent_radii():
    from ase.data import covalent_radii

    return covalent_radii


def bond_graph(Z, R, *, scale: float = 1.2) -> dict[int, set[int]]:
    """Adjacency from covalent radii: i-j bonded if d_ij < scale * (r_cov,i + r_cov,j)."""
    rc = _covalent_radii()
    Z = np.asarray(Z, int)
    R = np.asarray(R, float)
    n = len(Z)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    d = np.linalg.norm(R[:, None] - R[None], axis=-1)
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] < scale * (rc[Z[i]] + rc[Z[j]]):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def detect_bonds(Z, R, *, scale: float = 1.2) -> list[tuple[int, int, str]]:
    """Covalent bonds ``(i, j, cls)`` with i < j and cls ``"X-H"`` or ``"heavy-heavy"`` (H-H -> ``"H-H"``)."""
    Z = np.asarray(Z, int)
    adj = bond_graph(Z, R, scale=scale)
    out = []
    for i in range(len(Z)):
        for j in sorted(adj[i]):
            if j <= i:
                continue
            nh = int(Z[i] == 1) + int(Z[j] == 1)
            cls = "X-H" if nh == 1 else ("H-H" if nh == 2 else "heavy-heavy")
            out.append((i, j, cls))
    return out


def fragments(adj: Mapping[int, set[int]], n: int) -> list[list[int]]:
    """Connected components (molecules) of the bond graph."""
    seen, comps = set(), []
    for s in range(n):
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in adj.get(a, ()):
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        comps.append(sorted(comp))
    return comps


def side_of(adj: Mapping[int, set[int]], seed: int, block: int) -> list[int]:
    """``seed`` plus every atom reachable from it without crossing ``block``."""
    from karml.ic_scan.topology import atoms_on_side

    return atoms_on_side(adj, seed=seed, block=block)


def detect_angles(adj: Mapping[int, set[int]]) -> list[tuple[int, int, int]]:
    """Bond angles ``(i, j, k)`` with j the vertex and i < k."""
    out = []
    for j in sorted(adj):
        nb = sorted(adj[j])
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                out.append((nb[a], j, nb[b]))
    return out


# --------------------------------------------------------------------------- symmetry


def find_isometry(Z, R, fixed: Sequence[tuple[int, int]], *, tol: float = 0.02) -> np.ndarray | None:
    """Atom permutation ``p`` (Z-preserving, ``p[a] = b`` for each fixed pair) with |D - D[p][:, p]| < tol.

    Backtracking over same-element candidates; exact for the small molecules/dimers scanned here.
    Returns ``None`` when no such permutation exists.
    """
    Z = np.asarray(Z, int)
    D = np.linalg.norm(np.asarray(R)[:, None] - np.asarray(R)[None], axis=-1)
    n = len(Z)
    perm = -np.ones(n, dtype=int)
    used = np.zeros(n, dtype=bool)
    for a, b in fixed:
        if Z[a] != Z[b] or (perm[a] >= 0 and perm[a] != b) or (used[b] and perm[a] != b):
            return None
        perm[a] = b
        used[b] = True
    assigned = [a for a in range(n) if perm[a] >= 0]
    for x in assigned:
        for y in assigned:
            if abs(D[x, y] - D[perm[x], perm[y]]) > tol:
                return None
    # order the rest: heavy atoms first, then by distance to the fixed set (prunes early)
    rest = [a for a in range(n) if perm[a] < 0]
    if assigned:
        rest.sort(key=lambda a: (Z[a] == 1, float(D[a, assigned].min())))

    def place(k: int) -> bool:
        if k == len(rest):
            return True
        a = rest[k]
        done = [x for x in range(n) if perm[x] >= 0]
        for b in range(n):
            if used[b] or Z[b] != Z[a]:
                continue
            if all(abs(D[a, x] - D[b, perm[x]]) <= tol for x in done):
                perm[a] = b
                used[b] = True
                if place(k + 1):
                    return True
                perm[a] = -1
                used[b] = False
        return False

    return perm.copy() if place(0) else None


def equivalence_classes(Z, R, tuples: Sequence[tuple[int, ...]], *, tol: float = 0.02,
                        alternates: Mapping[tuple[int, ...], Sequence[tuple[int, ...]]] | None = None,
                        ) -> list[list[tuple[int, ...]]]:
    """Group ordered atom tuples that are related by a geometric symmetry of (Z, R).

    Two tuples are equivalent when an isometric atom permutation maps one onto the other
    element-wise, so a rigid scan of either gives the same curve for any invariant potential.
    Topological equivalence is *not* enough (acetone in-plane vs out-of-plane methyl H).
    ``alternates`` maps a tuple to equally valid re-orderings (e.g. an H-C-H bend may move either H).
    """
    classes: list[list[tuple[int, ...]]] = []
    for t in tuples:
        cands = [tuple(t)] + [tuple(x) for x in (alternates or {}).get(tuple(t), ())]
        placed = False
        for c in classes:
            for tt in cands:
                if find_isometry(Z, R, list(zip(c[0], tt)), tol=tol) is not None:
                    c.append(tt)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            classes.append([tuple(t)])
    return classes


# --------------------------------------------------------------------------- geometry moves


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rotation(axis, angle):
    """Rotation matrix about unit ``axis`` by ``angle`` (rad), Rodrigues."""
    a = _unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _bend_axis(R, i, j, k):
    n = np.cross(R[i] - R[j], R[k] - R[j])
    if np.linalg.norm(n) < 1e-8:  # linear: any perpendicular
        b = _unit(R[k] - R[j])
        trial = np.array([1.0, 0, 0]) if abs(b[0]) < 0.9 else np.array([0, 1.0, 0])
        n = np.cross(b, trial)
    return _unit(n)


def angle_deg(R, i, j, k) -> float:
    a, b = R[i] - R[j], R[k] - R[j]
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def stretch(R, anchor: int, mover: int, moving: Sequence[int], target: float,
            anchor_side: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Set |R_mover - R_anchor| to ``target`` by translating ``moving`` along the bond axis.

    With ``anchor_side`` the displacement is split symmetrically (both fragments move by half).
    Returns the new geometry and the tangent dR/dr (n, 3).
    """
    R = np.array(R, float)
    u = _unit(R[mover] - R[anchor])
    d = target - float(np.linalg.norm(R[mover] - R[anchor]))
    T = np.zeros_like(R)
    if anchor_side is None:
        T[list(moving)] = u
    else:
        T[list(moving)] = 0.5 * u
        T[list(anchor_side)] = -0.5 * u
    return R + d * T, T


def bend(R, i: int, j: int, k: int, moving: Sequence[int], theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Set angle i-j-k to ``theta_deg`` by rotating ``moving`` (k's side) about the bend normal through j.

    Returns the new geometry and the tangent dR/dtheta per degree (n, 3).
    """
    R = np.array(R, float)
    n = _bend_axis(R, i, j, k)
    th0 = angle_deg(R, i, j, k)
    # orientation: positive rotation about n opens or closes depending on handedness; fix sign
    rot = _rotation(n, np.radians(1.0))
    trial = (R[k] - R[j]) @ rot.T + R[j]
    tmp = R.copy()
    tmp[k] = trial
    sign = 1.0 if angle_deg(tmp, i, j, k) > th0 else -1.0
    Rot = _rotation(n, sign * np.radians(theta_deg - th0))
    mv = list(moving)
    R[mv] = (R[mv] - R[j]) @ Rot.T + R[j]
    T = np.zeros_like(R)
    T[mv] = sign * np.radians(1.0) * np.cross(n, R[mv] - R[j])
    return R, T


# --------------------------------------------------------------------------- scan specs


@dataclass
class ScanConfig:
    """What to scan and how finely.  Ranges for bonds are multiples of r_eq."""

    bond_scale: float = 1.2
    xh_range: tuple[float, float] = (0.7, 2.5)
    heavy_range: tuple[float, float] = (0.75, 2.0)
    dr: float = 0.02
    bond_mode: str = "auto"  # auto | terminal | symmetric
    angles: bool = True
    angle_half_width: float = 50.0
    dtheta: float = 2.0
    angle_limits: tuple[float, float] = (30.0, 178.0)
    grids: bool = True
    grid_range: tuple[float, float] = (0.8, 2.0)
    grid_dr: float = 0.04
    grid_dtheta: float = 10.0
    grid_half_width: float = 30.0
    contacts: bool = True
    contact_range: tuple[float, float] = (0.45, 1.6)
    contact_dr: float = 0.05
    contact_min: float = 0.8
    symmetry_tol: float = 0.02
    dedupe: bool = True


@dataclass
class Scan:
    """One scan: geometries ``R`` (G, n, 3), coordinate values ``q`` (G,), tangents dR/dq (G, n, 3)."""

    id: str
    kind: str  # bond | angle | grid | contact
    atoms: tuple[int, ...]
    label: str
    q: np.ndarray
    R: np.ndarray
    T: np.ndarray
    q_ref: float
    units: str
    bond_class: str = ""
    moving: list[int] = field(default_factory=list)
    mode: str = "terminal"
    equivalents: list[tuple[int, ...]] = field(default_factory=list)
    q2: np.ndarray | None = None  # grids: the bend angle of each point
    rows: np.ndarray | None = None  # grids: row (angle) index of each point

    def meta(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("q", "R", "T", "q2", "rows")}
        d["atoms"] = list(self.atoms)
        d["equivalents"] = [list(e) for e in self.equivalents]
        d["n_points"] = int(len(self.q))
        return d


def _grid(lo, hi, step, include=None):
    g = np.arange(lo, hi + 0.5 * step, step)
    if include is not None and not np.any(np.isclose(g, include, atol=1e-9)):
        g = np.sort(np.append(g, include))
    return np.round(g, 10)


def _sym(Z):
    from ase.data import chemical_symbols

    return [chemical_symbols[int(z)] for z in Z]


def _bond_roles(adj, Z, i, j, cls, mode):
    """(anchor, mover, moving atoms, anchor side or None, mode)."""
    if cls == "X-H":
        anchor, mover = (i, j) if Z[j] == 1 else (j, i)
    else:
        si, sj = side_of(adj, i, j), side_of(adj, j, i)
        anchor, mover = (i, j) if len(sj) <= len(si) else (j, i)
        if len(sj) == len(si) and Z[i] < Z[j]:
            anchor, mover = j, i
    ms, as_ = side_of(adj, mover, anchor), side_of(adj, anchor, mover)
    if set(ms) & set(as_):  # ring: move the atom only
        ms, as_ = [mover], [anchor]
    use = mode
    if mode == "auto":
        use = "terminal" if (cls == "X-H" or len(ms) == 1) else "symmetric"
    return anchor, mover, ms, (as_ if use == "symmetric" else None), use


def build_scans(Z, R, cfg: ScanConfig | None = None) -> list[Scan]:
    """Build every rigid scan for (Z, R): one per symmetry-unique bond, angle, X-H grid and contact."""
    cfg = cfg or ScanConfig()
    Z = np.asarray(Z, int)
    R = np.asarray(R, float)
    sym = _sym(Z)
    adj = bond_graph(Z, R, scale=cfg.bond_scale)
    bonds = detect_bonds(Z, R, scale=cfg.bond_scale)
    scans: list[Scan] = []

    # bonds -------------------------------------------------------------
    roles = {}
    ordered = []
    for i, j, cls in bonds:
        a, m, ms, as_, use = _bond_roles(adj, Z, i, j, cls, cfg.bond_mode)
        roles[(a, m)] = (cls, ms, as_, use)
        ordered.append((a, m))
    classes = equivalence_classes(Z, R, ordered, tol=cfg.symmetry_tol) if cfg.dedupe else [[t] for t in ordered]
    for c in classes:
        a, m = c[0]
        cls, ms, as_, use = roles[(a, m)]
        r0 = float(np.linalg.norm(R[m] - R[a]))
        lo, hi = cfg.xh_range if cls == "X-H" else cfg.heavy_range
        q = _grid(lo * r0, hi * r0, cfg.dr, include=r0)
        G, T = zip(*(stretch(R, a, m, ms, r, as_) for r in q))
        scans.append(Scan(
            id=f"bond:{sym[a]}{a}-{sym[m]}{m}", kind="bond", atoms=(a, m), label=f"{sym[a]}{a}-{sym[m]}{m}",
            q=q, R=np.array(G), T=np.array(T), q_ref=r0, units="A", bond_class=cls, moving=list(ms), mode=use,
            equivalents=list(c),
        ))

    # angles ------------------------------------------------------------
    angle_roles = {}
    alts: dict = {}
    if cfg.angles or cfg.grids:
        ordered = []
        for i, j, k in detect_angles(adj):
            si, sk = side_of(adj, i, j), side_of(adj, k, j)
            if set(si) & set(sk):
                si, sk = [i], [k]
            tie = len(si) == len(sk) and Z[i] == Z[k]
            # move the smaller side (ties: move the lighter end atom, i.e. H rather than Cl)
            if len(si) < len(sk) or (len(si) == len(sk) and Z[i] < Z[k]):
                i, k, si, sk = k, i, sk, si
            angle_roles[(i, j, k)] = sk
            ordered.append((i, j, k))
            if tie:  # either end may move: allow the reversed tuple
                angle_roles[(k, j, i)] = si
                alts[(i, j, k)] = [(k, j, i)]
        aclasses = (equivalence_classes(Z, R, ordered, tol=cfg.symmetry_tol, alternates=alts) if cfg.dedupe
                    else [[t] for t in ordered])
        if cfg.angles:
            for c in aclasses:
                i, j, k = c[0]
                th0 = angle_deg(R, i, j, k)
                lo = max(cfg.angle_limits[0], th0 - cfg.angle_half_width)
                hi = min(cfg.angle_limits[1], th0 + cfg.angle_half_width)
                q = _grid(lo, hi, cfg.dtheta, include=th0)
                G, T = zip(*(bend(R, i, j, k, angle_roles[(i, j, k)], t) for t in q))
                lab = f"{sym[i]}{i}-{sym[j]}{j}-{sym[k]}{k}"
                scans.append(Scan(
                    id=f"angle:{lab}", kind="angle", atoms=(i, j, k), label=lab, q=q, R=np.array(G), T=np.array(T),
                    q_ref=th0, units="deg", moving=list(angle_roles[(i, j, k)]), equivalents=list(c),
                ))

    # stretch x bend grids for X-H ----------------------------------------
    if cfg.grids:
        for s in [s for s in scans if s.kind == "bond" and s.bond_class == "X-H"]:
            a, m = s.atoms
            pick = None
            for (i, j, k) in angle_roles:  # an angle with the H as the moving end and the X as vertex
                if j == a and k == m and Z[i] > 1:
                    pick = (i, j, k)
                    break
            if pick is None:
                for (i, j, k) in angle_roles:
                    if j == a and k == m:
                        pick = (i, j, k)
                        break
            if pick is None:
                continue
            i, j, k = pick
            th0 = angle_deg(R, i, j, k)
            ths = _grid(th0 - cfg.grid_half_width, th0 + cfg.grid_half_width, cfg.grid_dtheta, include=th0)
            ths = ths[(ths >= cfg.angle_limits[0]) & (ths <= cfg.angle_limits[1])]
            rs = _grid(cfg.grid_range[0] * s.q_ref, cfg.grid_range[1] * s.q_ref, cfg.grid_dr, include=s.q_ref)
            Gs, Ts, qq, q2, rows = [], [], [], [], []
            for ri, th in enumerate(ths):
                Rb, _ = bend(R, i, j, k, [m], th)
                for r in rs:
                    g, t = stretch(Rb, a, m, [m], r)
                    Gs.append(g)
                    Ts.append(t)
                    qq.append(r)
                    q2.append(th)
                    rows.append(ri)
            lab = f"{s.label}x{sym[i]}{i}-{sym[j]}{j}-{sym[k]}{k}"
            scans.append(Scan(
                id=f"grid:{lab}", kind="grid", atoms=(a, m, i), label=lab, q=np.array(qq), R=np.array(Gs),
                T=np.array(Ts), q_ref=s.q_ref, units="A", bond_class="X-H", moving=[m], equivalents=s.equivalents,
                q2=np.array(q2), rows=np.array(rows),
            ))

    # dimer contacts --------------------------------------------------------
    frags = fragments(adj, len(Z))
    if cfg.contacts and len(frags) >= 2:
        fa, fb = frags[0], frags[1]
        D = np.linalg.norm(R[:, None] - R[None], axis=-1)
        best: dict[tuple[int, int], tuple[float, int, int]] = {}
        for a in fa:
            for b in fb:
                key = tuple(sorted((int(Z[a]), int(Z[b]))))
                if key == (1, 1):
                    continue
                if key not in best or D[a, b] < best[key][0]:
                    best[key] = (float(D[a, b]), a, b)
        for key, (d0, a, b) in sorted(best.items()):
            lo = max(cfg.contact_min, cfg.contact_range[0] * d0)
            q = _grid(lo, cfg.contact_range[1] * d0, cfg.contact_dr, include=d0)
            G, T = zip(*(stretch(R, a, b, fb, r) for r in q))
            lab = f"{sym[a]}{a}..{sym[b]}{b}"
            scans.append(Scan(
                id=f"contact:{lab}", kind="contact", atoms=(a, b), label=lab, q=q, R=np.array(G), T=np.array(T),
                q_ref=d0, units="A", bond_class="contact", moving=list(fb), mode="rigid-fragment",
                equivalents=[(a, b)],
            ))
    return scans


# --------------------------------------------------------------------------- relaxation


def _ase_calc(energy_forces: EnergyForces):
    from ase.calculators.calculator import Calculator, all_changes

    class _Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = energy_forces(np.asarray(self.atoms.get_positions())[None])
            self.results = {"energy": float(np.asarray(e).reshape(-1)[0]), "forces": np.asarray(f)[0]}

    return _Calc()


def relax(Z, R, energy_forces: EnergyForces, *, fix_bond: tuple[int, int] | None = None, fmax: float = 0.01,
          steps: int = 500) -> tuple[np.ndarray, bool]:
    """BFGS relaxation with the model (optionally holding one bond length fixed)."""
    from ase import Atoms
    from ase.constraints import FixBondLength
    from ase.optimize import BFGS

    atoms = Atoms(numbers=np.asarray(Z, int), positions=np.asarray(R, float))
    atoms.calc = _ase_calc(energy_forces)
    if fix_bond is not None:
        atoms.set_constraint(FixBondLength(*fix_bond))
    opt = BFGS(atoms, logfile=None, maxstep=0.1)
    ok = bool(opt.run(fmax=fmax, steps=steps))
    return np.asarray(atoms.get_positions()), ok


def relaxed_bond_scan(Z, scan: Scan, energy_forces: EnergyForces, *, fmax: float = 0.02,
                      steps: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Relaxed version of a rigid bond scan: other coordinates relaxed with the model at each r.

    Walks outward and inward from r_eq, warm-starting each point from its neighbour.
    Returns (R (G, n, 3), E (G,), converged (G,)).
    """
    a, m = scan.atoms
    G = len(scan.q)
    i0 = int(np.argmin(np.abs(scan.q - scan.q_ref)))
    Rout = np.zeros_like(scan.R)
    ok = np.zeros(G, dtype=bool)
    for order in (range(i0, G), range(i0, -1, -1)):
        prev = scan.R[i0]
        for g in order:
            start, _ = stretch(prev, a, m, scan.moving, scan.q[g])
            Rr, c = relax(Z, start, energy_forces, fix_bond=(a, m), fmax=fmax, steps=steps)
            Rout[g], ok[g], prev = Rr, c, Rr
    E, _ = call_batched(energy_forces, Rout)
    return Rout, E, ok


# --------------------------------------------------------------------------- defects


def _side_walk(E, dEdq, idx: Sequence[int], etol: float, ftol: float, sign: float, q):
    """Walk ``idx`` away from the basin; return the turnover/well summary for this side."""
    out = {"false_well": False}
    if len(idx) == 0:
        return out
    idx = list(idx)
    E_side = E[idx]
    runmax = np.maximum.accumulate(E_side)
    drop = runmax - E_side
    k = int(np.argmax(drop))
    if drop[k] > etol:
        kb = int(np.argmax(E_side[: k + 1]))  # barrier = running-max location before the well minimum
        out.update(
            false_well=True,
            barrier_q=float(q[idx[kb]]),
            barrier_eV=float(E_side[kb]),
            well_q=float(q[idx[k]]),
            well_E_eV=float(E_side[k]),
            well_depth_eV=float(drop[k]),
        )
    # analytic derivative: expected sign along the walk is +1 (energy rising away from the basin)
    g = sign * dEdq[idx]
    bad = np.flatnonzero(g < -ftol)
    if len(bad):
        out["turnover_q"] = float(q[idx[bad[0]]])
    s = np.sign(np.where(np.abs(g) > ftol, g, 0.0))
    s = s[s != 0]
    out["n_sign_changes"] = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
    out["E_end_eV"] = float(E_side[-1])
    out["E_max_eV"] = float(runmax[-1])
    return out


def detect_defects(q, E, dEdq, q_ref: float, *, kind: str = "bond", etol: float = 0.005, ftol: float = 0.05,
                   basin_window: float | None = None, accessible_eV: float = 2.0) -> dict:
    """Flag holes on one 1-D curve E(q) (q ascending).  Energies relative to the basin minimum.

    ``etol`` (eV) is the smallest drop counted as a well; ``ftol`` (eV per q unit) the smallest
    wrong-sign derivative counted as a turnover.  ``severity`` is ``"accessible"`` when the lowest
    barrier guarding a defect is below ``accessible_eV`` (default 2 eV), else ``"high-energy"``
    (e.g. a wall that collapses only 8 eV up, at overlapping atoms).  Returns a JSON-ready dict with ``defect`` (bool),
    ``reasons`` and per-side details (``inner`` = q < q_basin, ``outer`` = q > q_basin).
    """
    q = np.asarray(q, float)
    E = np.asarray(E, float)
    dEdq = np.asarray(dEdq, float)
    order = np.argsort(q)
    q, E, dEdq = q[order], E[order], dEdq[order]
    if kind == "contact":
        # outermost basin: walk inward from the far end while E keeps decreasing
        b = len(E) - 1
        while b > 0 and E[b - 1] <= E[b] + 1e-12:
            b -= 1
    else:
        w = basin_window if basin_window is not None else (0.15 if kind in ("bond", "grid") else 15.0)
        near = np.flatnonzero(np.abs(q - q_ref) <= w)
        if len(near) == 0:
            near = np.array([int(np.argmin(np.abs(q - q_ref)))])
        b = int(near[np.argmin(E[near])])
    E0 = float(E[b])
    Er = E - E0
    inner = _side_walk(Er, dEdq, list(range(b - 1, -1, -1)), etol, ftol, -1.0, q)
    outer = _side_walk(Er, dEdq, list(range(b + 1, len(q))), etol, ftol, +1.0, q) if kind != "contact" else {}
    below = np.flatnonzero(Er < -etol)
    reasons = []
    if inner.get("false_well"):
        reasons.append("inner_turnover")
    if outer.get("false_well"):
        reasons.append("false_well")
    if len(below):
        reasons.append("below_equilibrium")
    if kind != "contact" and (inner.get("n_sign_changes", 0) > 0 or outer.get("n_sign_changes", 0) > 0):
        reasons.append("non_monotonic")
    elif kind == "contact" and inner.get("n_sign_changes", 0) > 0:
        reasons.append("non_monotonic_wall")
    if "turnover_q" in outer or "turnover_q" in inner:
        reasons.append("turnover")
    barriers = [o["barrier_eV"] for o in (inner, outer) if o.get("false_well")]
    defect = bool(set(reasons) & {"inner_turnover", "false_well", "below_equilibrium"})
    # severity: can thermal / zero-point motion reach the defect?  (barrier above the basin, eV)
    lowest = min(barriers) if barriers else (0.0 if len(below) else None)
    severity = None if not defect else ("accessible" if lowest is not None and lowest < accessible_eV else "high-energy")
    return {
        "defect": defect,
        "severity": severity,
        "lowest_barrier_eV": lowest,
        "reasons": reasons,
        "q_basin": float(q[b]),
        "E_basin_eV": E0,
        "min_E_rel_eV": float(Er.min()),
        "q_at_min": float(q[int(np.argmin(Er))]),
        "below_equilibrium_q": [float(x) for x in q[below]],
        "inner": inner,
        "outer": outer,
    }


# --------------------------------------------------------------------------- run


def training_bond_ranges(paths: Iterable[str | Path], *, reference: tuple | None = None, scale: float = 1.3,
                         max_frames: int | None = None) -> dict:
    """Min/max bond length per element pair (``"C-H"``) over training npz files.

    With ``reference=(Z_ref, R_ref)`` (one monomer) heavy-heavy bonds are those of the reference
    topology and each H is bonded to its nearest heavy atom (H labels are often permuted between
    frames), measured in every consecutive block of ``len(Z_ref)`` atoms whose elements match
    ``Z_ref`` (monomers and each monomer of a dimer).  Use this: re-detecting bonds per frame with a distance
    cutoff censors the maximum at the cutoff and picks up short intermolecular contacts.
    Without ``reference`` bonds are re-detected per frame (``scale`` x covalent radii).
    """
    from ase.data import chemical_symbols

    def key(a, b):
        return "-".join(sorted((chemical_symbols[int(a)], chemical_symbols[int(b)]), key=lambda s: (s == "H", s)))

    ref_bonds = None
    if reference is not None:
        Zr = np.asarray(reference[0], int)
        ref_bonds = [(i, j) for i, j, _ in detect_bonds(Zr, reference[1])]
        m = len(Zr)
    rng: dict[str, list[float]] = {}
    for p in paths:
        d = np.load(p, allow_pickle=True)
        R, Z, N = d["R"], d["Z"], d["N"]
        n = len(N) if max_frames is None else min(len(N), max_frames)
        for f in range(n):
            k = int(N[f])
            z, r = Z[f, :k], R[f, :k]
            if ref_bonds is not None:
                pairs = []
                for o in range(0, k - m + 1, m):
                    if not np.array_equal(z[o:o + m], Zr):
                        continue
                    blk = r[o:o + m]
                    heavy = np.flatnonzero(Zr > 1)
                    for i, j in ref_bonds:
                        if Zr[i] > 1 and Zr[j] > 1:
                            pairs.append((o + i, o + j))
                    # H atoms: bonded to their nearest heavy atom (robust to permuted H labels, no cutoff)
                    for h in np.flatnonzero(Zr == 1):
                        dh = np.linalg.norm(blk[heavy] - blk[h], axis=-1)
                        pairs.append((o + int(heavy[int(np.argmin(dh))]), o + int(h)))
            else:
                pairs = [(i, j) for i, j, _ in detect_bonds(z, r, scale=scale)]
            for i, j in pairs:
                dist = float(np.linalg.norm(r[i] - r[j]))
                lo_hi = rng.setdefault(key(z[i], z[j]), [np.inf, -np.inf])
                lo_hi[0] = min(lo_hi[0], dist)
                lo_hi[1] = max(lo_hi[1], dist)
    return {k: {"min": v[0], "max": v[1]} for k, v in rng.items()}


def _pair_key(Z, a, b):
    from ase.data import chemical_symbols

    return "-".join(sorted((chemical_symbols[int(Z[a])], chemical_symbols[int(Z[b])]), key=lambda s: (s == "H", s)))


def run_scans(Z, R, scans: Sequence[Scan], models: Mapping[str, EnergyForces], *, etol: float = 0.005,
              ftol: float = 0.05, relaxed: bool = False, train_ranges: Mapping | None = None,
              batch: int = 256) -> dict:
    """Evaluate every scan with every model and run :func:`detect_defects`.  Returns the JSON report."""
    Z = np.asarray(Z, int)
    report = {"Z": Z.tolist(), "R_ref": np.asarray(R, float).tolist(), "models": list(models), "etol_eV": etol,
              "ftol": ftol, "train_ranges": dict(train_ranges or {}), "scans": []}
    for s in scans:
        entry = s.meta()
        entry["q"] = s.q.tolist()
        if s.q2 is not None:
            entry["q2"] = s.q2.tolist()
        if train_ranges and s.kind in ("bond", "grid"):
            key = _pair_key(Z, *s.atoms[:2])
            if key in train_ranges:
                entry["train_range"] = train_ranges[key]
        entry["results"] = {}
        for name, ef in models.items():
            E, F = call_batched(ef, s.R, batch=batch)
            dEdq = -np.einsum("gni,gni->g", F, s.T)
            res = {"E_eV": E.tolist(), "dEdq": dEdq.tolist()}
            if s.kind == "grid":
                rows = []
                for r in np.unique(s.rows):
                    m = s.rows == r
                    d = detect_defects(s.q[m], E[m], dEdq[m], s.q_ref, kind="grid", etol=etol, ftol=ftol)
                    d["theta"] = float(s.q2[m][0])
                    rows.append(d)
                res["rows"] = rows
                res["defects"] = {
                    "defect": any(r["defect"] for r in rows),
                    "n_rows_defect": int(sum(r["defect"] for r in rows)),
                    "n_rows": len(rows),
                    "min_barrier_eV": min((r["outer"]["barrier_eV"] for r in rows if r["outer"].get("false_well")),
                                          default=None),
                }
                sev = [r["severity"] for r in rows if r["defect"]]
                res["defects"]["severity"] = ("accessible" if "accessible" in sev else ("high-energy" if sev else None))
            else:
                res["defects"] = detect_defects(s.q, E, dEdq, s.q_ref, kind=s.kind, etol=etol, ftol=ftol)
            if relaxed and s.kind == "bond":
                Rr, Er, ok = relaxed_bond_scan(Z, s, ef)
                _, Fr = call_batched(ef, Rr, batch=batch)
                dr = -np.einsum("gni,gni->g", Fr, s.T)
                res["relaxed"] = {
                    "E_eV": Er.tolist(), "converged": ok.tolist(),
                    "defects": detect_defects(s.q, Er, dr, s.q_ref, kind="bond", etol=etol, ftol=ftol),
                }
                res["_R_relaxed"] = Rr  # stripped before JSON
            entry["results"][name] = res
        report["scans"].append(entry)
    report["summary"] = summarize(report)
    return report


def summarize(report: dict) -> list[dict]:
    """One row per (scan, model) with a defect: what, where, how big."""
    rows = []
    for s in report["scans"]:
        for name, res in s["results"].items():
            d = res["defects"]
            if not d.get("defect"):
                continue
            row = {"scan": s["id"], "kind": s["kind"], "model": name, "severity": d.get("severity")}
            if s["kind"] == "grid":
                row.update(n_rows_defect=d["n_rows_defect"], n_rows=d["n_rows"], min_barrier_eV=d["min_barrier_eV"])
            else:
                o = d["outer"] if d["outer"].get("false_well") else d["inner"]
                row.update(reasons=d["reasons"], q_basin=d["q_basin"], barrier_q=o.get("barrier_q"),
                           barrier_eV=o.get("barrier_eV"), well_q=o.get("well_q"), well_E_eV=o.get("well_E_eV"),
                           well_depth_eV=o.get("well_depth_eV"), min_E_rel_eV=d["min_E_rel_eV"])
                if "train_range" in s:
                    row["train_max"] = s["train_range"]["max"]
            rows.append(row)
    return rows


def flagged_points(scan_entry: dict, *, margin: float | None = None, max_points: int = 25) -> np.ndarray:
    """Indices of a scan's points inside any model's defect region (barrier - margin ... well + margin)."""
    q = np.asarray(scan_entry["q"])
    margin = margin if margin is not None else (0.1 if scan_entry["units"] == "A" else 10.0)
    sel = np.zeros(len(q), dtype=bool)
    for res in scan_entry["results"].values():
        ds = res.get("rows") or [res["defects"]]
        for d in ds:
            for side in ("inner", "outer"):
                o = d.get(side) or {}
                if o.get("false_well"):
                    lo, hi = sorted((o["barrier_q"], o["well_q"]))
                    sel |= (q >= lo - margin) & (q <= hi + margin)
            for x in d.get("below_equilibrium_q", []):
                sel |= np.abs(q - x) <= 1e-9
    idx = np.flatnonzero(sel)
    if len(idx) > max_points:
        idx = idx[np.round(np.linspace(0, len(idx) - 1, max_points)).astype(int)]
    return idx


def write_scan_outputs(report: dict, scans: Sequence[Scan], out_dir: str | Path, *, pad: int | None = None,
                       orca: bool = False, orca_keywords: str = DEFAULT_ORCA_KEYWORDS, orca_nprocs: int = 4,
                       orca_maxcore: int = 3000, max_flagged_per_scan: int = 25, orca_gpu: bool = False) -> dict:
    """Write ``report.json``, ``scans.npz`` (every rigid point), ``flagged.npz`` (+ ORCA inputs)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Z = np.asarray(report["Z"], int)
    allR, ids, qs = [], [], []
    flR, fids, fqs, fmodel_E = [], [], [], []
    by_id = {s.id: s for s in scans}
    for entry in report["scans"]:
        s = by_id[entry["id"]]
        allR.extend(s.R)
        ids.extend([s.id] * len(s.q))
        qs.extend(s.q)
        idx = flagged_points(entry, max_points=max_flagged_per_scan)
        for g in idx:
            flR.append(s.R[g])
            fids.append(s.id)
            fqs.append(s.q[g])
            fmodel_E.append([entry["results"][m]["E_eV"][g] for m in report["models"]])
        for name, res in entry["results"].items():  # relaxed geometries are kept as their own set
            if "_R_relaxed" in res:
                Rr = res.pop("_R_relaxed")
                allR.extend(Rr)
                ids.extend([f"{s.id}:relaxed:{name}"] * len(Rr))
                qs.extend(s.q)
    write_label_npz(out / "scans.npz", allR, [Z] * len(allR), pad=pad, scan_id=np.array(ids), scan_coord=np.array(qs))
    files = {"report": str(out / "report.json"), "scans_npz": str(out / "scans.npz"), "n_scan_points": len(allR)}
    if flR:
        write_label_npz(out / "flagged.npz", flR, [Z] * len(flR), pad=pad, scan_id=np.array(fids),
                        scan_coord=np.array(fqs), model_E=np.array(fmodel_E), model_names=np.array(report["models"]))
        files["flagged_npz"] = str(out / "flagged.npz")
        if orca:
            Rp = np.array(flR)
            paths = write_orca_inputs(out / "orca", Rp, np.repeat(Z[None], len(Rp), 0), np.full(len(Rp), len(Z)),
                                      stem="flagged", keywords=orca_keywords, nprocs=orca_nprocs,
                                      maxcore=orca_maxcore, gpu=orca_gpu)
            files["orca_inputs"] = len(paths)
    files["n_flagged"] = len(flR)
    report["files"] = files
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=1, default=_json_default)
    return files


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def plot_scans(report: dict, out_png: str | Path, *, kinds: Sequence[str] = ("bond", "contact"),
               ylim: tuple[float, float] | None = (-0.5, 3.0), colors: Sequence[str] | None = None) -> Path:
    """One panel per scan (selected kinds), one line per model; shaded band = training range."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [s for s in report["scans"] if s["kind"] in kinds]
    n = len(entries)
    ncol = min(3, max(1, n))
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    colors = list(colors or ["#B4581B", "#00908F", "#6B7F2A", "#8E3578", "#811206", "#D2A21E", "#5B646C"])
    styles = ["-", "--", "-.", ":"]
    for ax, s in zip(axes.flat, entries):
        q = np.asarray(s["q"])
        for k, (name, res) in enumerate(s["results"].items()):
            E = np.asarray(res["E_eV"])
            E = E - res["defects"]["E_basin_eV"]
            ax.plot(q, E, styles[k % 4], color=colors[k % len(colors)], lw=1.4, label=name)
            if "relaxed" in res:
                Er = np.asarray(res["relaxed"]["E_eV"]) - res["defects"]["E_basin_eV"]
                ax.plot(q, Er, ":", color=colors[k % len(colors)], lw=1.0)
        if "train_range" in s:
            ax.axvspan(s["train_range"]["min"], s["train_range"]["max"], color="0.85", zorder=0)
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_title(f"{s['kind']} {s['label']} (x{len(s['equivalents'])})", fontsize=9)
        ax.set_xlabel("r / A" if s["units"] == "A" else "angle / deg")
        ax.set_ylabel("E - E_min / eV")
        if ylim:
            ax.set_ylim(*ylim)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if n:
        axes.flat[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return Path(out_png)
