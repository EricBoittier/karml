"""Helpers for validate_mp2_acodcm.ipynb (PET-free RI-MP2 ACO/DCM PhysNet training).

Read-only on every input. Model loading / prediction / binned metrics come from the scaling pilot's
``scripts/scalecommon.py`` (imported via ``sys.path``); the dimer coordinates (mass-weighted r_COM and the
inter-axis angle) are copied from ``analysis/mp2_dataset_2026-12-02/artifact/make_coords.py::feats``.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

KCAL = 23.060549  # kcal/mol per eV (same constant as scalecommon)
MOLS = ("aco", "dcm")
SPLITS = ("train", "valid", "test")
NMONO = {"aco": 10, "dcm": 5}
PAD = {"aco": 20, "dcm": 10}
MOLNAME = {"aco": "Acetone (ACO)", "dcm": "Dichloromethane (DCM)"}

# ------------------------------------------------------------------ style: autumn caramel Okabe-Ito
PAL = dict(orange="#B4581B", bluegreen="#00908F", yellow="#D2A21E", green="#6B7F2A", red="#811206",
           purple="#8E3578", dark="#15191D")
CYCLE = [PAL[k] for k in ("orange", "bluegreen", "yellow", "green", "red", "purple")]
GRID = "#E4DED6"
SPLIT_COL = {"train": PAL["orange"], "valid": PAL["bluegreen"], "test": PAL["purple"]}
SEED_COL = [PAL["orange"], PAL["bluegreen"], PAL["green"]]


def apply_style():
    plt.rcParams.update({
        "axes.prop_cycle": cycler(color=CYCLE), "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#4A4F55", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "image.cmap": "YlOrBr", "figure.dpi": 110, "savefig.dpi": 160, "figure.facecolor": "white"})


def legend_outside(fig, ax=None, ncol=4, **kw):
    """Legend below the figure, off the data."""
    src = ax if ax is not None else fig.axes[0]
    h, lab = src.get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc="outside lower center", ncol=ncol, **kw)


# ------------------------------------------------------------------ data
def load_split(data_dir, mol, split):
    return dict(np.load(Path(data_dir) / f"{mol}_{split}.npz", allow_pickle=True))


def load_all(data_dir):
    return {mol: {s: load_split(data_dir, mol, s) for s in SPLITS} for mol in MOLS}


def n_mol(d):
    return np.where(np.asarray(d["kind"]) == 0, 1, 2)


# ------------------------------------------------------------------ coordinates (copied from make_coords.py::feats)
MASS = {1: 1.008, 6: 12.011, 8: 15.999, 17: 35.45}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip((_unit(a) * _unit(b)).sum(-1), -1, 1)))


def dimer_coords(R, Z, mol):
    """r_c (mass-weighted COM distance, A), theta (inter-axis angle, deg), t1/t2 (axis vs COM vector).

    Copied from analysis/mp2_dataset_2026-12-02/artifact/make_coords.py::feats (same definitions as the
    coverage artifact): ACO axis = C->O of the carbonyl, theta in 0-180; DCM axis = Cl-Cl (headless,
    theta in 0-90), t1/t2 use the C -> Cl-Cl-midpoint C2 axis. R: (m, >=2n, 3) dimers only.
    """
    n = NMONO[mol]
    R = np.asarray(R)[:, : 2 * n]
    A, B = R[:, :n], R[:, n:]
    za = np.asarray(Z)[0, :n] if np.ndim(Z) == 2 else np.asarray(Z)[:n]
    m = np.array([MASS[int(z)] for z in za])
    ca, cb = (A * m[:, None]).sum(1) / m.sum(), (B * m[:, None]).sum(1) / m.sum()
    r12 = cb - ca
    rc = np.linalg.norm(r12, axis=-1)
    if mol == "aco":
        iO = int(np.where(za == 8)[0][0])
        iC = list(np.where(za == 6)[0])
        dC = np.linalg.norm(A[:, iC] - A[:, [iO]], axis=-1)
        cC = np.array(iC)[np.argmin(dC.mean(0))]
        ua, ub = A[:, iO] - A[:, cC], B[:, iO] - B[:, cC]
        theta = _ang(ua, ub)
    else:
        icl = np.where(za == 17)[0]
        iC = int(np.where(za == 6)[0][0])
        va, vb = A[:, icl[1]] - A[:, icl[0]], B[:, icl[1]] - B[:, icl[0]]
        theta = _ang(va, vb)
        theta = np.minimum(theta, 180 - theta)
        ua = 0.5 * (A[:, icl[0]] + A[:, icl[1]]) - A[:, iC]
        ub = 0.5 * (B[:, icl[0]] + B[:, icl[1]]) - B[:, iC]
    return dict(rc=rc, theta=theta, t1=_ang(ua, r12), t2=_ang(ub, -r12))


# ------------------------------------------------------------------ hashing / fragments
def geom_hash(R, n, decimals=4):
    return hashlib.sha1(np.round(np.asarray(R)[:n], decimals).astype(np.float64).tobytes()).hexdigest()


def frag_key(X, n):
    """Same key as scalecommon._key: rounded pairwise distances (permutation of atoms not handled)."""
    from scipy.spatial.distance import pdist

    return tuple(np.round(pdist(np.asarray(X)[:n]), 2))


def duplicate_report(data):
    """Exact duplicates (coords rounded to 1e-4 A) within each split and across splits."""
    rows = []
    for mol in MOLS:
        hs = {}
        for s in SPLITS:
            d = data[mol][s]
            hs[s] = [geom_hash(r, n) for r, n in zip(d["R"], d["N"])]
            u, c = np.unique(hs[s], return_counts=True)
            rows.append(dict(mol=mol, check=f"within {s}", n_rows=len(hs[s]), n_duplicate_rows=int((c - 1).sum())))
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            rows.append(dict(mol=mol, check=f"{a} ∩ {b}", n_rows=None, n_duplicate_rows=len(set(hs[a]) & set(hs[b]))))
    return rows


def monomer_split_map(data, mol):
    """fragment key -> set of splits whose labelled monomer rows contain it (no last-wins overwrite)."""
    n = NMONO[mol]
    m = {}
    for s in SPLITS:
        d = data[mol][s]
        for i in np.flatnonzero(np.asarray(d["kind"]) == 0):
            m.setdefault(frag_key(d["R"][i], n), set()).add(s)
    return m


def closure_and_leakage(data, mol):
    """Per split: fragment closure (both fragments among labelled monomers of any split) and leakage
    (how many dimers are built from 0/1/2 *train* monomers)."""
    n = NMONO[mol]
    smap = monomer_split_map(data, mol)
    out = {}
    for s in SPLITS:
        d = data[mol][s]
        dim = np.flatnonzero(np.asarray(d["kind"]) == 1)
        found = np.zeros(len(dim), int)
        in_train = np.zeros(len(dim), int)
        in_same = np.zeros(len(dim), int)
        for k, i in enumerate(dim):
            for h in (0, 1):
                key = frag_key(d["R"][i][h * n:(h + 1) * n], n)
                sp = smap.get(key, set())
                found[k] += bool(sp)
                in_train[k] += "train" in sp
                in_same[k] += s in sp
        out[s] = dict(n_dimers=len(dim), n_monomer_rows=int((np.asarray(d["kind"]) == 0).sum()),
                      closed=int((found == 2).sum()), one_fragment_missing=int((found == 1).sum()),
                      both_missing=int((found == 0).sum()),
                      both_frags_in_train=int((in_train == 2).sum()), one_frag_in_train=int((in_train == 1).sum()),
                      no_frag_in_train=int((in_train == 0).sum()),
                      both_frags_in_own_split=int((in_same == 2).sum()))
    # monomer rows shared between splits
    shared = {f"{a}∩{b}": sum(1 for sp in smap.values() if a in sp and b in sp)
              for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    out["monomer_keys_shared"] = shared
    out["n_unique_monomers"] = len(smap)
    return out


def eint_ref(d, mol, keys, pool_E_total):
    """Reference E_int (kcal/mol) of each dimer row from the labelled fragments (NaN if not closed)."""
    n = NMONO[mol]
    kind = np.asarray(d["kind"])
    out = np.full(len(kind), np.nan)
    Et = np.asarray(d["E_total"]).reshape(-1)
    for i in np.flatnonzero(kind == 1):
        a = keys.get(frag_key(d["R"][i][:n], n), -1)
        b = keys.get(frag_key(d["R"][i][n:2 * n], n), -1)
        if a >= 0 and b >= 0:
            out[i] = (Et[i] - pool_E_total[a] - pool_E_total[b]) * KCAL
    return out


def pool_with_Etotal(data, mol):
    """Monomer pool in scalecommon.monomer_pool order (train, valid, test; last duplicate wins) + E_total."""
    n = NMONO[mol]
    R, Z, N, E, Et, keys = [], [], [], [], [], {}
    for s in SPLITS:
        d = data[mol][s]
        for i in np.flatnonzero(np.asarray(d["kind"]) == 0):
            keys[frag_key(d["R"][i], n)] = len(R)
            R.append(d["R"][i]); Z.append(d["Z"][i]); N.append(d["N"][i])
            E.append(float(np.asarray(d["E"]).reshape(-1)[i])); Et.append(float(np.asarray(d["E_total"]).reshape(-1)[i]))
    return dict(R=np.array(R), Z=np.array(Z), N=np.array(N), E=np.array(E), E_total=np.array(Et)), keys


def fmag(d):
    """Per-atom |F| (kcal/mol/A) over real atoms."""
    F = np.asarray(d["F"]) * KCAL
    N = np.asarray(d["N"])
    real = np.arange(F.shape[1])[None, :] < N[:, None]
    return np.linalg.norm(F, axis=-1)[real]


# ------------------------------------------------------------------ July comparison
def july_compare(data, july_dir, mol):
    rows = []
    cache = {}
    for s in SPLITS:
        d = data[mol][s]
        src = np.asarray(d["source"]).astype(str)
        idx = np.asarray(d["src_index"])
        pad = d["R"].shape[1]
        mx = dict(R=0.0, F=0.0, E_total=0.0, Z=0, n_missing=0)
        dE = []
        for fname in np.unique([x.split(":")[0] for x in src]):
            p = Path(july_dir) / f"{fname}.npz"
            if not p.exists():
                mx["n_missing"] += int(sum(x.startswith(fname) for x in src))
                continue
            if fname not in cache:
                cache[fname] = dict(np.load(p, allow_pickle=True))
            J = cache[fname]
            m = np.array([x.startswith(fname + ":") for x in src])
            j = idx[m]
            mx["R"] = max(mx["R"], float(np.abs(J["R"][j][:, :pad] - d["R"][m]).max()))
            mx["F"] = max(mx["F"], float(np.abs(J["F"][j][:, :pad] - d["F"][m]).max()))
            mx["Z"] = max(mx["Z"], int(np.abs(J["Z"][j][:, :pad] - d["Z"][m]).max()))
            mx["E_total"] = max(mx["E_total"], float(np.abs(J["E_total"][j].reshape(-1) - d["E_total"][m]).max()))
            dE.append(np.asarray(d["E"])[m] - J["E"][j].reshape(-1))
        dE = np.concatenate(dE) if dE else np.array([np.nan])
        rows.append(dict(mol=mol, split=s, n=len(src), max_dR_A=mx["R"], max_dF_eVA=mx["F"], max_dZ=mx["Z"],
                         max_dEtotal_eV=mx["E_total"], E_minus_julyE_eV_min=float(np.nanmin(dE)),
                         E_minus_julyE_eV_max=float(np.nanmax(dE)), rows_missing=mx["n_missing"]))
    return rows


# ------------------------------------------------------------------ runs / checkpoints
def run_info(run_dir):
    return json.load(open(Path(run_dir) / "run.json"))


def resolve_checkpoints(runs_dir, prod_ids, fallback_glob="slice_t*_f32_n500_*", require_done=True):
    """Per molecule: the production ids that are DONE; else DONE fallback runs (one per seed)."""
    runs_dir = Path(runs_dir)
    out, notes = {}, []
    for mol in MOLS:
        ids = [i for i in prod_ids if f"_{mol}_" in i]
        done = [i for i in ids if (runs_dir / i / f"{i}_best.json").exists()
                and (not require_done or (runs_dir / i / "DONE").exists())]
        missing = sorted(set(ids) - set(done))
        if missing:
            notes.append(f"{mol}: production runs not DONE / missing: {missing}")
        if done:
            out[mol] = dict(ids=done, kind="production")
            continue
        cand = []
        for p in sorted(runs_dir.glob(fallback_glob)):
            if (p / "DONE").exists() and (p / "run.json").exists():
                r = run_info(p)
                if r["mol"] == mol and (p / f"{r['id']}_best.json").exists():
                    cand.append(r)
        bys = {}
        for r in cand:
            bys.setdefault(r.get("seed", 0), r["id"])
        pick = [bys[k] for k in sorted(bys)][:3]
        out[mol] = dict(ids=pick, kind="fallback")
        notes.append(f"{mol}: FALLBACK to {pick} (short test runs, older E_ref: only forces / E_int comparable)")
    return out, notes


def load_history(run_dir):
    run_dir = Path(run_dir)
    rid = run_info(run_dir)["id"]
    p = run_dir / f"{rid}_history.json"
    if p.exists():
        h = json.load(open(p))
        return h["history"], h.get("best"), "history.json"
    # fallback: parse train.log (running jobs)
    pat = re.compile(r"valid_E_MAE=([\d.eE+-]+).*valid_F_MAE=([\d.eE+-]+).*lr=([\d.eE+-]+).*step=(\d+)")
    hist = []
    lp = run_dir / "train.log"
    if lp.exists():
        for line in open(lp):
            m = pat.search(line)
            if m:
                hist.append(dict(step=int(m.group(4)), lr=float(m.group(3)), valid_energy_mae=float(m.group(1)),
                                 valid_forces_mae=float(m.group(2))))
    return hist, None, "train.log"


# ------------------------------------------------------------------ binned helpers
def binned_stat(x, y, edges, fn=np.median, min_n=5):
    mid, val = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & np.isfinite(y)
        mid.append(0.5 * (a + b))
        val.append(fn(y[m]) if m.sum() >= min_n else np.nan)
    return np.array(mid), np.array(val)


def per_row_force_mae(F_pred_kcal, F_ref_kcal, N):
    pad = F_ref_kcal.shape[1]
    real = np.arange(pad)[None, :] < np.asarray(N)[:, None]
    e = np.abs(F_pred_kcal - F_ref_kcal).mean(-1)
    return np.array([e[i][real[i]].mean() for i in range(len(e))])


# ------------------------------------------------------------------ label files (round 0 / round 1)
def load_label_set(path, e_ref_ev, mol):
    """External RI-MP2 label file -> pilot convention (E = E_total - n_mol E_ref, eV) + row maps for fragments."""
    d = dict(np.load(path, allow_pickle=True))
    n = NMONO[mol]
    if "kind" not in d:
        d["kind"] = (np.asarray(d["N"]) > n).astype(int)
    d["kind"] = np.asarray(d["kind"]).astype(int)
    if "E_total" in d:
        d["E"] = np.asarray(d["E_total"]).reshape(-1) - n_mol(d) * e_ref_ev
    if "r_com" not in d:
        rc = np.full(len(d["kind"]), np.nan)
        dm = d["kind"] == 1
        if dm.any():
            rc[dm] = dimer_coords(np.asarray(d["R"])[dm], np.asarray(d["Z"])[dm], mol)["rc"]
        d["r_com"] = rc
    # fragment row indices via uid (fragA/fragB) if present, else via pdist keys within the file
    fa = np.full(len(d["kind"]), -1); fb = np.full(len(d["kind"]), -1)
    if "uid" in d and "fragA" in d:
        row = {u: i for i, u in enumerate(np.asarray(d["uid"]).astype(str))}
        A = np.asarray(d["fragA"]).astype(str); B = np.asarray(d["fragB"]).astype(str)
        for i in np.flatnonzero(d["kind"] == 1):
            fa[i] = row.get(A[i], -1); fb[i] = row.get(B[i], -1)
    else:
        keys = {frag_key(d["R"][i], n): i for i in np.flatnonzero(d["kind"] == 0)}
        for i in np.flatnonzero(d["kind"] == 1):
            fa[i] = keys.get(frag_key(d["R"][i][:n], n), -1); fb[i] = keys.get(frag_key(d["R"][i][n:2 * n], n), -1)
    return d, fa, fb


def list_label_files(label_dir, mol):
    return sorted(glob.glob(str(Path(label_dir) / f"{mol}_*.npz")))


def legend_multi(fig, axes, ncol=4, **kw):
    """One figure legend below the axes, merging (and de-duplicating) handles from several axes."""
    hs, ls = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in ls:
                hs.append(h); ls.append(lab)
    if hs:
        fig.legend(hs, ls, loc="outside lower center", ncol=ncol, **kw)
