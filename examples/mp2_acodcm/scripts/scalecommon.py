"""Shared helpers for the PET-free MP2 scaling pilot (paths, model loading, prediction, metrics)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

KCAL = 23.060549
HERE = Path(os.environ.get("MP2_ACODCM_WORK", Path.cwd() / "work_mp2_acodcm")).resolve()  # working dir (data/, subsets/, runs/, ...)
DATA = HERE / "data"
RUNS = HERE / "runs"
LABEL_DIR = Path(os.environ.get("MP2_ACODCM_LABELS", "/mmhome/boittier/home/metatomic-runs/analysis/mp2_dataset_2026-12-02/label/data"))
MOL = {"aco": dict(n_mono=10, pad=20, zmax=8), "dcm": dict(n_mono=5, pad=10, zmax=17)}
BINS = [0.0, 3.5, 4.5, 5.5, 6.5, 8.0, np.inf]
BIN_LABELS = ["<3.5", "3.5-4.5", "4.5-5.5", "5.5-6.5", "6.5-8", ">8"]
LIQUID_W = {"aco": [0.0, 0.061, 0.249, 0.291, 0.398, 0.0], "dcm": [0.0, 0.102, 0.215, 0.242, 0.441, 0.0]}


def meta():
    return json.load(open(DATA / "meta.json"))


def eref_for_run(run_id, mol):
    """E_ref (eV) a run was trained with: run.json/E_ref override file, else the current data/meta.json value."""
    p = DATA / "eref_by_run.json"
    if p.exists():
        o = json.load(open(p))
        if run_id in o:
            return float(o[run_id]["E_ref_ev"])
    return float(meta()["molecules"][mol]["E_ref_ev"])


def shift_to_eref(E, kind, mol, e_ref_run):
    """Labels in this pilot's current convention -> the convention of a run trained with e_ref_run."""
    e_now = float(meta()["molecules"][mol]["E_ref_ev"])
    nm = np.where(np.asarray(kind) == 0, 1, 2)
    return np.asarray(E, float).reshape(-1) + nm * (e_now - e_ref_run)


def load_model(ckpt, pad):
    from karml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

    return _load_physnet_checkpoint(Path(ckpt), pad, use_ema=True)


def predict(model, params, R, Z, N, batch_size=128):
    import jax

    from karml.models.physnetjax.physnetjax.data.batches import prepare_batches_jit

    n, pad = R.shape[0], R.shape[1]
    extra = (-n) % batch_size
    ids = np.concatenate([np.arange(n), np.zeros(extra, dtype=int)])
    data = {"R": R[ids], "Z": Z[ids], "N": N[ids], "E": np.zeros((len(ids), 1)),
            "F": np.zeros((len(ids), pad, 3)), "id": np.arange(len(ids))}
    batches = prepare_batches_jit(jax.random.PRNGKey(0), data, batch_size,
                                  data_keys=["R", "Z", "F", "E", "N", "id"], num_atoms=pad, include_id=True)
    E = np.zeros(len(ids)); F = np.zeros((len(ids), pad, 3))

    @jax.jit
    def apply(b):
        return model.apply(params, atomic_numbers=b["Z"], positions=b["R"], dst_idx=b["dst_idx"],
                           src_idx=b["src_idx"], batch_segments=b["batch_segments"], batch_size=batch_size,
                           batch_mask=b["batch_mask"], atom_mask=b["atom_mask"])

    for b in batches:
        out = apply(b)
        idx = np.asarray(b["id"]).reshape(-1)
        E[idx] = np.asarray(out["energy"]).reshape(-1)
        F[idx] = np.asarray(out["forces"]).reshape(-1, pad, 3)
    return E[:n], F[:n]


def _key(R, n):
    return tuple(np.round(pdist(R[:n]), 2))


def monomer_pool(mol):
    """All monomer rows of the three MP2 splits (R, Z, N, E [eV, relabelled]) + hash -> pool index."""
    n = MOL[mol]["n_mono"]
    R, Z, N, E, keys = [], [], [], [], {}
    for s in ("train", "valid", "test"):
        d = np.load(DATA / f"{mol}_{s}.npz", allow_pickle=True)
        for i in np.flatnonzero(d["kind"] == 0):
            keys[_key(d["R"][i], n)] = len(R)
            R.append(d["R"][i]); Z.append(d["Z"][i]); N.append(d["N"][i]); E.append(float(d["E"][i]))
    return dict(R=np.array(R), Z=np.array(Z), N=np.array(N), E=np.array(E)), keys


def fragment_map(mol, d, keys):
    """For each dimer row, the monomer-pool indices of its two fragments (-1 if not found)."""
    n = MOL[mol]["n_mono"]
    fa = np.full(len(d["E"]), -1); fb = np.full(len(d["E"]), -1)
    for i in np.flatnonzero(d["kind"] == 1):
        fa[i] = keys.get(_key(d["R"][i][:n], n), -1)
        fb[i] = keys.get(_key(d["R"][i][n:2 * n], n), -1)
    return fa, fb


def metrics(mol, d, E_pred, F_pred, mono_E_pred=None, mono_E_ref=None, fa=None, fb=None):
    """kcal/mol and kcal/mol/A. E/F MAE+RMSE all/monomer/dimer, E_int MAE, r_COM-binned + liquid-weighted."""
    E_ref = np.asarray(d["E"]).reshape(-1) * KCAL; Ep = E_pred * KCAL
    F_ref = d["F"] * KCAL; Fp = F_pred * KCAL
    pad = F_ref.shape[1]
    real = np.arange(pad)[None, :] < np.asarray(d["N"])[:, None]
    kind = np.asarray(d["kind"])
    out = {}
    for name, m in (("all", np.ones(len(kind), bool)), ("monomer", kind == 0), ("dimer", kind == 1)):
        if not m.any():
            continue
        dE = Ep[m] - E_ref[m]; dF = (Fp[m] - F_ref[m])[real[m]].ravel()
        out[name] = dict(n=int(m.sum()), E_MAE=float(np.abs(dE).mean()), E_RMSE=float(np.sqrt((dE ** 2).mean())),
                         E_MSE=float(dE.mean()), F_MAE=float(np.abs(dF).mean()), F_RMSE=float(np.sqrt((dF ** 2).mean())))
    dim = kind == 1
    eint_err = np.full(len(kind), np.nan)
    if fa is not None and mono_E_pred is not None:
        ok = dim & (fa >= 0) & (fb >= 0)
        Eint_ref = E_ref[ok] - (mono_E_ref[fa[ok]] + mono_E_ref[fb[ok]]) * KCAL
        Eint_pred = Ep[ok] - (mono_E_pred[fa[ok]] + mono_E_pred[fb[ok]]) * KCAL
        eint_err[ok] = Eint_pred - Eint_ref
        out["E_int"] = dict(n=int(ok.sum()), MAE=float(np.abs(eint_err[ok]).mean()),
                            RMSE=float(np.sqrt((eint_err[ok] ** 2).mean())))
    r = np.asarray(d["r_com"], float)
    binned = {}
    Ferr_row = np.array([np.abs(Fp[i] - F_ref[i])[real[i]].mean() for i in range(len(kind))])
    for j, lab in enumerate(BIN_LABELS):
        m = dim & (r >= BINS[j]) & (r < BINS[j + 1])
        binned[lab] = dict(n=int(m.sum()),
                           E_MAE=float(np.abs(Ep[m] - E_ref[m]).mean()) if m.any() else None,
                           F_MAE=float(Ferr_row[m].mean()) if m.any() else None,
                           E_int_MAE=float(np.nanmean(np.abs(eint_err[m]))) if m.any() and np.isfinite(eint_err[m]).any() else None)
    out["rcom_bins"] = binned
    w = np.array(LIQUID_W[mol])
    liq = {}
    for k in ("E_MAE", "F_MAE", "E_int_MAE"):
        vals = [binned[l][k] for l in BIN_LABELS]
        if all(v is not None for v, ww in zip(vals, w) if ww > 0):
            liq[k] = float(sum(ww * v for v, ww in zip(vals, w) if ww > 0) / w.sum())
    out["liquid_weighted"] = liq
    return out
