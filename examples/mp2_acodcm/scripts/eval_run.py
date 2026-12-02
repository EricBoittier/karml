"""Evaluate one finished run's checkpoint(s) on the relabelled MP2 test split (+ optional extra sets).

  python eval_run.py <run_dir> [--which best final] [--extra label]
Writes <run_dir>/eval_<which>_<set>.json (metrics) and preds_<which>_<set>.npz.
Extra set 'liquid' = LABEL_DIR/{mol}_test.npz (relabelled with this pilot's E_ref if it carries E_total).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import DATA, KCAL, LABEL_DIR, MOL, eref_for_run, fragment_map, load_model, meta, metrics, monomer_pool, predict, shift_to_eref  # noqa


def load_set(mol, name):
    if name == "mp2test":
        return dict(np.load(DATA / f"{mol}_test.npz", allow_pickle=True))
    if name == "liquid":
        p = LABEL_DIR / f"{mol}_test.npz"
        d = dict(np.load(p, allow_pickle=True))
        return relabel_external(mol, d)
    raise ValueError(name)


def relabel_external(mol, d):
    """Bring an external label file onto this pilot's convention (eV, E = E_total - n_mol E_ref)."""
    e_ref = meta()["molecules"][mol]["E_ref_ev"]
    n = MOL[mol]["n_mono"]
    if "kind" not in d:
        d["kind"] = (np.asarray(d["N"]) > n).astype(int)
    if "E_total" in d:
        nm = np.where(np.asarray(d["kind"]) == 0, 1, 2)
        d["E"] = np.asarray(d["E_total"]).reshape(-1) - nm * e_ref
    if "r_com" not in d:
        R = np.asarray(d["R"]); Z = np.asarray(d["Z"])
        from ase.data import atomic_masses
        rc = np.full(len(R), np.nan)
        for i in np.flatnonzero(np.asarray(d["kind"]) == 1):
            m = atomic_masses[Z[i]]
            a = (R[i, :n] * m[:n, None]).sum(0) / m[:n].sum(); b = (R[i, n:2 * n] * m[n:2 * n, None]).sum(0) / m[n:2 * n].sum()
            rc[i] = np.linalg.norm(a - b)
        d["r_com"] = rc
    pad = MOL[mol]["pad"]
    if d["R"].shape[1] != pad:
        raise ValueError(f"pad mismatch {d['R'].shape[1]} != {pad}")
    return d


def evaluate(run_dir, which=("best",), sets=("mp2test",), force=False):
    run_dir = Path(run_dir)
    info = json.load(open(run_dir / "run.json"))
    mol = info["mol"]; pad = MOL[mol]["pad"]
    pool, keys = monomer_pool(mol)
    e_ref_run = eref_for_run(info["id"], mol)
    pool["E"] = shift_to_eref(pool["E"], np.zeros(len(pool["E"])), mol, e_ref_run)
    res = {}
    for w in which:
        ck = run_dir / f"{info['id']}_{w}.json"
        if not ck.exists():
            continue
        todo = [s for s in sets if force or not (run_dir / f"eval_{w}_{s}.json").exists()]
        if not todo:
            continue
        _, params, model = load_model(ck, pad)
        Em, _ = predict(model, params, pool["R"], pool["Z"], pool["N"])
        for s in todo:
            try:
                d = load_set(mol, s)
            except FileNotFoundError:
                continue
            d["E"] = shift_to_eref(d["E"], d["kind"], mol, e_ref_run)
            fa, fb = fragment_map(mol, d, keys)
            E, F = predict(model, params, np.asarray(d["R"]), np.asarray(d["Z"]), np.asarray(d["N"]))
            m = metrics(mol, d, E, F, mono_E_pred=Em, mono_E_ref=pool["E"], fa=fa, fb=fb)
            m["E_ref_ev"] = e_ref_run
            m["checkpoint"] = str(ck); m["set"] = s; m["n_fragments_found"] = int(((fa >= 0) & (fb >= 0)).sum())
            json.dump(m, open(run_dir / f"eval_{w}_{s}.json", "w"), indent=1)
            np.savez(run_dir / f"preds_{w}_{s}.npz", E_pred=E * KCAL, F_pred=F * KCAL)
            res[(w, s)] = m
    return res


def evaluate_ckpt(ckpt, mol, out_dir, sets=("mp2test",)):
    """Evaluate one portable checkpoint JSON (any origin) on the given sets; writes eval_<set>.json to out_dir."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pool, keys = monomer_pool(mol)
    _, params, model = load_model(ckpt, MOL[mol]["pad"])
    Em, _ = predict(model, params, pool["R"], pool["Z"], pool["N"])
    res = {}
    for s in sets:
        try:
            d = load_set(mol, s)
        except FileNotFoundError:
            print(f"skip {s}: no file"); continue
        fa, fb = fragment_map(mol, d, keys)
        E, F = predict(model, params, np.asarray(d["R"]), np.asarray(d["Z"]), np.asarray(d["N"]))
        m = metrics(mol, d, E, F, mono_E_pred=Em, mono_E_ref=pool["E"], fa=fa, fb=fb)
        m["checkpoint"] = str(ckpt); m["set"] = s
        json.dump(m, open(out_dir / f"eval_{s}.json", "w"), indent=1)
        res[("ckpt", s)] = m
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", help="run directory written by run_one.py / worker_threads.py")
    ap.add_argument("--ckpt", help="evaluate this portable <tag>_best.json instead of a run directory")
    ap.add_argument("--mol", choices=["aco", "dcm"], help="molecule (with --ckpt)")
    ap.add_argument("--out", help="output dir (with --ckpt; default: the checkpoint's folder)")
    ap.add_argument("--which", nargs="+", default=["best", "final"])
    ap.add_argument("--sets", nargs="+", default=["mp2test"], help="mp2test and/or liquid")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.ckpt:
        r = evaluate_ckpt(a.ckpt, a.mol, a.out or Path(a.ckpt).parent, a.sets)
    else:
        r = evaluate(a.run_dir, a.which, a.sets, a.force)
    for k, m in r.items():
        print(k, {x: round(m["all"][x], 3) for x in ("E_MAE", "F_MAE")}, "E_int", round(m.get("E_int", {}).get("MAE", float("nan")), 3),
              "liquid-weighted", {x: round(v, 3) for x, v in m["liquid_weighted"].items()})
