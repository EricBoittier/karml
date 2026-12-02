"""Evaluate one finished run's checkpoint(s) on the relabelled MP2 test split (+ optional extra sets).

  python eval_run.py <run_dir> [--which best final] [--extra label] [--rot K]
Writes <run_dir>/eval_<which>_<set>.json (metrics) and preds_<which>_<set>.npz.
--rot K (opt-in, default 0): also evaluate K fixed-seed rotated copies of every structure (R and F rotated, E
unchanged; monomer-pool rows for E_int rotated independently) and store mean / max over copies of every metric,
the max |rotated - unrotated| per metric and a prediction-level invariance check under "rot" in the same json.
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
    if name == "mp2valid":
        return dict(np.load(DATA / f"{mol}_valid.npz", allow_pickle=True))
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


def rot_block(mol, d, E0, F0, predict_fn, K, mono_E_pred_rot=None, mono_E_ref=None, fa=None, fb=None, base=None):
    """Metrics of K fixed-seed rotated copies of d (see scalecommon): {"K", "seed", "mean", "max", "max_abs_delta",
    "pred_delta"}. predict_fn(R, Z, N) -> (E, F) in eV, eV/A; mono_E_pred_rot (K, n_pool) for E_int."""
    from karml.utils.rotations import rotate_structure_data
    from scalecommon import ROT_SEED, pred_delta, rot_predict, summarize_copies  # lazy: workers may hold an older scalecommon

    rots, Er, Fr = rot_predict(predict_fn, np.asarray(d["R"]), np.asarray(d["Z"]), np.asarray(d["N"]), K)
    copies = []
    for k in range(K):
        dk = rotate_structure_data({"F": np.asarray(d["F"])}, rots[k], keys=("F",))
        dk = {**d, "F": dk["F"]}
        copies.append(metrics(mol, dk, Er[k], Fr[k], mono_E_pred=None if mono_E_pred_rot is None else mono_E_pred_rot[k],
                              mono_E_ref=mono_E_ref, fa=fa, fb=fb))
    out = {"K": int(K), "seed": ROT_SEED, "frame": "each row rotated independently; F compared in the rotated frame"}
    out.update(summarize_copies(copies, base))
    out["pred_delta"] = pred_delta(E0, F0, rots, Er, Fr, np.asarray(d["N"]))
    return out


def _needs(path, rot, force):
    if force or not path.exists():
        return True
    return bool(rot) and json.load(open(path)).get("rot", {}).get("K") != int(rot)


def evaluate(run_dir, which=("best",), sets=("mp2test",), force=False, rot=0):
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
        todo = [s for s in sets if _needs(run_dir / f"eval_{w}_{s}.json", rot, force)]
        if not todo:
            continue
        _, params, model = load_model(ck, pad)
        Em, _ = predict(model, params, pool["R"], pool["Z"], pool["N"])
        pf = lambda R, Z, N: predict(model, params, R, Z, N)  # noqa: E731
        Em_r = __import__("scalecommon").rot_predict(pf, pool["R"], pool["Z"], pool["N"], rot)[1] if rot else None
        for s in todo:
            try:
                d = load_set(mol, s)
            except FileNotFoundError:
                continue
            d["E"] = shift_to_eref(d["E"], d["kind"], mol, e_ref_run)
            fa, fb = fragment_map(mol, d, keys)
            E, F = predict(model, params, np.asarray(d["R"]), np.asarray(d["Z"]), np.asarray(d["N"]))
            m = metrics(mol, d, E, F, mono_E_pred=Em, mono_E_ref=pool["E"], fa=fa, fb=fb)
            if rot:
                m["rot"] = rot_block(mol, d, E, F, pf, rot, Em_r, pool["E"], fa, fb, base=dict(m))
            m["E_ref_ev"] = e_ref_run
            m["checkpoint"] = str(ck); m["set"] = s; m["n_fragments_found"] = int(((fa >= 0) & (fb >= 0)).sum())
            json.dump(m, open(run_dir / f"eval_{w}_{s}.json", "w"), indent=1)
            np.savez(run_dir / f"preds_{w}_{s}.npz", E_pred=E * KCAL, F_pred=F * KCAL)
            res[(w, s)] = m
    return res


def evaluate_ckpt(ckpt, mol, out_dir, sets=("mp2test",), rot=0, e_ref_run=None):
    """Evaluate one portable checkpoint JSON (any origin) on the given sets; writes eval_<set>.json to out_dir.
    e_ref_run: the E_ref (eV) the checkpoint was trained with (labels are shifted to it; default: current meta.json)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pool, keys = monomer_pool(mol)
    if e_ref_run is not None:
        pool["E"] = shift_to_eref(pool["E"], np.zeros(len(pool["E"])), mol, e_ref_run)
    _, params, model = load_model(ckpt, MOL[mol]["pad"])
    Em, _ = predict(model, params, pool["R"], pool["Z"], pool["N"])
    pf = lambda R, Z, N: predict(model, params, R, Z, N)  # noqa: E731
    Em_r = __import__("scalecommon").rot_predict(pf, pool["R"], pool["Z"], pool["N"], rot)[1] if rot else None
    res = {}
    for s in sets:
        try:
            d = load_set(mol, s)
        except FileNotFoundError:
            print(f"skip {s}: no file"); continue
        if e_ref_run is not None:
            d["E"] = shift_to_eref(d["E"], d["kind"], mol, e_ref_run)
        fa, fb = fragment_map(mol, d, keys)
        E, F = predict(model, params, np.asarray(d["R"]), np.asarray(d["Z"]), np.asarray(d["N"]))
        m = metrics(mol, d, E, F, mono_E_pred=Em, mono_E_ref=pool["E"], fa=fa, fb=fb)
        if rot:
            m["rot"] = rot_block(mol, d, E, F, pf, rot, Em_r, pool["E"], fa, fb, base=dict(m))
        m["checkpoint"] = str(ckpt); m["set"] = s; m["E_ref_ev"] = e_ref_run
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
    ap.add_argument("--rot", type=int, default=0, help="also evaluate K fixed-seed rotated copies (opt-in; 4 is typical)")
    a = ap.parse_args()
    if a.ckpt:
        r = evaluate_ckpt(a.ckpt, a.mol, a.out or Path(a.ckpt).parent, a.sets, rot=a.rot)
    else:
        r = evaluate(a.run_dir, a.which, a.sets, a.force, rot=a.rot)
    for k, m in r.items():
        print(k, {x: round(m["all"][x], 3) for x in ("E_MAE", "F_MAE")}, "E_int", round(m.get("E_int", {}).get("MAE", float("nan")), 3),
              "liquid-weighted", {x: round(v, 3) for x, v in m["liquid_weighted"].items()})
        if "rot" in m:
            ro = m["rot"]
            print("   rot K=%d mean E_MAE %.4f F_MAE %.4f F_RMSE %.4f | max|d| E_MAE %.2e F_MAE %.2e F_RMSE %.2e | pred max|dE| %.2e max|dF| %.2e"
                  % (ro["K"], ro["mean"]["all"]["E_MAE"], ro["mean"]["all"]["F_MAE"], ro["mean"]["all"]["F_RMSE"],
                     ro["max_abs_delta"]["all"]["E_MAE"], ro["max_abs_delta"]["all"]["F_MAE"], ro["max_abs_delta"]["all"]["F_RMSE"],
                     ro["pred_delta"]["E_absmax"], ro["pred_delta"]["F_absmax"]))
