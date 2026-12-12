"""Evaluate a checkpoint on a new RI-MP2 label set (default: frozen liquid TEST {mol}_test.npz).

Metrics (kcal/mol, kcal/mol/A; F per Cartesian component):
  dimer/monomer E and F MAE; E_int = E_AB - E_A - E_B and F_int = F_AB - [F_A; F_B] (fragments by uid, any label file)
  with MAE, RMSE, max|err|, 99th percentile; the same per r_COM bin, plus a combined < 4.5 A band.
  python eval_liquid.py <run_dir> [--which best final] [--set test] [--rot K]   |   --ckpt X.json --mol dcm --out dir
--rot K (opt-in, default 0): K fixed-seed rotated copies of every structure. Each row (dimer or fragment monomer) is
rotated independently (E and E_int are invariant, so fragments need not share the dimer's rotation); predicted forces
are rotated back (M^T F) to build F_int in the original frame, and every force / F_int error vector is then rotated
with its own row's (the dimer's) matrix, i.e. errors are scored in the rotated frame. Stored under "rot": mean and max
over copies of every metric, max |rotated - unrotated| per metric, and pred_delta (max |E_k - E_0|, |M^T F_k - F_0|).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labelsets import load, uid_pool  # noqa
from scalecommon import KCAL, MOL, eref_for_run, load_model, meta, predict  # noqa

BANDS = [("<3.5", 0, 3.5), ("3.5-4.5", 3.5, 4.5), ("<4.5", 0, 4.5), ("4.5-5.5", 4.5, 5.5), ("5.5-6.5", 5.5, 6.5),
         ("6.5-8", 6.5, 8.0), (">8", 8.0, 99.0), ("all", 0, 99.0)]


def _stats(x):
    x = np.abs(np.asarray(x, float))
    if x.size == 0:
        return None
    return dict(n=int(x.size), MAE=float(x.mean()), RMSE=float(np.sqrt((x ** 2).mean())), max=float(x.max()),
                p99=float(np.percentile(x, 99)))


def evaluate_ckpt(ckpt, mol, setname="test", e_ref_run=None, rot=0):
    pad = MOL[mol]["pad"]
    d = load(mol, setname); pool = uid_pool(mol)
    _, params, model = load_model(ckpt, pad)
    E, F = predict(model, params, d["R"], d["Z"], d["N"])
    uids = sorted(pool)
    PR = np.array([pool[u]["R"] for u in uids]); PZ = np.array([pool[u]["Z"] for u in uids]); PN = np.array([pool[u]["N"] for u in uids])
    Rm = np.zeros((len(uids), pad, 3)); Zm = np.zeros((len(uids), pad), int)
    Rm[:, :PR.shape[1]] = PR; Zm[:, :PZ.shape[1]] = PZ
    Em, Fm = predict(model, params, Rm, Zm, PN)
    ix = {u: k for k, u in enumerate(uids)}
    shift = 0.0
    if e_ref_run is not None:
        shift = float(meta()["molecules"][mol]["E_ref_ev"]) - e_ref_run  # labels -> run convention: + n_mol * shift
    out, preds = liquid_metrics(mol, d, E, F, Em, Fm, ix, shift)
    out.update({"set": setname, "checkpoint": str(ckpt), "E_ref_ev_used": e_ref_run})
    if rot:
        pf = lambda R, Z, N: predict(model, params, R, Z, N)  # noqa: E731
        out["rot"] = rot_liquid(mol, d, E, F, Em, Fm, Rm, Zm, PN, ix, shift, pf, rot, base=out)
    return out, preds


def rot_liquid(mol, d, E, F, Em, Fm, Rm, Zm, PN, ix, shift, predict_fn, K, base=None):
    """Rotated-copy block of evaluate_ckpt (see module docstring)."""
    from scalecommon import ROT_SEED, back_rotate, pred_delta, rot_predict, summarize_copies  # lazy: workers may hold an older scalecommon

    rots, Er, Fr = rot_predict(predict_fn, d["R"], d["Z"], d["N"], K)
    rots_m, Emr, Fmr = rot_predict(predict_fn, Rm, Zm, PN, K)
    Fb, Fmb = back_rotate(rots, Fr), back_rotate(rots_m, Fmr)
    copies = [liquid_metrics(mol, d, Er[k], Fb[k], Emr[k], Fmb[k], ix, shift, err_rot=rots[k])[0] for k in range(K)]
    out = {"K": int(K), "seed": ROT_SEED, "frame": "rows rotated independently; force/F_int errors in the dimer's rotated frame"}
    out.update(summarize_copies(copies, base))
    out["pred_delta"] = pred_delta(E, F, rots, Er, Fr, d["N"])
    out["pred_delta_fragments"] = pred_delta(Em, Fm, rots_m, Emr, Fmr, PN)
    return out


def liquid_metrics(mol, d, E, F, Em, Fm, ix, shift, err_rot=None):
    """Metrics (kcal/mol) from predictions E, F (rows of d) and Em, Fm (uid pool, index ix). err_rot (n, 3, 3):
    rotate each row's force / F_int error vectors before scoring (rotated-frame metrics)."""
    pad = MOL[mol]["pad"]; n = MOL[mol]["n_mono"]
    out = {}
    kind = d["kind"]; nm = np.where(kind == 0, 1, 2)
    Eref = (d["E"] + nm * shift) * KCAL; Ep = E * KCAL
    real = np.arange(pad)[None, :] < d["N"][:, None]
    Ferr = (F - d["F"]) * KCAL
    if err_rot is not None:
        Ferr = np.einsum("bij,baj->bai", err_rot, Ferr)
    for name, m in (("monomer", kind == 0), ("dimer", kind == 1)):
        dF = Ferr[m][real[m]].ravel()
        out[name] = dict(E=_stats(Ep[m] - Eref[m]), F=_stats(dF))
    dim = np.flatnonzero(kind == 1)
    a = np.array([ix[str(u)] for u in d["fragA"][dim]]); b = np.array([ix[str(u)] for u in d["fragB"][dim]])
    eint_p = (E[dim] - Em[a] - Em[b]) * KCAL
    eint_r = d["E_int"][dim] * KCAL
    fint_p = F[dim].copy(); fint_p[:, :n] -= Fm[a, :n]; fint_p[:, n:2 * n] -= Fm[b, :n]
    dfi = (fint_p[:, :2 * n] - d["F_int"][dim, :2 * n]) * KCAL        # (ndim, 2n, 3)
    if err_rot is not None:
        dfi = np.einsum("bij,baj->bai", err_rot[dim], dfi)
    eerr = eint_p - eint_r
    r = d["r_com"][dim]
    bands = {}
    for lab, lo, hi in BANDS:
        m = (r >= lo) & (r < hi)
        bands[lab] = dict(n=int(m.sum()), E_int=_stats(eerr[m]), F_int=_stats(dfi[m].ravel()),
                          E_int_signed_mean=float(eerr[m].mean()) if m.any() else None,
                          worst_E_int_rows=[int(dim[k]) for k in np.flatnonzero(m)[np.argsort(-np.abs(eerr[m]))[:5]]] if m.any() else [])
    from scipy.spatial.distance import cdist
    dmin = np.array([cdist(d["R"][i, :n], d["R"][i, n:2 * n]).min() for i in dim])
    for lab, m in (("Eref<10", eint_r < 10.0), ("Eref>=10", eint_r >= 10.0), ("dmin<1.6", dmin < 1.6)):
        bands[lab] = dict(n=int(m.sum()), E_int=_stats(eerr[m]), F_int=_stats(dfi[m].ravel()),
                          E_int_signed_mean=float(eerr[m].mean()) if m.any() else None)
    out["E_int"] = bands["all"]["E_int"]; out["F_int"] = bands["all"]["F_int"]; out["bands"] = bands
    return out, dict(E_pred=Ep, F_pred=F * KCAL, E_int_pred=eint_p, E_int_ref=eint_r, r_com=r, dimer_rows=dim, dmin=dmin)


def _needs(path, rot, force):
    if force or not path.exists():
        return True
    return bool(rot) and json.load(open(path)).get("rot", {}).get("K") != int(rot)


def evaluate_run(run_dir, which=("best",), setname="test", force=False, rot=0):
    run_dir = Path(run_dir); info = json.load(open(run_dir / "run.json")); mol = info["mol"]
    res = {}
    for w in which:
        ck = run_dir / f"{info['id']}_{w}.json"
        outp = run_dir / f"eval_{w}_liquid{'' if setname == 'test' else '_' + setname}.json"
        if not ck.exists() or not _needs(outp, rot, force):
            continue
        m, p = evaluate_ckpt(ck, mol, setname, eref_for_run(info["id"], mol), rot=rot)
        json.dump(m, open(outp, "w"), indent=1)
        np.savez(outp.with_suffix(".npz"), **p)
        res[w] = m
    return res


def line(tag, m):
    b = m["bands"]
    f = lambda s: "–" if s is None else f"{s['MAE']:.3f}/{s['max']:.2f}"
    return (f"{tag}: E_int MAE/max all {f(b['all']['E_int'])}  <4.5 {f(b['<4.5']['E_int'])}  | F_int MAE/max all {f(b['all']['F_int'])}"
            f"  <4.5 {f(b['<4.5']['F_int'])} | E_ref<10: E_int {f(b['Eref<10']['E_int'])} F_int {f(b['Eref<10']['F_int'])} (n_wall={b['Eref>=10']['n']}) | dimer F MAE {m['dimer']['F']['MAE']:.3f}"
            + ("" if "rot" not in m else
               f"\n  rot K={m['rot']['K']}: max|d| E_int MAE {m['rot']['max_abs_delta']['E_int']['MAE']:.2e} F_int MAE {m['rot']['max_abs_delta']['F_int']['MAE']:.2e}"
               f" F_int RMSE {m['rot']['max_abs_delta']['F_int']['RMSE']:.2e} | pred max|dE| {m['rot']['pred_delta']['E_absmax']:.2e} max|dF| {m['rot']['pred_delta']['F_absmax']:.2e}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?"); ap.add_argument("--ckpt"); ap.add_argument("--mol"); ap.add_argument("--out")
    ap.add_argument("--which", nargs="+", default=["best"]); ap.add_argument("--set", default="test"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--rot", type=int, default=0, help="also evaluate K fixed-seed rotated copies (opt-in; 4 is typical)")
    ap.add_argument("--eref", type=float, help="with --ckpt: E_ref (eV) the checkpoint was trained with")
    a = ap.parse_args()
    if a.ckpt:
        m, p = evaluate_ckpt(a.ckpt, a.mol, a.set, a.eref, rot=a.rot)
        o = Path(a.out or Path(a.ckpt).parent); o.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(o / f"eval_liquid_{a.set}.json", "w"), indent=1); print(line(Path(a.ckpt).name, m))
    else:
        for w, m in evaluate_run(a.run_dir, a.which, a.set, a.force, rot=a.rot).items():
            print(line(f"{Path(a.run_dir).name} {w}", m))
