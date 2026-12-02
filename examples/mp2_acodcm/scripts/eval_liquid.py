"""Evaluate a checkpoint on a new RI-MP2 label set (default: frozen liquid TEST {mol}_test.npz).

Metrics (kcal/mol, kcal/mol/A; F per Cartesian component):
  dimer/monomer E and F MAE; E_int = E_AB - E_A - E_B and F_int = F_AB - [F_A; F_B] (fragments by uid, any label file)
  with MAE, RMSE, max|err|, 99th percentile; the same per r_COM bin, plus a combined < 4.5 A band.
  python eval_liquid.py <run_dir> [--which best final] [--set test]   |   --ckpt X.json --mol dcm --out dir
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


def evaluate_ckpt(ckpt, mol, setname="test", e_ref_run=None):
    pad = MOL[mol]["pad"]; n = MOL[mol]["n_mono"]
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
    kind = d["kind"]; nm = np.where(kind == 0, 1, 2)
    Eref = (d["E"] + nm * shift) * KCAL; Ep = E * KCAL
    real = np.arange(pad)[None, :] < d["N"][:, None]
    out = {"set": setname, "checkpoint": str(ckpt), "E_ref_ev_used": e_ref_run}
    for name, m in (("monomer", kind == 0), ("dimer", kind == 1)):
        dF = ((F[m] - d["F"][m]) * KCAL)[real[m]].ravel()
        out[name] = dict(E=_stats(Ep[m] - Eref[m]), F=_stats(dF))
    dim = np.flatnonzero(kind == 1)
    a = np.array([ix[str(u)] for u in d["fragA"][dim]]); b = np.array([ix[str(u)] for u in d["fragB"][dim]])
    eint_p = (E[dim] - Em[a] - Em[b]) * KCAL
    eint_r = d["E_int"][dim] * KCAL
    fint_p = F[dim].copy(); fint_p[:, :n] -= Fm[a, :n]; fint_p[:, n:2 * n] -= Fm[b, :n]
    dfi = (fint_p[:, :2 * n] - d["F_int"][dim, :2 * n]) * KCAL        # (ndim, 2n, 3)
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


def evaluate_run(run_dir, which=("best",), setname="test", force=False):
    run_dir = Path(run_dir); info = json.load(open(run_dir / "run.json")); mol = info["mol"]
    res = {}
    for w in which:
        ck = run_dir / f"{info['id']}_{w}.json"
        outp = run_dir / f"eval_{w}_liquid{'' if setname == 'test' else '_' + setname}.json"
        if not ck.exists() or (outp.exists() and not force):
            continue
        m, p = evaluate_ckpt(ck, mol, setname, eref_for_run(info["id"], mol))
        json.dump(m, open(outp, "w"), indent=1)
        np.savez(outp.with_suffix(".npz"), **p)
        res[w] = m
    return res


def line(tag, m):
    b = m["bands"]
    f = lambda s: "–" if s is None else f"{s['MAE']:.3f}/{s['max']:.2f}"
    return (f"{tag}: E_int MAE/max all {f(b['all']['E_int'])}  <4.5 {f(b['<4.5']['E_int'])}  | F_int MAE/max all {f(b['all']['F_int'])}"
            f"  <4.5 {f(b['<4.5']['F_int'])} | E_ref<10: E_int {f(b['Eref<10']['E_int'])} F_int {f(b['Eref<10']['F_int'])} (n_wall={b['Eref>=10']['n']}) | dimer F MAE {m['dimer']['F']['MAE']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?"); ap.add_argument("--ckpt"); ap.add_argument("--mol"); ap.add_argument("--out")
    ap.add_argument("--which", nargs="+", default=["best"]); ap.add_argument("--set", default="test"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.ckpt:
        m, p = evaluate_ckpt(a.ckpt, a.mol, a.set)
        o = Path(a.out or Path(a.ckpt).parent); o.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(o / f"eval_liquid_{a.set}.json", "w"), indent=1); print(line(Path(a.ckpt).name, m))
    else:
        for w, m in evaluate_run(a.run_dir, a.which, a.set, a.force).items():
            print(line(f"{Path(a.run_dir).name} {w}", m))
