"""New RI-MP2 label sets (triples: dimer + fragments referenced by uid, deduplicated across files) for one molecule."""
from __future__ import annotations

import json

import numpy as np

from scalecommon import LABEL_DIR, MOL, meta

KEYS = ("R", "Z", "N", "E", "F", "E_total", "kind", "r_com")


def load(mol, name):
    """Label file -> dict (E rebuilt from E_total with this pilot's E_ref; not_converged rows flagged)."""
    d = dict(np.load(LABEL_DIR / f"{mol}_{name}.npz", allow_pickle=True))
    u = json.loads(str(d["_mmml_units"]))
    e_ref = float(meta()["molecules"][mol]["E_ref_ev"])
    nm = np.where(d["kind"] == 0, 1, 2)
    d["E"] = d["E_total"] - nm * e_ref
    d["_E_ref_file_ev"] = u.get("E_ref_ev"); d["_mol"] = mol
    return d


def uid_pool(mol):
    """All monomer rows of every label file of this molecule: uid -> (R, Z, N, E, F)."""
    pool = {}
    for p in sorted(LABEL_DIR.glob(f"{mol}_*.npz")):
        d = load(mol, p.stem.split("_", 1)[1])
        for i in np.flatnonzero(d["kind"] == 0):
            pool.setdefault(str(d["uid"][i]), dict(R=d["R"][i], Z=d["Z"][i], N=int(d["N"][i]), E=float(d["E"][i]), F=d["F"][i]))
    return pool


def rows_with_fragments(d, dimer_idx, pool):
    """Selected dimer rows of d plus their fragments (each fragment once), as a KEYS dict."""
    out = {k: [] for k in KEYS}
    seen = set()
    for i in dimer_idx:
        for k in KEYS:
            out[k].append(d[k][i])
        for fu in (str(d["fragA"][i]), str(d["fragB"][i])):
            if fu in seen:
                continue
            seen.add(fu)
            f = pool[fu]
            for k in ("R", "Z", "N", "E", "F"):
                out[k].append(f[k])
            out["E_total"].append(f["E"] + float(meta()["molecules"][d["_mol"]]["E_ref_ev"])); out["kind"].append(0); out["r_com"].append(np.nan)
    return {k: np.array(v) for k, v in out.items()}
