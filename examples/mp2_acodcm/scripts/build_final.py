"""Final training data (July + round-1 + round-2 dense grid + bond-stretch labels) and its run-list rows.

  python build_final.py <mol> [--l0 128/0/2] [--dry]

Sources in $MP2_ACODCM_LABELS (E rebuilt from E_total with this pilot's E_ref = MP2 relaxed monomer):
  July train ($MP2_ACODCM_WORK/data/{mol}_train.npz), {mol}_r1sel, {mol}_r1rand, the round-2 dense grid {mol}_r2*.npz
  (taken from the sibling directory data_r2_all/ if present, which keeps the > 80 kcal/mol monomers and their dimers),
  {mol}_stretch*.npz (pools + 1-D stretch and stretch x bend scans, with a per-row `coord` label), {mol}_monomers.npz.
  Test only (never trained on): the liquid test set, rotation scans, July test, the held-out stretch curves.
Loss weights W (karml physnet-train reads an optional per-structure W):
  deformation energy dE = monomer E - E_ref (kcal/mol; dimers: max over their two fragments).
  dE > 300 -> dropped (cap); 80 < dE <= 300 -> W = 0.1; else W = 1. July rows W = 1.
Validation (by monomer geometry, no leakage): 5 % of the distinct monomer geometries of r1/r2/stretch-pool rows are held
  out; every row containing a held-out monomer goes to valid. Valid = July valid + that holdout.
Stretch scans: per scan type with > 1 equivalent coordinate (e.g. the C-H bonds), the last coordinate's curve is held
  out (subsets/final/{mol}_stretch_test.npz); the rest train.  The held-out curve is the symmetry mirror of a trained
  one, so it is a fit check, not an independent test.
Writes subsets/final/{mol}_{train,valid}.npz, {mol}_n{N}_s{seed}.npz (nested scaling subsets), {mol}_final_info.json, and
prepends rows to runlist.jsonl: production (32/1/2 and 32/2/2, optional L = 0 cell; 3 seeds; 600k steps), then the
compact scaling study (same cells; N = 2k, 5k, 10k, 20k, all; 3 seeds; 300k steps).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import DATA, HERE, KCAL, LABEL_DIR, MOL, meta  # noqa

KEYS = ("R", "Z", "N", "E", "F", "E_total", "kind", "r_com", "W")
OUT = HERE / "subsets" / "final"
NS = [2000, 5000, 10000, 20000]


def mkey(R, n):
    return tuple(np.round(pdist(R[:n]), 2))


def load_label(path, mol):
    d = dict(np.load(path, allow_pickle=True))
    e_ref = float(meta()["molecules"][mol]["E_ref_ev"])
    nm = np.where(np.asarray(d["kind"]) == 0, 1, 2)
    d["E"] = np.asarray(d["E_total"], float).reshape(-1) - nm * e_ref
    if "not_converged" in d:
        keep = ~np.asarray(d["not_converged"], bool)
        d = {k: (v[keep] if hasattr(v, "shape") and v.shape and v.shape[0] == len(keep) else v) for k, v in d.items()}
    d["_src"] = path.name
    return d


def pick(d, idx, W):
    out = {k: np.asarray(d[k])[idx] for k in ("R", "Z", "N", "E", "F", "E_total", "kind")}
    out["r_com"] = np.asarray(d["r_com"], float)[idx] if "r_com" in d else np.full(len(idx), np.nan)
    out["W"] = np.asarray(W, np.float32)
    return out


def cat(parts):
    parts = [p for p in parts if p and len(p["E"])]
    # zero-pad atom axes to the widest part (ACO stretch monomers are stored 10-wide, the rest dimer-wide 20)
    w = max(np.asarray(p["R"]).shape[1] for p in parts)
    for p in parts:
        pad = w - np.asarray(p["R"]).shape[1]
        if pad:
            p["R"] = np.pad(np.asarray(p["R"]), ((0, 0), (0, pad), (0, 0)))
            p["F"] = np.pad(np.asarray(p["F"]), ((0, 0), (0, pad), (0, 0)))
            p["Z"] = np.pad(np.asarray(p["Z"]), ((0, 0), (0, pad)))
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in KEYS}


def save(path, d):
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mol"); ap.add_argument("--l0", default="none"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); mol = a.mol; n = MOL[mol]["n_mono"]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261202 + (mol == "dcm"))
    # ---- sources
    r2dir = LABEL_DIR.parent / "data_r2_all"
    files = {"r1sel": LABEL_DIR / f"{mol}_r1sel.npz", "r1rand": LABEL_DIR / f"{mol}_r1rand.npz"}
    r2 = sorted(r2dir.glob(f"{mol}_r2*.npz")) or sorted(LABEL_DIR.glob(f"{mol}_r2dense*.npz"))
    for p in r2:
        files[p.stem.split("_", 1)[1]] = p
    for p in sorted(LABEL_DIR.glob(f"{mol}_stretch*.npz")):
        files[p.stem.split("_", 1)[1]] = p
    if (LABEL_DIR / f"{mol}_monomers.npz").exists():
        files["monomers"] = LABEL_DIR / f"{mol}_monomers.npz"
    missing = [k for k, p in files.items() if not p.exists()]
    if missing or not r2 or not any(k.startswith("stretch") for k in files):
        print("NOT READY: missing", missing, "r2", [p.name for p in r2], "stretch", [k for k in files if k.startswith("stretch")])
        if not a.dry:
            sys.exit(3)
    sets = {k: load_label(p, mol) for k, p in files.items() if p.exists()}
    # ---- monomer deformation energies by uid (fragments are rows of some label file) and by geometry key
    mono_E = {}
    for d in sets.values():
        for i in np.flatnonzero(np.asarray(d["kind"]) == 0):
            if "uid" in d:
                mono_E[str(d["uid"][i])] = float(d["E"][i]) * KCAL
    def frag_dE(d, i):
        if int(d["kind"][i]) == 0:
            return float(d["E"][i]) * KCAL
        vals = [mono_E.get(str(d[f][i]), np.nan) for f in ("fragA", "fragB") if f in d]
        return float(np.nanmax(vals)) if vals and np.isfinite(vals).any() else 0.0
    # ---- holdout by monomer geometry (r1/r2/stretch pools; stretch scan curves handled separately)
    train_parts, valid_parts, test_parts = [], [], []
    stats = {}
    all_keys = set()
    rowkeys = {}
    for name, d in sets.items():
        ks = []
        for i in range(len(d["E"])):
            if int(d["kind"][i]) == 0:
                ks.append((mkey(d["R"][i], n),))
            else:
                ks.append((mkey(d["R"][i][:n], n), mkey(d["R"][i][n:2 * n], n)))
        rowkeys[name] = ks
        if name != "monomers":
            for k in ks:
                all_keys.update(k)
    all_keys = sorted(all_keys)
    held = set(all_keys[i] for i in rng.choice(len(all_keys), max(1, int(round(0.05 * len(all_keys)))), replace=False))
    for name, d in sets.items():
        dE = np.array([frag_dE(d, i) for i in range(len(d["E"]))])
        W = np.where(dE > 80.0, 0.1, 1.0)
        keep = dE <= 300.0
        isheld = np.array([any(k in held for k in ks) for ks in rowkeys[name]]) & (name != "monomers")
        test_mask = np.zeros(len(d["E"]), bool)
        if name.startswith("stretch") and "coord" in d:
            coords = np.asarray(d["coord"]).astype(str)
            types = {}
            for c in np.unique(coords):
                if c == "pool":
                    continue
                types.setdefault(c.split(":")[0], []).append(c)
            heldc = {sorted(v)[-1] for v in types.values() if len(v) > 1}
            test_mask = np.isin(coords, list(heldc))
            isheld &= (coords == "pool")
            stats[f"{name}_test_coords"] = sorted(heldc)
        tr = np.flatnonzero(keep & ~isheld & ~test_mask); va = np.flatnonzero(keep & isheld & ~test_mask); te = np.flatnonzero(test_mask)
        train_parts.append(pick(d, tr, W[tr])); valid_parts.append(pick(d, va, W[va]))
        if len(te):
            test_parts.append(pick(d, te, W[te]))
        stats[name] = dict(n=int(len(d["E"])), train=int(len(tr)), valid=int(len(va)), test=int(len(te)),
                           dropped_gt300=int((~keep).sum()), w01=int(((W < 1) & keep).sum()), src=str(files[name]))
    july = dict(np.load(DATA / f"{mol}_train.npz", allow_pickle=True)); jv = dict(np.load(DATA / f"{mol}_valid.npz", allow_pickle=True))
    for d in (july, jv):
        d["W"] = np.ones(len(d["E"]), np.float32)
    train = cat([{k: july[k] for k in KEYS}] + train_parts)
    valid = cat([{k: jv[k] for k in KEYS}] + valid_parts)
    info = dict(mol=mol, n_train=int(len(train["E"])), n_valid=int(len(valid["E"])), n_july_train=int(len(july["E"])),
                n_held_monomer_geoms=len(held), n_monomer_geoms=len(all_keys), per_source=stats, l0_cell=a.l0,
                weights="W=0.1 for 80<dE<=300 kcal/mol (monomer deformation; dimers: max over fragments), dropped dE>300")
    print(json.dumps({k: v for k, v in info.items() if k != "per_source"}), "\n", json.dumps(stats, indent=0)[:3000])
    if a.dry:
        return
    save(OUT / f"{mol}_train.npz", train); save(OUT / f"{mol}_valid.npz", valid)
    if test_parts:
        save(OUT / f"{mol}_stretch_test.npz", cat(test_parts))
    # nested scaling subsets: permutation of training units (July rows and label rows; a label dimer travels with nothing
    # else -- fragments are independent rows), the first N rows
    for s in (0, 1, 2):
        perm = np.random.default_rng(1000 + s).permutation(len(train["E"]))
        for N in NS:
            if N < len(train["E"]):
                idx = np.sort(perm[:N])
                save(OUT / f"{mol}_n{N}_s{s}.npz", {k: v[idx] for k, v in train.items()})
    json.dump(info, open(OUT / f"{mol}_final_info.json", "w"), indent=1)
    # ---- runs (prepended to runlist.jsonl)
    # An L = 0 cell is added only as a 3-seed production row (no scaling) when --l0 is given; it qualifies only if it
    # is stable in MD and clearly faster than 32/1/2.
    cells = [(32, 1, 2, 3), (32, 2, 2, 3)]
    l0cells = [] if a.l0.strip().lower() == "none" else [tuple(int(x) for x in (a.l0.split("/") + ["3"])[:4])]
    tag = lambda c: f"f{c[0]}l{c[1]}t{c[2]}" + (f"r{c[3]}" if c[3] != 3 else "")
    rows = []
    for c in cells + l0cells:
        for s in (0, 1, 2):
            rows.append(dict(id=f"prod_final_{mol}_{tag(c)}_s{s}_lr5e-4_600k", group="final_prod", mol=mol, features=c[0],
                             max_degree=c[1], num_iterations=c[2], n_res=c[3], N="final", seed=s, lr="5e-4", max_steps=600000,
                             data=str(OUT / f"{mol}_train.npz"), valid=str(OUT / f"{mol}_valid.npz")))
    for N in NS[::-1] + ["all"]:
        for c in cells:
            for s in (0, 1, 2):
                rows.append(dict(id=f"fsc_{mol}_{tag(c)}_n{N}_s{s}_lr5e-4", group="final_scaling", mol=mol, features=c[0],
                                 max_degree=c[1], num_iterations=c[2], n_res=c[3], N=str(N), seed=s, lr="5e-4", max_steps=300000,
                                 data=str(OUT / (f"{mol}_train.npz" if N == "all" else f"{mol}_n{N}_s{s}.npz")), valid=str(OUT / f"{mol}_valid.npz")))
    rl = HERE / "runlist.jsonl"
    old = [json.loads(l) for l in open(rl) if l.strip()] if rl.exists() else []
    ids = {r["id"] for r in old}
    new = [r for r in rows if r["id"] not in ids]
    tmp = rl.with_suffix(".tmp")
    with open(tmp, "w") as f:  # new rows first (top priority); workers re-read the list every loop
        for r in new + old:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, rl)
    print("added", sum(r["group"] == "final_prod" for r in new), "production +",
          sum(r["group"] != "final_prod" for r in new), "scaling runs")

if __name__ == "__main__":
    main()
