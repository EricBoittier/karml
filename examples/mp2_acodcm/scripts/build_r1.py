"""Round-1 retrain data + TOP-priority runlist rows for one molecule (coordinator request, 2 Dec).

Train files (subsets/, picked up by the running workers via N = <tag>):
  {mol}_s{0,1,2}_nr1all.npz    July train + r1sel + r1rand (all converged rows)          -> production r1, 3 seeds, 600k
  {mol}_s0_nr1rand.npz         July train + r1rand (500 dimers + their fragments)          -> selection ablation (random)
  {mol}_s0_nr1sel500.npz       July train + 500 random r1sel dimers + their fragments      -> selection ablation (committee)
Valid stays the July valid (the running workers cannot take a new valid file without a restart; r1 holdout skipped).
  python build_r1.py <mol>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labelsets import KEYS, load, rows_with_fragments, uid_pool  # noqa
from scalecommon import DATA, HERE, MOL  # noqa


def cat(*ds):
    return {k: np.concatenate([np.asarray(d[k]) for d in ds]) for k in KEYS}


def save(path, d):
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, path)


def main(mol):
    july = dict(np.load(DATA / f"{mol}_train.npz", allow_pickle=True))
    july = {k: july[k] for k in KEYS}
    sel, rnd = load(mol, "r1sel"), load(mol, "r1rand")
    pool = uid_pool(mol)
    ok = lambda d: ~np.asarray(d["not_converged"], bool)
    sel_all = {k: np.asarray(sel[k])[ok(sel)] for k in KEYS}
    rnd_all = {k: np.asarray(rnd[k])[ok(rnd)] for k in KEYS}
    full = cat(july, sel_all, rnd_all)
    for s in (0, 1, 2):
        p = HERE / "subsets" / f"{mol}_s{s}_nr1all.npz"
        if s == 0:
            save(p, full)
        elif not p.exists():
            os.symlink(p.with_name(f"{mol}_s0_nr1all.npz").name, p)
    save(HERE / "subsets" / f"{mol}_s0_nr1rand.npz", cat(july, rnd_all))
    rng = np.random.default_rng(20261202 + (mol == "dcm"))
    dimers = np.flatnonzero((sel["kind"] == 1) & ok(sel))
    pick = np.sort(rng.choice(dimers, 500, replace=False))
    sub = rows_with_fragments(sel, pick, pool)
    save(HERE / "subsets" / f"{mol}_s0_nr1sel500.npz", cat(july, sub))
    info = dict(mol=mol, n_july=len(july["E"]), n_r1sel=len(sel_all["E"]), n_r1rand=len(rnd_all["E"]), n_r1all=len(full["E"]),
                n_r1rand_train=len(july["E"]) + len(rnd_all["E"]), n_r1sel500_rows=len(sub["E"]),
                n_r1sel500_train=len(july["E"]) + len(sub["E"]), r1sel500_dimer_rows=pick.tolist(),
                not_converged_dropped=int((~ok(sel)).sum() + (~ok(rnd)).sum()), valid="July valid (no r1 holdout)")
    json.dump(info, open(HERE / "subsets" / f"{mol}_r1_info.json", "w"), indent=1)
    print({k: v for k, v in info.items() if k != "r1sel500_dimer_rows"})
    # TOP-priority runlist rows (atomic rewrite; workers re-read it every loop)
    rl = HERE / "runlist.jsonl"
    rows = [json.loads(l) for l in open(rl) if l.strip()]
    new = []
    def add(tag, seed):
        rid = f"r1_{mol}_f32l1t2_n{tag}_s{seed}_lr5e-4_600k"
        if not any(r["id"] == rid for r in rows):
            new.append(dict(id=rid, group="r1", mol=mol, features=32, max_degree=1, num_iterations=2, N=tag, seed=seed,
                            lr="5e-4", max_steps=600_000))
    for s in (0, 1, 2):
        add("r1all", s)
    add("r1rand", 0); add("r1sel500", 0)
    tmp = rl.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in new + rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, rl)
    print("added", [r["id"] for r in new])


if __name__ == "__main__":
    main(sys.argv[1])
