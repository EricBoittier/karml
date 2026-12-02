"""PET-free relabelling + nested rule-A subsets for the phase-0 scaling pilot (2 Dec 2026).

1. Relabel: E = E_total - n_mol * E_ref with E_ref = MP2 relaxed monomer (ACO) / lowest train monomer (DCM), replacing
   the PET-student-derived E_ref of ../acodcm_mp2/data (median of E_total - E_student). R/Z/N/F/kind/r_com/... are
   copied unchanged. Writes data/{mol}_{train,valid,test}.npz + data/meta.json.
2. Subsets (SCALING_PLAN.md section 2, rule A): per seed a nested monomer permutation (fixed fraction 205/N_train) and
   a nested dimer permutation stratified by r_COM quintile (every prefix keeps the r_COM histogram). Subset N = first
   round(N*f_mono) monomers + first N - n_mono dimers. N=all is the full train file (same for every seed).
   Writes subsets/{mol}_s{seed}_n{N}.npz (+ 'train_index' = row in data/{mol}_train.npz) and subsets/index.json.
"""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(os.environ.get("MP2_ACODCM_WORK", Path.cwd() / "work_mp2_acodcm")).resolve()  # working dir (data/, subsets/, runs/, ...)
# July RI-MP2 split files (R, Z, N, F, E_total, kind, r_com, src_index, source) + meta.json
SRC = Path(os.environ.get("MP2_ACODCM_SRC", "/mmhome/boittier/home/metatomic-runs/training/acodcm_mp2/data"))
HA = 27.211386  # eV per hartree (same constant as the RI-MP2 label collector, label/STATUS.md)
ACO_RELAXED_MP2_HA = -192.761510943  # MP2 relaxed monomer (ACO, ORCA 6.0.1 TightOpt; 6.1.0 gives -192.761511188, kept old)
DCM_RELAXED_MP2_HA = -958.603746698537  # MP2 relaxed monomer (DCM, ORCA 6.1.0 TightOpt+NumFreq, r0opt, 2 Dec)
NS = [500, 1000, 2000, 4000]
SEEDS = [0, 1, 2]
MOLS = {"aco": 0, "dcm": 1}


def _save(path, d):
    """Atomic npz write (running jobs may be opening these files)."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, path)


def main():
    for sub in ("data", "subsets"):
        (HERE / sub).mkdir(parents=True, exist_ok=True)
    old_meta = json.load(open(SRC / "meta.json"))
    meta = {"source": str(SRC), "units": old_meta["units"], "method": old_meta["method"], "molecules": {}}
    index = {}
    for mol, mid in MOLS.items():
        tr = np.load(SRC / f"{mol}_train.npz", allow_pickle=True)
        mono = tr["kind"] == 0
        e_min = float(tr["E_total"][mono].min())
        # ACO: MP2 relaxed monomer (label/eref_provisional.json, ORCA 6.0.1 TightOpt); DCM: relaxed pending -> lowest train monomer
        e_ref = (ACO_RELAXED_MP2_HA if mol == "aco" else DCM_RELAXED_MP2_HA) * HA
        for split in ("train", "valid", "test"):
            d = dict(np.load(SRC / f"{mol}_{split}.npz", allow_pickle=True))
            nm = np.where(d["kind"] == 0, 1, 2)
            d["E"] = d["E_total"] - nm * e_ref
            _save(HERE / "data" / f"{mol}_{split}.npz", d)
        om = old_meta["molecules"][mol]
        meta["molecules"][mol] = {
            "E_ref_ev": e_ref, "E_ref_hartree": e_ref / HA,
            "E_ref_rule": ("RI-MP2 relaxed monomer (ORCA 6.0.1 TightOpt; label/eref_provisional.json), PET-free" if mol == "aco"
                           else "RI-MP2 relaxed monomer (ORCA 6.1.0 TightOpt+NumFreq, r0opt), PET-free"),
            "E_ref_min_train_monomer_ev": e_min,
            "E_ref_old_pet_ev": om["E_ref_ev"],
            "shift_vs_old_kcal_per_monomer": (e_ref - om["E_ref_ev"]) * 23.060549,
            "aco_mp2_relaxed_monomer_hartree": ACO_RELAXED_MP2_HA if mol == "aco" else None,
            "min_train_monomer_minus_E_ref_kcal": (e_min - e_ref) * 23.060549,
            "n": om["n"], "n_monomers": om["n_monomers"], "pad": om["pad"],
        }
        # ---- subsets (rule A) ----
        n_tr = len(tr["E"])
        f_mono = mono.sum() / n_tr
        mono_idx = np.flatnonzero(mono)
        dim_idx = np.flatnonzero(~mono)
        q = np.quantile(tr["r_com"][dim_idx], [0.2, 0.4, 0.6, 0.8])
        strata = np.searchsorted(q, tr["r_com"][dim_idx])
        for seed in SEEDS:
            rng = np.random.default_rng(10_000 + 100 * seed + mid)
            mono_perm = rng.permutation(mono_idx)
            keys = np.empty(len(dim_idx))
            for s in range(5):
                m = np.flatnonzero(strata == s)
                order = rng.permutation(len(m))
                keys[m[order]] = (np.arange(len(m)) + rng.uniform(size=len(m))) / len(m)
            dim_perm = dim_idx[np.argsort(keys, kind="stable")]
            for N in NS:
                n_mono = int(round(N * f_mono))
                sel = np.concatenate([mono_perm[:n_mono], dim_perm[:N - n_mono]])
                sel = np.sort(sel)
                d = dict(np.load(HERE / "data" / f"{mol}_train.npz", allow_pickle=True))
                sub = {k: (v[sel] if (hasattr(v, "shape") and v.shape and v.shape[0] == n_tr) else v) for k, v in d.items()}
                sub["train_index"] = sel
                out = HERE / "subsets" / f"{mol}_s{seed}_n{N}.npz"
                _save(out, sub)
                hist = np.bincount(strata[np.searchsorted(dim_idx, sel[~mono[sel]])], minlength=5).tolist()
                index[f"{mol}_s{seed}_n{N}"] = {"path": str(out), "N": int(len(sel)), "n_mono": n_mono,
                                                 "n_dimer": int(len(sel) - n_mono), "rcom_quintile_counts": hist,
                                                 "n_unique_train_monomers_in_mono_rows": n_mono}
            np.save(HERE / "subsets" / f"{mol}_s{seed}_perm_mono.npy", mono_perm)
            np.save(HERE / "subsets" / f"{mol}_s{seed}_perm_dimer.npy", dim_perm)
        index[f"{mol}_all"] = {"path": str(HERE / "data" / f"{mol}_train.npz"), "N": int(n_tr),
                               "n_mono": int(mono.sum()), "n_dimer": int((~mono).sum())}
        meta["molecules"][mol]["rcom_quintile_edges"] = q.tolist()
        meta["molecules"][mol]["f_mono"] = float(f_mono)
    json.dump(meta, open(HERE / "data" / "meta.json", "w"), indent=1)
    json.dump(index, open(HERE / "subsets" / "index.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))
    for k, v in index.items():
        print(k, v["N"], v["n_mono"], v["n_dimer"], v.get("rcom_quintile_counts"))


if __name__ == "__main__":
    main()
