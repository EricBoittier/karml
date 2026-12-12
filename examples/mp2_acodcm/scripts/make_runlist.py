"""Write runlist.jsonl for the phase-0 scratch pilot (order = priority). lr 'auto' = winner of the LR mini-check."""
import json
import os
from pathlib import Path

HERE = Path(os.environ.get("MP2_ACODCM_WORK", Path.cwd() / "work_mp2_acodcm")).resolve()
MOLS = ["aco", "dcm"]
NS = ["500", "1000", "2000", "4000", "all"]
SEEDS = [0, 1, 2]
S = 300_000
CORE = [(16, 1, 2), (32, 1, 2), (64, 1, 2), (128, 1, 2), (32, 1, 3), (32, 2, 2), (64, 2, 2)]
LRCHECK = {16: (16, 1, 2), 64: (64, 2, 2), 128: (128, 1, 2)}  # width -> cell probed at N=all, seed 0
LRS = {"2e-4": 2e-4, "5e-4": 5e-4}


def cell(c):
    return f"f{c[0]}l{c[1]}t{c[2]}"


def rid(mol, c, n, seed, lr, steps=S, prefix=""):
    sfx = "" if steps == S else f"_{steps // 1000}k"
    return f"{prefix}{mol}_{cell(c)}_n{n}_s{seed}_lr{lr}{sfx}"


rows = []
def add(group, mol, c, n, seed, lr, steps=S, prefix=""):
    rows.append(dict(id=rid(mol, c, n, seed, lr, steps, prefix), group=group, mol=mol, features=c[0], max_degree=c[1],
                     num_iterations=c[2], N=n, seed=seed, lr=lr, max_steps=steps))

# 1. production candidates (32/1/2, all data, 600k = 2S; doubles as the convergence check at N=all)
for mol in MOLS:
    for seed in SEEDS:
        add("prod", mol, (32, 1, 2), "all", seed, "5e-4", 2 * S, prefix="prod_")
# 2. LR mini-check (N=all, seed 0); the winner is also the grid run of that cell
for mol in MOLS:
    for w, c in LRCHECK.items():
        for lr in LRS:
            add("lrcheck", mol, c, "all", 0, lr)
# 3. width-32 grid (LR 5e-4, as the existing runs; not covered by the LR check)
for c in [x for x in CORE if x[0] == 32]:
    for n in NS[::-1]:
        for seed in SEEDS:
            for mol in MOLS:
                add("grid32", mol, c, n, seed, "5e-4")
# 4. widths 16/64/128 at the LR-check winner
for c in [x for x in CORE if x[0] != 32][::-1]:
    for n in NS[::-1]:
        for seed in SEEDS:
            for mol in MOLS:
                if n == "all" and seed == 0 and LRCHECK.get(c[0]) == c:
                    continue  # = LR-check run
                add("gridauto", mol, c, n, seed, "auto")
# 5. convergence checks at 2S (seed 0): 32/1/2 at N<all; 64/2/2 at N=all
for n in NS[:-1]:
    for mol in MOLS:
        add("conv", mol, (32, 1, 2), n, 0, "5e-4", 2 * S)
for mol in MOLS:
    add("conv", mol, (64, 2, 2), "all", 0, "auto", 2 * S)

# grid groups: N = all first (feeds the production-size decision early), then 4k ... 500
_g = {"prod": 0, "lrcheck": 1, "grid32": 2, "gridauto": 3, "conv": 4}
_n = {"all": 0, "4000": 1, "2000": 2, "1000": 3, "500": 4}
rows = [r for _, r in sorted(enumerate(rows), key=lambda t: (_g[t[1]["group"]], _n[t[1]["N"]] if t[1]["group"].startswith("grid") else 0, t[0]))]
with open(HERE / "runlist.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
from collections import Counter
print(len(rows), Counter(r["group"] for r in rows))
