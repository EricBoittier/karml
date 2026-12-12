"""Collect the phase-0 scratch pilot: metrics table, power-law fits, plots, and the auto block of SCALING_RESULTS.md.

  python collect.py [--eval-missing]   (--eval-missing: evaluate finished runs lacking eval files, incl. the liquid
                                        test set LABEL_DIR/{mol}_test.npz once it exists)
Re-runnable; safe while runs are in progress (only DONE runs are used).
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import BIN_LABELS, HERE, LABEL_DIR, RUNS  # noqa

RES = HERE / "results"; FIG = HERE / "figs"
DOC = Path(__import__("os").environ.get("MP2_ACODCM_REPORT", HERE / "SCALING_RESULTS.md"))
NALL = {"aco": 7848, "dcm": 9055}
CELLS = ["f16l1t2", "f32l1t2", "f64l1t2", "f128l1t2", "f32l1t3", "f32l2t2", "f64l2t2"]
PARAMS = {"aco": {"f16l1t2": 4522, "f32l1t2": 15178, "f64l1t2": 54922, "f128l1t2": 208138, "f32l1t3": 24778,
                  "f32l2t2": 20618, "f64l2t2": 73994},
          "dcm": {"f16l1t2": 4675, "f32l1t2": 15475, "f64l1t2": 55507, "f128l1t2": 209299, "f32l1t3": 25075,
                  "f32l2t2": 20915, "f64l2t2": 74579}}
# palette: features ramp (yellow->orange->red->dark brown) for the L=1/T=2 axis; blue-green / purple / green variants
STY = {"f16l1t2": ("#D2A21E", "o", "-"), "f32l1t2": ("#B4581B", "s", "-"), "f64l1t2": ("#811206", "D", "-"),
       "f128l1t2": ("#3A1C0C", "^", "-"), "f32l1t3": ("#00908F", "v", "--"), "f32l2t2": ("#8E3578", "P", "--"),
       "f64l2t2": ("#6B7F2A", "X", "-.")}
LABEL = {c: "{}/{}/{}".format(*re.match(r"f(\d+)l(\d)t(\d)", c).groups()) for c in CELLS}
RID = re.compile(r"^(?P<prod>prod_|r1_)?(?P<mol>aco|dcm)_(?P<cell>f\d+l\dt\d)_n(?P<N>\w+?)_s(?P<seed>\d)_lr(?P<lr>[\de\-]+)(?:_(?P<k>\d+)k)?$")


r1rows = []


def load_runs(eval_missing):
    rows = []
    for rd in sorted(RUNS.iterdir()):
        m = RID.match(rd.name)
        if not m or not (rd / "DONE").exists():
            continue
        if eval_missing:
            from eval_run import evaluate
            try:
                evaluate(rd, ("best", "final"), ["mp2test"])
                if (LABEL_DIR / f"{m['mol']}_test.npz").exists():
                    from eval_liquid import evaluate_run as eval_liq
                    eval_liq(rd, ("best",))
            except Exception as e:  # keep collecting
                print("eval failed", rd.name, e)
        info = json.load(open(rd / "run.json"))
        hist = json.load(open(rd / f"{rd.name}_history.json"))
        if m["prod"] == "r1_" or not (m["N"] == "all" or m["N"].isdigit()):
            r1rows.append(rd)
            continue
        r = dict(id=rd.name, prod=bool(m["prod"]), mol=m["mol"], cell=m["cell"], N=NALL[m["mol"]] if m["N"] == "all" else int(m["N"]),
                 Nlab=m["N"], seed=int(m["seed"]), lr=m["lr"], steps=int(m["k"]) * 1000 if m["k"] else 300_000,
                 best_step=hist["best"].get("step"), valid_F=hist["best"].get("valid_forces_mae"),
                 valid_E=hist["best"].get("valid_energy_mae"), train_wall_s=info.get("train_wall_s"),
                 final_valid_F=hist["history"][-1]["valid_forces_mae"] if hist["history"] else None)
        for w in ("best", "final"):
            for s in ("mp2test", "liquid"):
                p = rd / f"eval_{w}_{s}.json"
                if p.exists():
                    e = json.load(open(p))
                    r[f"{w}_{s}"] = e
        rows.append(r)
    return rows


def flat(r, w="best", s="mp2test"):
    e = r.get(f"{w}_{s}")
    if not e:
        return {}
    if s == "liquid":  # eval_liquid.py format
        b = e["bands"]
        g = lambda band, q, k: (b[band][q] or {}).get(k)
        return {"E_MAE": e["dimer"]["E"]["MAE"], "F_MAE": e["dimer"]["F"]["MAE"], "E_int_MAE": g("all", "E_int", "MAE"),
                "E_int_max": g("all", "E_int", "max"), "E_int_MAE_lt45": g("<4.5", "E_int", "MAE"), "E_int_max_lt45": g("<4.5", "E_int", "max"),
                "F_int_MAE": g("all", "F_int", "MAE"), "F_int_max": g("all", "F_int", "max"), "F_int_MAE_lt45": g("<4.5", "F_int", "MAE"),
                "E_int_MAE_cap": g("Eref<10", "E_int", "MAE") if "Eref<10" in b else None, "E_int_max_cap": g("Eref<10", "E_int", "max") if "Eref<10" in b else None,
                "E_int_MAE_wall": g("Eref>=10", "E_int", "MAE") if "Eref>=10" in b else None, "n_wall": (b.get("Eref>=10") or {}).get("n")}
    out = {"E_MAE": e["all"]["E_MAE"], "F_MAE": e["all"]["F_MAE"], "E_RMSE": e["all"]["E_RMSE"], "F_RMSE": e["all"]["F_RMSE"],
           "E_MAE_mono": e.get("monomer", {}).get("E_MAE"), "E_MAE_dimer": e.get("dimer", {}).get("E_MAE"),
           "E_int_MAE": e.get("E_int", {}).get("MAE")}
    for k, v in e.get("liquid_weighted", {}).items():
        out[f"liq_{k}"] = v
    return out


def powerlaw(N, y, yerr):
    """err = a N^-alpha, weighted least squares in log-log (w = 1/SE_log^2). Returns a, alpha, alpha_se."""
    N = np.asarray(N, float); y = np.asarray(y, float); se = np.asarray(yerr, float) / y
    se = np.where(se > 0, se, np.nanmedian(se[se > 0]) if (se > 0).any() else 0.05)
    w = 1 / se ** 2
    X = np.vstack([np.ones_like(N), np.log(N)]).T
    W = np.diag(w)
    cov = np.linalg.inv(X.T @ W @ X)
    b = cov @ X.T @ W @ np.log(y)
    return float(np.exp(b[0])), float(-b[1]), float(np.sqrt(cov[1, 1]))


def boot_alpha(Ns, per_seed, n=2000, rng=np.random.default_rng(0)):
    """Bootstrap over seeds: resample the seed values at each N, refit; 95% CI of alpha."""
    al = []
    for _ in range(n):
        ys = [np.mean(rng.choice(v, len(v))) for v in per_seed]
        al.append(powerlaw(Ns, ys, np.ones(len(ys)) * 0.05 * np.array(ys))[1])
    return [float(np.percentile(al, 2.5)), float(np.percentile(al, 97.5))]


def aggregate(rows, metric, s="mp2test"):
    g = defaultdict(list)
    for r in rows:
        if r["prod"] or r["steps"] != 300_000:
            continue
        v = flat(r, "best", s).get(metric)
        if v is not None:
            g[(r["mol"], r["cell"], r["N"], r["lr"])].append(v)
    return g


def choose_lr(rows):
    """Grid LR per (mol, cell): the one that has grid runs (auto-resolved); for cells with both, the LR-check winner."""
    best = {}
    for r in rows:
        if r["Nlab"] == "all" and r["seed"] == 0 and not r["prod"] and r["steps"] == 300_000:
            best.setdefault((r["mol"], r["cell"]), []).append((r["valid_F"], r["lr"]))
    return {k: min(v)[1] for k, v in best.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval-missing", action="store_true"); a = ap.parse_args()
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    rows = load_runs(a.eval_missing)
    keys = ["id", "mol", "cell", "Nlab", "N", "seed", "lr", "steps", "best_step", "valid_F", "valid_E", "final_valid_F", "train_wall_s"]
    mets = ["E_MAE", "F_MAE", "E_RMSE", "F_RMSE", "E_MAE_mono", "E_MAE_dimer", "E_int_MAE", "liq_E_MAE", "liq_F_MAE", "liq_E_int_MAE"]
    with open(RES / "runs.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(keys + [f"test_{m}" for m in mets] + [f"final_test_{m}" for m in ("E_MAE", "F_MAE")] + [f"liquid_{m}" for m in mets])
        for r in rows:
            fb, ff, fl = flat(r), flat(r, "final"), flat(r, "best", "liquid")
            wr.writerow([r[k] for k in keys] + [fb.get(m) for m in mets] + [ff.get(m) for m in ("E_MAE", "F_MAE")] + [fl.get(m) for m in mets])
    lr_of = choose_lr(rows)
    grid_rows = [r for r in rows if not r["prod"] and r["steps"] == 300_000 and lr_of.get((r["mol"], r["cell"]), r["lr"]) == r["lr"]]
    fits = {}
    sets = ["mp2test"] + (["liquid"] if any("best_liquid" in r for r in rows) else [])
    for s in sets:
        for metric in ("F_MAE", "E_MAE", "E_int_MAE", "liq_F_MAE", "liq_E_int_MAE"):
            g = aggregate(grid_rows, metric, s)
            for mol in ("aco", "dcm"):
                for c in CELLS:
                    pts = sorted((N, v) for (m_, c_, N, lr), v in g.items() if m_ == mol and c_ == c)
                    if len(pts) >= 3:
                        Ns = [p[0] for p in pts]; vals = [p[1] for p in pts]
                        mu = [np.mean(v) for v in vals]; sd = [np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0 for v in vals]
                        aa, al, al_se = powerlaw(Ns, mu, sd)
                        fits[f"{s}|{metric}|{mol}|{c}"] = dict(a=aa, alpha=al, alpha_se=al_se, alpha_ci95_boot=boot_alpha(Ns, vals) if all(len(v) > 1 for v in vals) else None,
                                                             N=Ns, mean=mu, sem=sd, n_seeds=[len(v) for v in vals])
    json.dump(fits, open(RES / "powerlaw_fits.json", "w"), indent=1)
    plots(grid_rows, fits, sets)
    write_doc(rows, grid_rows, fits, lr_of, sets)
    print(f"{len(rows)} finished runs; {len(fits)} fits")


def plots(grid_rows, fits, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#5B646C",
                         "axes.labelcolor": "#15191D", "xtick.color": "#5B646C", "ytick.color": "#5B646C", "grid.color": "#E3E7EA"})
    for s in sets:
        metrics = [("F_MAE", "F MAE (kcal/mol/Å)"), ("E_MAE", "E MAE (kcal/mol)"), ("E_int_MAE", "E_int MAE (kcal/mol)"),
                   ("liq_F_MAE", "liquid-weighted F MAE"), ("liq_E_int_MAE", "liquid-weighted E_int MAE")]
        fig, axes = plt.subplots(2, len(metrics), figsize=(3.1 * len(metrics), 5.6), constrained_layout=True)
        for i, mol in enumerate(("aco", "dcm")):
            for j, (metric, lab) in enumerate(metrics):
                ax = axes[i, j]
                for c in CELLS:
                    f = fits.get(f"{s}|{metric}|{mol}|{c}")
                    if not f:
                        continue
                    col, mk, ls = STY[c]
                    ax.errorbar(f["N"], f["mean"], yerr=f["sem"], fmt=mk, color=col, ms=4.5, lw=1.2, capsize=0,
                                mec="white", mew=0.6, label=f"{LABEL[c]} (α={f['alpha']:.2f})")
                    xx = np.geomspace(min(f["N"]), max(f["N"]), 50)
                    ax.plot(xx, f["a"] * xx ** -f["alpha"], ls=ls, color=col, lw=1.2, alpha=0.85)
                ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major", lw=0.5)
                ax.set_xlabel("N train"); ax.set_ylabel(lab)
                ax.set_title(f"{mol.upper()}", fontsize=9, loc="left")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=6, frameon=False, loc="lower left")
        fig.savefig(FIG / f"error_vs_N_{s}.png", dpi=170); plt.close(fig)
        # r_COM-binned errors at N=all (seed mean) per cell
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
        for i, mol in enumerate(("aco", "dcm")):
            for j, (k, lab) in enumerate([("F_MAE", "F MAE (kcal/mol/Å)"), ("E_MAE", "dimer E MAE (kcal/mol)"), ("E_int_MAE", "E_int MAE (kcal/mol)")]):
                ax = axes[i, j]; x = np.arange(len(BIN_LABELS))
                for c in CELLS:
                    rs = [r for r in grid_rows if r["mol"] == mol and r["cell"] == c and r["Nlab"] == "all" and "rcom_bins" in r.get(f"best_{s}", {})]
                    if not rs:
                        continue
                    v = np.array([[r[f"best_{s}"]["rcom_bins"][b][k] if r[f"best_{s}"]["rcom_bins"][b][k] is not None else np.nan for b in BIN_LABELS] for r in rs])
                    col, mk, ls = STY[c]
                    ax.plot(x, np.nanmean(v, 0), marker=mk, ls=ls, color=col, lw=1.2, ms=4.5, mec="white", mew=0.6, label=f"{LABEL[c]} (n={len(rs)})")
                ax.set_xticks(x, [b + " Å" if b[0] != "<" and b[0] != ">" else b for b in BIN_LABELS], fontsize=7)
                ax.set_yscale("log"); ax.grid(True, lw=0.5); ax.set_xlabel("dimer r_COM bin (Å)"); ax.set_ylabel(lab)
                ax.set_title(f"{mol.upper()}, N = all", fontsize=9, loc="left")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=6, frameon=False)
        fig.savefig(FIG / f"rcom_binned_Nall_{s}.png", dpi=170); plt.close(fig)
        # r_COM binned vs N for production cell
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
        seq = ["#E6C39B", "#DDA463", "#B4581B", "#811206", "#3A1C0C"]
        for i, mol in enumerate(("aco", "dcm")):
            ax = axes[i]; x = np.arange(len(BIN_LABELS))
            for col, Nl in zip(seq, ["500", "1000", "2000", "4000", "all"]):
                rs = [r for r in grid_rows if r["mol"] == mol and r["cell"] == "f32l1t2" and r["Nlab"] == Nl and "rcom_bins" in r.get(f"best_{s}", {})]
                if not rs:
                    continue
                v = np.array([[r[f"best_{s}"]["rcom_bins"][b]["F_MAE"] or np.nan for b in BIN_LABELS] for r in rs])
                ax.plot(x, np.nanmean(v, 0), marker="o", color=col, lw=1.2, ms=4, label=f"N={Nl}")
            ax.set_xticks(x, BIN_LABELS, fontsize=7); ax.set_yscale("log"); ax.grid(True, lw=0.5)
            ax.set_xlabel("dimer r_COM bin (Å)"); ax.set_ylabel("F MAE (kcal/mol/Å)"); ax.set_title(f"{mol.upper()}, 32/1/2", fontsize=9, loc="left")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False)
        fig.savefig(FIG / f"rcom_binned_vsN_f32l1t2_{s}.png", dpi=170); plt.close(fig)


def r1_table(rows):
    """Round-1 retrains vs July-only production, on the July MP2 test and the frozen liquid TEST."""
    items = [(r["id"], RUNS / r["id"]) for r in rows if r["prod"]] + [(rd.name, rd) for rd in r1rows]
    if not items:
        return []
    L = ["### Round-1 retrains vs July-only production (32/1/2, 600k steps, scratch)", "",
         "Liquid TEST (frozen RI-MP2 liquid triples): E_int and F_int MAE / max |err| (kcal/mol, kcal/mol/Å), all dimers and r_COM < 4.5 Å; "
         "July MP2 test: F MAE and E_int MAE. Ablation rows: 1 seed, equal QM cost (500 dimers + fragments).", "",
         "| run | train | liq E_int MAE | liq E_int max | <4.5 E_int MAE | <4.5 E_int max | liq F_int MAE | liq F_int max | <4.5 F_int MAE | E_int MAE / max (E_int<10) | E_int MAE wall (≥10; n) | liq dimer F MAE | July F MAE | July E_int MAE |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rd in sorted(items, key=lambda t: (t[0].split("_")[1] if t[0].startswith(("r1_", "prod_")) else t[0], t[0])):
        def lj(f):
            p = rd / f
            return json.load(open(p)) if p.exists() else None
        liq, mp = lj("eval_best_liquid.json"), lj("eval_best_mp2test.json")
        q = flat({"best_liquid": liq}, "best", "liquid") if liq and "bands" in liq else {}
        tr = re.search(r"_n(\w+?)_s\d", name).group(1)
        L.append(f"| {name} | {tr} | {fmt(q.get('E_int_MAE'))} | {fmt(q.get('E_int_max'), 2)} | {fmt(q.get('E_int_MAE_lt45'))} | {fmt(q.get('E_int_max_lt45'), 2)} | "
                 f"{fmt(q.get('F_int_MAE'))} | {fmt(q.get('F_int_max'), 2)} | {fmt(q.get('F_int_MAE_lt45'))} | {fmt(q.get('E_int_MAE_cap'))} / {fmt(q.get('E_int_max_cap'), 2)} | "
                 f"{fmt(q.get('E_int_MAE_wall'), 2)} ({q.get('n_wall')}) | {fmt(q.get('F_MAE'))} | "
                 f"{fmt(mp['all']['F_MAE']) if mp else '–'} | {fmt(mp.get('E_int', {}).get('MAE')) if mp else '–'} |")
    return L + [""]


def fmt(x, n=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def write_doc(rows, grid_rows, fits, lr_of, sets):
    L = ["<!-- AUTO:BEGIN (scripts/collect.py; do not edit by hand) -->", "",
         f"_Auto-generated {__import__('time').strftime('%Y-%m-%d %H:%M')}; {len(rows)} finished runs._", ""]
    # LR check
    lrc = [r for r in rows if r["Nlab"] == "all" and r["seed"] == 0 and not r["prod"] and r["steps"] == 300_000 and r["cell"] in ("f16l1t2", "f64l2t2", "f128l1t2")]
    if lrc:
        L += ["### LR mini-check (N = all, seed 0, 300k steps; best valid F MAE, kcal/mol/Å)", "", "| mol | cell | 2e-4 | 5e-4 | chosen |", "|---|---|---|---|---|"]
        d = defaultdict(dict)
        for r in lrc:
            d[(r["mol"], r["cell"])][r["lr"]] = r["valid_F"]
        for (mol, c), v in sorted(d.items()):
            L.append(f"| {mol} | {LABEL[c]} | {fmt(v.get('2e-4'))} | {fmt(v.get('5e-4'))} | {lr_of.get((mol, c), '')} |")
        L.append("")
    prod = [r for r in rows if r["prod"]]
    if prod:
        L += ["### Production candidates (32/1/2, N = all, 600k steps, scratch, PET-free)", "",
              "| run | best step | valid F | test E MAE | test F MAE | E_int MAE | liq-w F | liq-w E_int | final test F | ckpt |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(prod, key=lambda r: r["id"]):
            b, f = flat(r), flat(r, "final")
            L.append(f"| {r['id']} | {r['best_step']} | {fmt(r['valid_F'])} | {fmt(b.get('E_MAE'))} | {fmt(b.get('F_MAE'))} | {fmt(b.get('E_int_MAE'))} | "
                     f"{fmt(b.get('liq_F_MAE'))} | {fmt(b.get('liq_E_int_MAE'))} | {fmt(f.get('F_MAE'))} | `runs/{r['id']}/{r['id']}_best.json` |")
        L.append("")
    for s in sets:
        L += [f"### Grid, test set `{s}`: seed mean ± SD (best-valid EMA checkpoint; kcal/mol, kcal/mol/Å)", ""]
        for mol in ("aco", "dcm"):
            L += [f"**{mol.upper()}** — F MAE / E MAE / E_int MAE", "", "| cell | params | " + " | ".join(f"N={n}" for n in ["500", "1000", "2000", "4000", "all"]) + " | α(F) | α(E_int) |",
                  "|---" * 9 + "|"]
            for c in CELLS:
                cells = []
                for Nl in ["500", "1000", "2000", "4000", "all"]:
                    rs = [flat(r, "best", s) for r in grid_rows if r["mol"] == mol and r["cell"] == c and r["Nlab"] == Nl]
                    rs = [x for x in rs if x]
                    if not rs:
                        cells.append("–"); continue
                    def ms(k):
                        v = np.array([x[k] for x in rs if x.get(k) is not None])
                        return f"{v.mean():.3f}" + (f"±{v.std(ddof=1):.3f}" if len(v) > 1 else "")
                    cells.append(f"{ms('F_MAE')} / {ms('E_MAE')} / {ms('E_int_MAE')} ({len(rs)})")
                fF = fits.get(f"{s}|F_MAE|{mol}|{c}"); fI = fits.get(f"{s}|E_int_MAE|{mol}|{c}")
                al = lambda f: "–" if not f else (f"{f['alpha']:.2f}" + (f" [{f['alpha_ci95_boot'][0]:.2f}, {f['alpha_ci95_boot'][1]:.2f}]" if f.get("alpha_ci95_boot") else ""))
                L.append(f"| {LABEL[c]} | {PARAMS[mol][c]:,} | " + " | ".join(cells) + f" | {al(fF)} | {al(fI)} |")
            L.append("")
        L += [f"![error vs N](figs/error_vs_N_{s}.png)", "",
              f"![r_COM-binned, N=all](figs/rcom_binned_Nall_{s}.png)", "",
              f"![r_COM-binned vs N, 32/1/2](figs/rcom_binned_vsN_f32l1t2_{s}.png)", ""]
    L += r1_table(rows)
    conv = [r for r in rows if not r["prod"] and r["steps"] == 600_000]
    if conv:
        L += ["### Convergence check (2S = 600k vs S = 300k, seed 0; best valid F MAE)", "", "| mol | cell | N | 300k | 600k | change |", "|---|---|---|---|---|---|"]
        for r in conv:
            base = [x for x in rows if x["mol"] == r["mol"] and x["cell"] == r["cell"] and x["Nlab"] == r["Nlab"] and x["seed"] == 0 and x["steps"] == 300_000 and x["lr"] == r["lr"] and not x["prod"]]
            b = base[0]["valid_F"] if base else None
            L.append(f"| {r['mol']} | {LABEL[r['cell']]} | {r['Nlab']} | {fmt(b)} | {fmt(r['valid_F'])} | {('%+.1f%%' % (100 * (r['valid_F'] / b - 1))) if b else '–'} |")
        L.append("")
    L.append("<!-- AUTO:END -->")
    txt = DOC.read_text() if DOC.exists() else "# SCALING_RESULTS\n\n<!-- AUTO:BEGIN --><!-- AUTO:END -->\n"
    i, j = txt.find("<!-- AUTO:BEGIN"), txt.find("<!-- AUTO:END -->")
    txt = txt[:i] + "\n".join(L) + txt[j + len("<!-- AUTO:END -->"):] if i >= 0 and j >= 0 else txt + "\n" + "\n".join(L) + "\n"
    DOC.write_text(txt)


if __name__ == "__main__":
    main()
