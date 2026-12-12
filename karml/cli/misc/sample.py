"""``karml sample``: hole-finding samplers for active learning.

  karml sample bond-scan   rigid/relaxed bond, bend, stretch x bend and contact scans + defect report
  karml sample pimd-beads  ring-polymer bead sampling (built-in RPMD or i-PI beads) -> scored, FPS-selected

The parser is argparse-only; JAX and the samplers are imported inside the handlers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from karml.generate.sample.label_io import DEFAULT_ORCA_KEYWORDS


def _ckpt(spec: str) -> tuple[str, str]:
    """``name=path`` or ``path`` (name = stem)."""
    if "=" in spec and not Path(spec).exists():
        name, path = spec.split("=", 1)
        return name, path
    p = Path(spec)
    stem = p.stem[:-5] if p.stem.endswith("_best") else p.stem
    return stem, spec


def _add_geometry(p: argparse.ArgumentParser) -> None:
    p.add_argument("--geometry", required=True, type=Path,
                   help="start geometry: .xyz/.extxyz/any ASE format, or .npz with R/Z (+N)")
    p.add_argument("--index", type=int, default=0, help="frame/row of --geometry (default 0)")


def _add_orca(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("labelling")
    g.add_argument("--pad", type=int, default=None, help="pad npz rows to this many atoms (training pad)")
    g.add_argument("--orca", action="store_true", help="also write ORCA inputs for the selected/flagged geometries")
    g.add_argument("--orca-keywords", default=DEFAULT_ORCA_KEYWORDS, help="ORCA simple-input line")
    g.add_argument("--orca-nprocs", type=int, default=4)
    g.add_argument("--orca-maxcore", type=int, default=3000)
    g.add_argument("--orca-gpu", action="store_true",
                   help="add '%%method UseGPU true end' (ORCA 7). Needs an RI-JK level with a JK fitting basis in "
                        "--orca-keywords, e.g. '! RI-MP2 def2-TZVP def2-TZVP/C def2/JK RI-JK TightSCF EnGrad'; "
                        "RI-JK is a different level from the default RIJCOSX, so do not mix their labels")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="karml sample", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="tool", required=True)

    b = sub.add_parser("bond-scan", help="scan every bond/bend/contact and flag holes (false wells, turnovers)",
                       description="Rigid (and optionally relaxed) scans of every symmetry-unique bond, bend, X-H "
                                   "stretch x bend grid and dimer contact; evaluates checkpoints in float64 and "
                                   "flags false wells, energies below the minimum and non-monotonic walls.")
    _add_geometry(b)
    b.add_argument("--checkpoint", action="append", default=[], metavar="[NAME=]PATH",
                   help="karml PhysNet checkpoint (portable JSON or Orbax); repeat for several models")
    b.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    b.add_argument("--relax-reference", action="store_true",
                   help="relax --geometry with the first checkpoint before building the scans")
    b.add_argument("--relaxed", action="store_true", help="also run relaxed bond scans (per checkpoint)")
    b.add_argument("--xh-range", type=float, nargs=2, default=(0.7, 2.5), metavar=("LO", "HI"),
                   help="X-H scan range as multiples of r_eq (default 0.7 2.5)")
    b.add_argument("--heavy-range", type=float, nargs=2, default=(0.75, 2.0), metavar=("LO", "HI"))
    b.add_argument("--dr", type=float, default=0.02, help="bond scan step (A)")
    b.add_argument("--mode", choices=["auto", "terminal", "symmetric"], default="auto",
                   help="move the terminal fragment, or split both fragments symmetrically (auto: terminal for "
                        "X-H and single-atom ends)")
    b.add_argument("--no-angles", action="store_true")
    b.add_argument("--no-grids", action="store_true")
    b.add_argument("--no-contacts", action="store_true")
    b.add_argument("--no-dedupe", action="store_true", help="scan every bond, not one per symmetry class")
    b.add_argument("--symmetry-tol", type=float, default=0.02, help="A, for geometric equivalence")
    b.add_argument("--train-npz", action="append", default=[], help="training npz: report per-pair bond ranges")
    b.add_argument("--etol", type=float, default=0.005, help="eV; smallest energy drop counted as a well")
    b.add_argument("--ftol", type=float, default=0.05, help="eV/A (eV/deg for bends); wrong-sign derivative")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--plot", action="store_true", help="write scan_bonds.png / scan_angles.png")
    _add_orca(b)

    q = sub.add_parser("pimd-beads", help="ring-polymer bead sampling as an active-learning probe",
                       description="Run gas-phase PIMD (built-in JAX RPMD, PILE-L) or read i-PI bead files, score "
                                   "bead configurations by committee force disagreement, bond lengths beyond the "
                                   "training range and X-H bonds past scan-detected barriers, and pick a diverse "
                                   "subset by FPS for labelling.")
    _add_geometry(q)
    q.add_argument("--checkpoint", required=False, metavar="PATH", help="driver model for the built-in integrator")
    q.add_argument("--committee", action="append", default=[], metavar="[NAME=]PATH",
                   help="committee checkpoints for sigma_F scoring (repeat)")
    q.add_argument("--ipi-beads", nargs="+", default=None, metavar="XYZ",
                   help="score i-PI per-bead xyz files instead of running the built-in integrator")
    q.add_argument("--beads", type=int, default=16, help="P (1 = classical Langevin MD)")
    q.add_argument("--temperature", type=float, default=300.0)
    q.add_argument("--dt", type=float, default=0.25, help="fs")
    q.add_argument("--steps", type=int, default=40000)
    q.add_argument("--stride", type=int, default=20)
    q.add_argument("--replicas", type=int, default=1)
    q.add_argument("--equil-steps", type=int, default=0)
    q.add_argument("--tau-centroid", type=float, default=100.0, help="fs")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--isotope", action="append", default=[], metavar="Z=MASS",
                   help="override a mass, e.g. 1=2.014101778 for deuterium")
    q.add_argument("--train-npz", action="append", default=[], help="training npz: bond ranges + FPS seed")
    q.add_argument("--scan-report", type=Path, default=None,
                   help="bond-scan report.json: X-H bonds past the smallest false-well barrier count as in_hole")
    q.add_argument("--sigma-threshold", type=float, default=None, help="eV/A; committee sigma_F for selection")
    q.add_argument("--n-select", type=int, default=50)
    q.add_argument("--max-candidates", type=int, default=20000, help="subsample bead configs before scoring")
    q.add_argument("--out", type=Path, required=True)
    _add_orca(q)
    return parser


# --------------------------------------------------------------------------- helpers


def _read_geometry(path: Path, index: int):
    import numpy as np

    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=True)
        R, Z = np.asarray(d["R"]), np.asarray(d["Z"])
        if R.ndim == 3:
            n = int(d["N"][index]) if "N" in d.files else R.shape[1]
            R, Z = R[index, :n], Z[index, :n]
        return np.asarray(Z, int), np.asarray(R, float)
    from ase.io import read

    atoms = read(str(path), index=index)
    return atoms.get_atomic_numbers(), atoms.get_positions()


def _load_models(specs, Z, dtype="float64"):
    from karml.generate.sample.model_energy import load_physnet_energy

    out = {}
    for s in specs:
        name, path = _ckpt(s)
        out[name] = load_physnet_energy(path, Z, dtype=dtype, name=name)
    return out


def _bond_scan(args) -> int:
    from karml.generate.sample import bond_scans as bs

    Z, R = _read_geometry(args.geometry, args.index)
    models = _load_models(args.checkpoint, Z, args.dtype)
    if args.relax_reference:
        if not models:
            raise SystemExit("--relax-reference needs --checkpoint")
        R, ok = bs.relax(Z, R, next(iter(models.values())))
        print(f"reference relaxed with {next(iter(models))} (converged={ok})")
    cfg = bs.ScanConfig(xh_range=tuple(args.xh_range), heavy_range=tuple(args.heavy_range), dr=args.dr,
                        bond_mode=args.mode, angles=not args.no_angles, grids=not args.no_grids,
                        contacts=not args.no_contacts, dedupe=not args.no_dedupe, symmetry_tol=args.symmetry_tol)
    scans = bs.build_scans(Z, R, cfg)
    mono = bs.fragments(bs.bond_graph(Z, R), len(Z))[0]
    ranges = bs.training_bond_ranges(args.train_npz, reference=(Z[mono], R[mono])) if args.train_npz else None
    print(f"{len(scans)} scans ({sum(len(s.q) for s in scans)} points), {len(models)} model(s)")
    if not models:
        args.out.mkdir(parents=True, exist_ok=True)
        rep = {"Z": Z.tolist(), "R_ref": R.tolist(), "models": [], "scans": [dict(s.meta(), q=s.q.tolist(), results={})
                                                                            for s in scans], "summary": []}
        files = bs.write_scan_outputs(rep, scans, args.out, pad=args.pad)
        print(json.dumps(files, indent=1))
        return 0
    rep = bs.run_scans(Z, R, scans, models, etol=args.etol, ftol=args.ftol, relaxed=args.relaxed,
                       train_ranges=ranges)
    files = bs.write_scan_outputs(rep, scans, args.out, pad=args.pad, orca=args.orca,
                                  orca_keywords=args.orca_keywords, orca_nprocs=args.orca_nprocs,
                                  orca_maxcore=args.orca_maxcore, orca_gpu=args.orca_gpu)
    if args.plot:
        bs.plot_scans(rep, args.out / "scan_bonds.png", kinds=("bond", "contact"))
        if not args.no_angles:
            bs.plot_scans(rep, args.out / "scan_angles.png", kinds=("angle",), ylim=(-0.2, 2.0))
    for row in rep["summary"]:
        print(json.dumps(row))
    print(json.dumps(files, indent=1))
    return 0


def hole_thresholds_from_report(report: dict) -> dict:
    """{(i, j): smallest false-well barrier location over models} for every equivalent bond (sorted pair)."""
    th = {}
    for s in report.get("scans", []):
        if s.get("kind") != "bond":
            continue
        qs = [r["defects"]["outer"]["barrier_q"] for r in s["results"].values()
              if r["defects"].get("outer", {}).get("false_well")]
        if not qs:
            continue
        for eq in s["equivalents"]:
            th[tuple(sorted(eq))] = float(min(qs))
    return th


def _pimd_beads(args) -> int:
    import numpy as np

    from karml.generate.sample import bond_scans as bs
    from karml.generate.sample import pimd_beads as pb

    Z, R = _read_geometry(args.geometry, args.index)
    bonds = [(i, j) for i, j, _ in bs.detect_bonds(Z, R)]
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"bonds": bonds}
    if args.ipi_beads:
        X, Zi = pb.read_ipi_beads(args.ipi_beads)
        if not np.array_equal(Zi, Z):
            raise SystemExit("i-PI atoms do not match --geometry")
        X = X[:, None]  # (F, 1 replica, P, N, 3)
        time_fs = np.arange(len(X), dtype=float)
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint (driver) is required without --ipi-beads")
        iso = {int(k): float(v) for k, v in (s.split("=") for s in args.isotope)}
        driver = _load_models([args.checkpoint], Z)
        drv = next(iter(driver.values()))
        cfg = pb.PIMDConfig(n_beads=args.beads, temperature=args.temperature, dt=args.dt, n_steps=args.steps,
                            stride=args.stride, n_replicas=args.replicas, tau_centroid=args.tau_centroid,
                            seed=args.seed, equil_steps=args.equil_steps)
        res = pb.run_pimd(drv.jax_fn, R, pb.masses_for(Z, iso), cfg)
        X, time_fs = res.frames, res.time_fs
        meta.update(wall_s=res.wall_s, n_force_evals=res.n_force_evals, kcv_mean=float(res.kcv.mean()),
                    T_kin=float(res.kprim_temp.mean()))
        np.savez(args.out / "trajectory.npz", frames=X, time_fs=time_fs, kcv=res.kcv, epot=res.epot, Z=Z,
                 masses=res.masses)
    mono = bs.fragments(bs.bond_graph(Z, R), len(Z))[0]
    ranges = bs.training_bond_ranges(args.train_npz, reference=(Z[mono], R[mono])) if args.train_npz else None
    holes = hole_thresholds_from_report(json.loads(args.scan_report.read_text())) if args.scan_report else None
    flat = np.asarray(X, float).reshape(-1, len(Z), 3)
    rng = np.random.default_rng(args.seed)
    take = np.sort(rng.choice(len(flat), size=min(len(flat), args.max_candidates), replace=False))
    committee = list(_load_models(args.committee, Z).values()) if args.committee else None
    sc = pb.score_configurations(flat[take], Z, bonds, train_ranges=ranges, hole_thresholds=holes,
                                 committee=committee)
    seed_X = None
    if args.train_npz:
        d = np.load(args.train_npz[0], allow_pickle=True)
        m = np.asarray(d["N"]) == len(Z)
        seed_X = np.asarray(d["R"])[m][:, : len(Z)]
        if "Z" in d.files and len(seed_X) and not np.array_equal(np.asarray(d["Z"])[m][0, : len(Z)], Z):
            seed_X = None  # different atom order: FPS without the training seed
    idx = pb.select_for_labelling(flat[take], sc, args.n_select, sigma_threshold=args.sigma_threshold, seed_X=seed_X,
                                  seed=args.seed, Z=Z)
    sel = pb.write_selection(args.out, flat[take], Z, idx, sc, pad=args.pad, orca=args.orca,
                             keywords=args.orca_keywords, nprocs=args.orca_nprocs, maxcore=args.orca_maxcore,
                             gpu=args.orca_gpu)
    summary = {"n_configs": int(len(flat)), "n_scored": int(len(take)), **meta, "selection": sel}
    if "excess" in sc:
        summary["frac_beyond_train"] = float((sc["excess"] > 0).mean())
    if "in_hole" in sc:
        summary["frac_in_hole"] = float(sc["in_hole"].mean())
    if "sigma_F" in sc:
        summary["sigma_F_median"] = float(np.median(sc["sigma_F"]))
        summary["sigma_F_p95"] = float(np.percentile(sc["sigma_F"], 95))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tool == "bond-scan":
        return _bond_scan(args)
    if args.tool == "pimd-beads":
        return _pimd_beads(args)
    raise SystemExit(f"unknown tool {args.tool}")


if __name__ == "__main__":
    raise SystemExit(main())
