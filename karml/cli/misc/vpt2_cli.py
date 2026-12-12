"""``karml vpt2``: VPT2 anharmonic frequencies for a molecule with a karml checkpoint (or PySCF).

argparse-only at import time; JAX / PySCF are imported inside :func:`main`.
"""

from __future__ import annotations

import argparse
import os


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="karml vpt2",
        description=(
            "Optimise a molecule, then compute harmonic and VPT2 anharmonic frequencies "
            "(DVPT2 and GVPT2), anharmonic constants x_ij, Fermi resonances and the VPT2 ZPE. "
            "ML checkpoints use exact float64 JAX derivatives; --pyscf uses finite differences of "
            "analytic Hessians (HF/DFT) or gradients (MP2)."
        ),
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="karml PhysNet checkpoint (portable JSON or Orbax dir)")
    src.add_argument("--pyscf", metavar="METHOD/BASIS", help="PySCF reference, e.g. hf/def2-svp, b3lyp/def2-svp, mp2/def2-tzvp")
    p.add_argument("--xyz", required=True, help="starting geometry (XYZ, Angstrom; first frame)")
    p.add_argument("--no-opt", action="store_true", help="skip the geometry optimisation")
    p.add_argument("--gtol", type=float, default=1e-8, help="target max |gradient| (Eh/bohr), default 1e-8")
    p.add_argument(
        "--force-field",
        choices=["fd_hessian_richardson", "autodiff", "fd_hessian", "fd_gradient"],
        default=None,
        help="cubic/quartic constants. ML default: fd_hessian_richardson (FD of exact float64 Hessians, Richardson-extrapolated, <1e-4 cm^-1 from exact autodiff); autodiff: exact, slower cold start",
    )
    p.add_argument("--fd-step", type=float, default=0.05, help="finite-difference step in reduced normal coordinates (0.05)")
    p.add_argument(
        "--precision",
        choices=["float64", "mixed", "float32"],
        default="float64",
        help="ML model evaluation precision (default float64; float32 is adequate only with --force-field autodiff)",
    )
    p.add_argument("--masses", choices=["isotope", "average"], default="isotope")
    p.add_argument("--exclude-below", type=float, default=1.0, help="treat modes below this (cm^-1) harmonically")
    p.add_argument("--exclude-modes", default="", help="comma-separated 1-based modes to treat harmonically (e.g. torsions)")
    p.add_argument("--no-fermi", action="store_true", help="plain VPT2 without resonance treatment")
    p.add_argument("--fermi-omega-thresh", type=float, default=200.0)
    p.add_argument("--fermi-k-thresh", type=float, default=1.0)
    p.add_argument("--json", help="write the full result (incl. force field) to this JSON file")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    import jax

    jax.config.update("jax_enable_x64", True)
    from ase.io import read

    from karml.vpt2 import run_vpt2
    from karml.vpt2.providers import KarmlCheckpointProvider, PySCFProvider

    atoms = read(args.xyz, index=0)
    z = atoms.get_atomic_numbers()
    if args.checkpoint:
        provider = KarmlCheckpointProvider(args.checkpoint, z, precision=args.precision)
    else:
        method, _, basis = args.pyscf.partition("/")
        provider = PySCFProvider(z, method, basis or "def2-svp")
    exclude = [int(k) - 1 for k in args.exclude_modes.split(",") if k.strip()]
    res = run_vpt2(
        provider,
        atomic_numbers=z,
        positions_angstrom=atoms.get_positions(),
        masses=args.masses,
        optimize=not args.no_opt,
        gtol=args.gtol,
        force_field=args.force_field,
        fd_step=args.fd_step,
        exclude_below=args.exclude_below,
        exclude_modes=exclude,
        fermi=not args.no_fermi,
        fermi_omega_thresh=args.fermi_omega_thresh,
        fermi_k_thresh=args.fermi_k_thresh,
        keep_force_field=bool(args.json),
    )
    print(res.table())
    if args.json:
        res.to_json(args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
