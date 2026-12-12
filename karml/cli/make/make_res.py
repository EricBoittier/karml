"""
Sets up a residue for an MD simulation.

Note: The final energy.show() call can segfault in CHARMM's bond routines (e.g.
__eintern_fast_MOD_ebondfs) when run under SLURM, on some cluster nodes, or with
certain MPI/threading. Residue and coordinates are already written before that call.
To avoid the segfault: use --skip-energy-show, or set SKIP_CHARMM_ENERGY_SHOW=1
(or "yes"/"true"). When SLURM_JOB_ID is set, energy.show() is skipped by default
unless RUN_CHARMM_ENERGY_SHOW=1 is set.
"""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a CGENFF residue (PDB, PSF, topology) via PyCHARMM, or with --smiles make a new "
            "residue for a molecule CGenFF does not have: atom types, charges and missing bonded "
            "parameters are assigned by analogy to CGenFF (not output of the CGenFF program)."
        ),
        epilog=(
            "Examples:\n"
            "  karml make-res --list-residues\n"
            "  karml make-res --list-residues --no-pager | grep -i acetone\n"
            "  karml make-res --res ACO\n"
            "  karml make-res --smiles 'CC(=O)Nc1ccc(O)cc1' --name PARA --out para\n"
            "  karml make-res --smiles 'CC(=O)Nc1ccc(O)cc1' --name PARA --out para --build"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--res",
        type=str,
        help="CGENFF residue name (RESI in top_all36_cgenff.rtf), e.g. ACO, CYBZ, TIP3.",
    )
    custom = parser.add_argument_group("new residue from SMILES (by analogy to CGenFF)")
    custom.add_argument(
        "--smiles",
        type=str,
        help="SMILES of one molecule (quote it). Needs RDKit; needs --name.",
    )
    custom.add_argument(
        "--name",
        type=str,
        help="Name of the new residue: 1-4 upper-case letters or digits (LSD, MOL1), not a name CGenFF already has.",
    )
    custom.add_argument(
        "--out",
        type=str,
        help=(
            "Directory for <name>.rtf, .prm, .str, .pdb, .xyz and report.json "
            "(default: the residue name in lower case)."
        ),
    )
    custom.add_argument(
        "--build",
        action="store_true",
        help="Also build and minimise the residue through PyCHARMM: writes <name>.psf and <name>_min.pdb.",
    )
    parser.add_argument(
        "--list-residues",
        action="store_true",
        help="List valid CGENFF residue names and descriptions (opens less on a TTY).",
    )
    parser.add_argument(
        "--no-pager",
        action="store_true",
        help="With --list-residues, print the table to stdout instead of piping to less.",
    )
    parser.add_argument(
        "--skip-energy-show",
        dest="skip_energy_show",
        action="store_true",
        help="Skip the final CHARMM energy.show() (avoids segfault on some clusters/SLURM).",
    )
    return parser


def parse_args():
    return build_parser().parse_args()


def validate_args(args: argparse.Namespace) -> None:
    parser = build_parser()
    smiles = getattr(args, "smiles", None)
    only_smiles = [flag for flag in ("name", "out", "build") if getattr(args, flag, None)]
    if getattr(args, "list_residues", False):
        if smiles or getattr(args, "res", None):
            parser.error("--list-residues takes neither --res nor --smiles")
        return
    if smiles and getattr(args, "res", None):
        parser.error("give --res (a CGenFF residue) or --smiles (a new residue), not both")
    if smiles:
        if not getattr(args, "name", None):
            parser.error("--smiles needs --name (the name of the new residue)")
        return
    if only_smiles:
        parser.error("--" + ", --".join(only_smiles) + ": only with --smiles")
    if not getattr(args, "res", None):
        parser.error("one of --res, --smiles or --list-residues is required")


def smiles_loop(args: argparse.Namespace) -> int:
    """``make-res --smiles``: write the residue files; with ``--build`` also run CHARMM. Returns the exit code."""
    import sys
    from pathlib import Path

    from karml.interfaces import cgenff_analogy as analogy

    try:
        residue = analogy.build_custom_residue(args.smiles, args.name)
    except ImportError as exc:  # RDKit is missing
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except analogy.CustomResidueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out or residue.name.lower())
    files = analogy.write_custom_residue(residue, out)
    counts = residue.counts
    copied = sum(len(rows) for rows in residue.parameter_lines.values())
    print(f"Residue {residue.name}: {residue.formula}, {counts['atoms']} atoms, charge {residue.total_charge:+.2f}")
    print(
        f"  {counts['bonds']} bonds, {counts['angles']} angles, {counts['dihedrals']} dihedrals, "
        f"{counts['impropers']} impropers"
    )
    print(
        f"  parameters missing from CGenFF and copied by analogy: {len(residue.missing)} terms "
        f"({copied} lines), highest penalty {residue.highest_penalty}"
    )
    for warning in residue.warnings:
        print(f"  warning: {warning}")
    print(f"  {analogy.NOT_CGENFF_NOTE}")
    print("Wrote: " + ", ".join(str(path) for path in files.values()))
    if args.build:
        try:
            from karml.interfaces.pycharmmInterface.custom_residue_build import build_in_charmm

            built = build_in_charmm(
                residue, out, files["rtf"], files["prm"], skip_energy_show=getattr(args, "skip_energy_show", False)
            )
        except ModuleNotFoundError as exc:
            if "charmm" not in str(exc).lower():
                raise
            print("Error: --build needs PyCHARMM/CHARMM; the residue files above are written.", file=sys.stderr)
            return 1
        start = "" if built["e_start"] is None else f"energy {built['e_start']:.3f} kcal/mol at the start geometry, "
        print(f"CHARMM: {built['n_atoms']} atoms, {start}{built['e_min']:.3f} kcal/mol after minimisation")
        print(f"Wrote: {built['psf']}, {built['pdb']}")
    print("To use the residue (make-res --res, make-box, md-system):")
    print(f"  export KARML_CGENFF_EXTRA_RTF={files['rtf'].resolve()}")
    if copied:
        print(f"  export KARML_CGENFF_EXTRA_PRM={files['prm'].resolve()}")
    return 0


def main_loop(args):
    from karml.interfaces.pycharmmInterface import setupRes
    from karml.interfaces.pycharmmInterface.utils import set_up_directories

    set_up_directories()  # ensure pdb/, psf/, xyz/, res/, dcd/ exist before CHARMM
    from karml.interfaces.pycharmmInterface.import_pycharmm import (
        reset_block,
        reset_block_no_internal,
    )

    skip_energy_show = getattr(args, "skip_energy_show", False)
    atoms = setupRes.main(args.res, skip_energy_show=skip_energy_show, max_attempts=2)
    reset_block()
    reset_block_no_internal()
    reset_block()

    # ensure xyz files exist for downstream use
    import ase.io
    resid = args.res.upper()
    ase.io.write("xyz/initial.xyz", atoms)
    ase.io.write(f"xyz/{resid.lower()}.xyz", atoms)

    return atoms


def main():
    args = parse_args()
    validate_args(args)
    print(args)
    atoms = main_loop(args)
    return atoms


if __name__ == "__main__":
    main()
