"""Fill E and F of a geometry npz from ORCA .engrad files and write a karml training npz.

    python collect_orca.py dimers/dimers.npz dimers/orca --e-ref-hartree -1014.812969347754 \
        --atoms-per-monomer 49 --out lsd_labelled.npz

Row i of the npz is read from <orca-dir>/<stem>_<i:06d>.engrad (the name ORCA gives the
gradient file of <stem>_<i:06d>.inp, as written by make_dimers.py and by
karml.generate.sample.label_io.write_orca_inputs).

Units. ORCA: Hartree and Hartree/Bohr, gradient. Output: eV and eV/Angstrom, force = -gradient.
Energy zero. E = E_total - n_mol * E_ref, with n_mol = N / atoms-per-monomer and E_ref the
total energy of the relaxed monomer at the same level of theory (the convention of
docs/tutorials/mp2-acetone-dcm.md, section 2.3). E_total is kept as its own key.

Rows without a complete .engrad stop the script unless --allow-missing is given; with it
they are dropped and counted in the printed summary.
"""
import argparse
from pathlib import Path

import numpy as np

from karml.data.units import HARTREE_BOHR_TO_EV_ANGSTROM, HARTREE_TO_EV


def read_engrad(path: Path) -> tuple[float, np.ndarray]:
    """(energy in Hartree, gradient (n, 3) in Hartree/Bohr) from an ORCA .engrad file."""
    blocks, cur = [], None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("#"):
            cur = None
            continue
        if not s:
            continue
        if cur is None:
            cur = []
            blocks.append(cur)
        cur.append(s)
    n = int(blocks[0][0])
    energy = float(blocks[1][0])
    grad = np.array([float(v) for v in blocks[2]])
    if grad.size != 3 * n:
        raise ValueError(f"{path}: {grad.size} gradient components for {n} atoms")
    return energy, grad.reshape(n, 3)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", type=Path, help="geometries: R, Z, N (E and F are overwritten)")
    p.add_argument("orca_dir", type=Path)
    p.add_argument("--stem", default="geom")
    p.add_argument("--e-ref-hartree", type=float, required=True,
                   help="total energy of the relaxed monomer at the labelling level")
    p.add_argument("--atoms-per-monomer", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args()

    d = dict(np.load(args.npz))
    n_rows = len(d["N"])
    e_total = np.full(n_rows, np.nan)
    forces = np.zeros_like(d["R"], dtype=float)
    missing = []
    for i in range(n_rows):
        f = args.orca_dir / f"{args.stem}_{i:06d}.engrad"
        n = int(d["N"][i])
        try:
            e, g = read_engrad(f)
        except (OSError, ValueError, IndexError) as exc:
            missing.append((i, str(exc)))
            continue
        if len(g) != n:
            missing.append((i, f"{f}: {len(g)} atoms, npz row has {n}"))
            continue
        e_total[i] = e * HARTREE_TO_EV
        forces[i, :n] = -g * HARTREE_BOHR_TO_EV_ANGSTROM
    if missing and not args.allow_missing:
        for i, why in missing[:10]:
            print(f"row {i}: {why}")
        raise SystemExit(f"{len(missing)} of {n_rows} rows have no usable .engrad (use --allow-missing to drop them)")

    keep = ~np.isnan(e_total)
    n_mol = d["N"] // args.atoms_per_monomer
    if np.any(n_mol * args.atoms_per_monomer != d["N"]):
        raise SystemExit("N is not a multiple of --atoms-per-monomer in every row")
    d["E_total"] = e_total
    d["E"] = e_total - n_mol * args.e_ref_hartree * HARTREE_TO_EV
    d["F"] = forces
    d["kind"] = (n_mol - 1).astype(np.int32)
    out = {k: (v[keep] if len(v) == n_rows else v) for k, v in d.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    e = out["E"]
    print(f"wrote {args.out}: {keep.sum()} of {n_rows} rows ({len(missing)} dropped); "
          f"E {e.min():.4f} to {e.max():.4f} eV relative to n_mol x E_ref; "
          f"max |F| {np.abs(out['F']).max():.3f} eV/A")


if __name__ == "__main__":
    main()
