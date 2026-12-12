"""Rigid dimer poses of one monomer geometry, written for labelling.

karml has no command that builds dimer configurations of a new residue without a model or a
trajectory (see the documentation page). This script is the minimal stand-in: molecule B is a
randomly rotated copy of molecule A, placed along a random direction so that the closest
A...B atom pair is at a distance drawn uniformly from --contact LO HI.

    python make_dimers.py lsd_min.xyz --n 200 --seed 0 --out dimers
    python make_dimers.py lsd_min.xyz --n 200 --out dimers --orca \
        --orca-keywords '! PBE0 D3BJ def2-SVP RI-JK def2/JK TightSCF EnGrad'

Writes <out>/dimers.npz in the karml training layout (R, Z, N; E and F are NaN until
labelled; row 0 is the monomer, the rest are dimers) plus d_min, r_com and kind, and with
--orca one input per row in <out>/orca/geom_<row>.inp.

The monomers are rigid copies of the input geometry: every row has the same intramolecular
geometry, so this set alone teaches the model nothing about bonds, angles or torsions.
Add distorted monomers (normal-mode or MD samples) and dimers built from them.
"""
import argparse
from pathlib import Path

import numpy as np

from karml.generate.sample.label_io import DEFAULT_ORCA_KEYWORDS, write_label_npz, write_orca_inputs

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998, 16: 32.06, 17: 35.45}
NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}


def read_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2 + n]]
    return np.array([NUMBER[r[0]] for r in rows]), np.array([[float(v) for v in r[1:4]] for r in rows])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def closest(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(a[:, None] - b[None], axis=2)))


def place(a: np.ndarray, b: np.ndarray, u: np.ndarray, target: float) -> tuple[np.ndarray, float]:
    """Shift b along unit vector u until the closest a...b distance equals target (bisection)."""
    lo, hi = 0.0, 2.0 * (np.ptp(a, axis=0).max() + np.ptp(b, axis=0).max()) + target
    # far along u the closest distance grows monotonically; start from the outermost crossing
    s = np.linspace(lo, hi, 400)
    d = np.array([closest(a, b + t * u) for t in s])
    k = np.max(np.nonzero(d < target)[0]) if np.any(d < target) else 0
    lo, hi = s[k], s[min(k + 1, len(s) - 1)]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if closest(a, b + mid * u) < target:
            lo = mid
        else:
            hi = mid
    return b + hi * u, hi


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("monomer", type=Path, help="monomer geometry (.xyz, Angstrom)")
    p.add_argument("--n", type=int, default=200, help="number of dimer poses")
    p.add_argument("--contact", type=float, nargs=2, default=(1.8, 5.0), metavar=("LO", "HI"),
                   help="range of the closest intermolecular atom-atom distance (Angstrom)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("dimers"))
    p.add_argument("--orca", action="store_true", help="also write ORCA inputs")
    p.add_argument("--orca-keywords", default=DEFAULT_ORCA_KEYWORDS)
    p.add_argument("--orca-nprocs", type=int, default=4)
    p.add_argument("--orca-maxcore", type=int, default=3000)
    args = p.parse_args()

    z, x = read_xyz(args.monomer)
    m = np.array([MASS[int(k)] for k in z])
    a = x - (m[:, None] * x).sum(0) / m.sum()  # centre of mass at the origin
    rng = np.random.default_rng(args.seed)
    r_list, z_list, d_min, r_com, kind = [a], [z], [np.nan], [np.nan], [0]
    for _ in range(args.n):
        b = a @ random_rotation(rng).T
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        target = rng.uniform(*args.contact)
        b, shift = place(a, b, u, target)
        r_list.append(np.vstack([a, b]))
        z_list.append(np.concatenate([z, z]))
        d_min.append(closest(a, b))
        r_com.append(shift)
        kind.append(1)

    args.out.mkdir(parents=True, exist_ok=True)
    npz = write_label_npz(args.out / "dimers.npz", r_list, z_list, pad=2 * len(z),
                          d_min=d_min, r_com=r_com, kind=np.array(kind, dtype=np.int32))
    print(f"wrote {npz}: 1 monomer + {args.n} dimers, pad {2 * len(z)}, "
          f"closest contact {np.nanmin(d_min):.2f}-{np.nanmax(d_min):.2f} A, "
          f"COM distance {np.nanmin(r_com):.1f}-{np.nanmax(r_com):.1f} A")
    if args.orca:
        d = np.load(npz)
        paths = write_orca_inputs(args.out / "orca", d["R"], d["Z"], d["N"], stem="geom",
                                  keywords=args.orca_keywords, nprocs=args.orca_nprocs,
                                  maxcore=args.orca_maxcore)
        print(f"wrote {len(paths)} ORCA inputs to {args.out / 'orca'} (charge 0, multiplicity 1)")


if __name__ == "__main__":
    main()
