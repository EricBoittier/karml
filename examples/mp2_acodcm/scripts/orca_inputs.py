"""Render ORCA RI-MP2/def2-TZVP EnGrad inputs for rows of an npz (R in Angstrom, Z, N): one <name>_<row>.inp each.

The level is that of the July labels and of the 2 Dec relabelling (bit-identical on a 20-structure check):
  ! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad ; %scf MaxIter 300 ConvForced true ; frozen core
  (ORCA default), charge 0, multiplicity 1, no counterpoise.
  python orca_inputs.py <geoms.npz> <out_dir> [--rows 0 1 2] [--nprocs 4] [--maxcore 3000]
Units when collecting: E_total[eV] = E_h * 27.211386 ; F[eV/A] = -gradient[E_h/bohr] * 27.211386 / 0.529177.
"""
import argparse
from pathlib import Path

import numpy as np

KEYWORDS = "! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad"
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 17: "Cl"}
INP = """{kw}

%pal
  nprocs {np}
end

%maxcore {maxcore}

%scf
  MaxIter 300
  ConvForced true
end

* xyz 0 1
{xyz}
*
"""


def render(R, Z, n, nprocs=4, maxcore=3000):
    xyz = "\n".join(f"  {SYM[int(z)]:2s} {x:14.8f} {y:14.8f} {w:14.8f}" for z, (x, y, w) in zip(Z[:n], R[:n]))
    return INP.format(kw=KEYWORDS, np=nprocs, maxcore=maxcore, xyz=xyz)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out")
    ap.add_argument("--rows", type=int, nargs="*", default=None)
    ap.add_argument("--nprocs", type=int, default=4); ap.add_argument("--maxcore", type=int, default=3000)
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = a.rows if a.rows is not None else range(len(d["N"]))
    for i in rows:
        p = out / f"{Path(a.npz).stem}_{i:06d}.inp"
        p.write_text(render(d["R"][i], d["Z"][i], int(d["N"][i]), a.nprocs, a.maxcore))
    print(f"wrote {len(list(rows))} inputs to {out}")
