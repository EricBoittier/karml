"""VPT2 anharmonic frequencies with karml.vpt2.

1. An analytic water-like model (no checkpoint needed): exact JAX derivatives vs
   finite differences of exact Hessians.
2. Optionally a karml PhysNet checkpoint on a molecule:

   python run_vpt2_example.py --checkpoint path/to/model_best.json --xyz molecule.xyz \
       [--exclude-modes 1,2] [--json out.json]

   For acetone, pass --exclude-modes 1,2 to treat the near-free methyl torsions harmonically.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from karml.vpt2 import run_vpt2
from karml.vpt2.providers import JaxEnergyProvider, KarmlCheckpointProvider


def toy_water():
    """Two Morse O-H bonds + harmonic-cosine bend + bond-bond coupling (Hartree, bohr)."""

    def energy(x):
        o, h1, h2 = x[0:3], x[3:6], x[6:9]
        r1, r2 = jnp.linalg.norm(h1 - o), jnp.linalg.norm(h2 - o)
        c = jnp.dot(h1 - o, h2 - o) / (r1 * r2)
        morse = lambda r: 0.20 * (1.0 - jnp.exp(-1.2 * (r - 1.81))) ** 2
        return morse(r1) + morse(r2) + 0.08 * (c - np.cos(np.deg2rad(104.5))) ** 2 + 0.01 * (r1 - 1.81) * (r2 - 1.81)

    return JaxEnergyProvider([8, 1, 1], energy, label="toy-water")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--xyz")
    ap.add_argument("--exclude-modes", default="")
    ap.add_argument("--json")
    a = ap.parse_args()

    geom = dict(atomic_numbers=[8, 1, 1], positions_angstrom=[[0, 0, 0.07], [0, 0.76, -0.47], [0, -0.76, -0.47]])
    p = toy_water()
    exact = run_vpt2(p, force_field="autodiff", **geom)
    fd = run_vpt2(p, force_field="fd_hessian", fd_step=0.05, **geom)
    print(exact.table())
    print("max |nu(autodiff) - nu(FD of Hessians, step 0.05)| =", np.abs(np.subtract(exact.nu, fd.nu)).max(), "cm^-1")

    if a.checkpoint and a.xyz:
        from ase.io import read

        atoms = read(a.xyz, index=0)
        prov = KarmlCheckpointProvider(a.checkpoint, atoms.get_atomic_numbers())
        ex = [int(k) - 1 for k in a.exclude_modes.split(",") if k.strip()]
        res = run_vpt2(prov, atomic_numbers=atoms.get_atomic_numbers(), positions_angstrom=atoms.get_positions(), exclude_modes=ex)
        print(res.table())
        print("timings (s):", {k: round(v, 2) for k, v in res.timings.items()})
        if a.json:
            res.to_json(a.json)


if __name__ == "__main__":
    main()
