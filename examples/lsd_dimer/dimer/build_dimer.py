"""Stacked antiparallel LSD dimer: build, minimise with CGenFF in CHARMM, report the CGenFF interaction energy."""
import sys
import numpy as np
import pandas as pd
import pycharmm
import pycharmm.settings
import pycharmm.read as read
import pycharmm.write as write
import pycharmm.generate as gen
import pycharmm.energy as energy
import pycharmm.minimize as minimize
import pycharmm.coor as coor

top, par, out = sys.argv[1:4]
rows = [l.split() for l in open(f"{out}/lsd_min.xyz").read().splitlines()[2:]]
sym = [r[0] for r in rows]
X = np.array([[float(v) for v in r[1:]] for r in rows])
names = [l.split()[2] for l in open(f"{out}/lsd_min.pdb") if l.startswith(("ATOM", "HETATM"))]
ring = [names.index(n) for n in ("C10", "C11", "C12", "C13", "C14", "C15", "C16", "C17", "N3")]   # indole
c = X[ring].mean(0)
normal = np.linalg.svd(X[ring] - c)[2][2]
# second molecule: rotate 180 deg about the ring normal through the ring centre, shift 3.7 A along the normal
Y = c + (2 * np.outer((X - c) @ normal, normal) - (X - c)) + 3.7 * normal
# keep it on the less crowded face: choose the side with the larger minimum distance
alt = c + (2 * np.outer((X - c) @ normal, normal) - (X - c)) - 3.7 * normal
dmin = lambda Z: np.min(np.linalg.norm(X[:, None] - Z[None], axis=2))
Y = Y if dmin(Y) >= dmin(alt) else alt
print("DIMER start: closest contact %.2f A" % dmin(Y))

read.rtf(top)
pycharmm.settings.set_bomb_level(-2)
read.prm(par, flex=True)
read.rtf(f"{out}/lsd_append.rtf", append=True)
read.prm(f"{out}/lsd_append.prm", flex=True, append=True)
pycharmm.settings.set_bomb_level(0)
read.sequence_string("LSD LSD")
gen.new_segment(seg_name="LSD", first_patch="NONE", last_patch="NONE", setup_ic=False)
coor.set_positions(pd.DataFrame(np.vstack([X, Y]), columns=["x", "y", "z"]))
minimize.run_sd(nstep=300, tolenr=1e-4)
minimize.run_abnr(nstep=5000, tolgrd=1e-3)
energy.show()
e_dimer = energy.get_total()
P = coor.get_positions().to_numpy()
write.psf_card(f"{out}/dimer/lsd_dimer.psf")
write.coor_pdb(f"{out}/dimer/lsd_dimer.pdb")
n = len(sym)
with open(f"{out}/dimer/lsd_dimer.xyz", "w") as f:
    f.write(f"{2 * n}\nLSD dimer, CGenFF-minimised\n" + "".join(f"{s} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n" for s, p in zip(sym * 2, P)))
for k in (0, 1):
    with open(f"{out}/dimer/mono{k + 1}.xyz", "w") as f:
        f.write(f"{n}\nLSD monomer {k + 1} at dimer geometry\n" + "".join(f"{s} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n" for s, p in zip(sym, P[k * n:(k + 1) * n])))
ring2 = [i + n for i in ring]
print("DIMER E_cgenff %.3f kcal/mol; closest contact %.2f A; ring centre distance %.2f A" % (
    e_dimer, np.min(np.linalg.norm(P[:n, None] - P[None, n:], axis=2)), np.linalg.norm(P[ring].mean(0) - P[ring2].mean(0))))
