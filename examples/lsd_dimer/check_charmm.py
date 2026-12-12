"""Load CGenFF + lsd.str in CHARMM, build LSD, report energy before/after a short minimisation, write PSF/PDB/CRD."""
import sys
import pycharmm
import pycharmm.settings
import pycharmm.read as read
import pycharmm.write as write
import pycharmm.generate as gen
import pycharmm.energy as energy
import pycharmm.minimize as minimize
import pycharmm.coor as coor
from pycharmm import lingo

top, par, out = sys.argv[1:4]
read.rtf(top)
pycharmm.settings.set_bomb_level(-2)  # CGenFF NBFIX lines name types of other force fields
read.prm(par, flex=True)
# the CHARMM library does not follow "stream"; read the two halves of lsd.str separately
text = open(f"{out}/lsd.str").read()
rtf_part = text.split("read rtf card append\n", 1)[1].split("read param card flex append\n", 1)[0]
prm_part = text.split("read param card flex append\n", 1)[1].replace("RETURN\n", "")
open(f"{out}/lsd_append.rtf", "w").write(rtf_part)
open(f"{out}/lsd_append.prm", "w").write(prm_part)
read.rtf(f"{out}/lsd_append.rtf", append=True)
read.prm(f"{out}/lsd_append.prm", flex=True, append=True)
pycharmm.settings.set_bomb_level(0)
read.sequence_string("LSD")
gen.new_segment(seg_name="LSD", setup_ic=False)
import pandas as pd
xyz = [l.split() for l in open(f"{out}/lsd.xyz").read().splitlines()[2:]]
coor.set_positions(pd.DataFrame([[float(v) for v in r[1:]] for r in xyz], columns=["x", "y", "z"]))
energy.show()
e0 = energy.get_total()
minimize.run_sd(nstep=200, tolenr=1e-4)
minimize.run_abnr(nstep=2000, tolgrd=1e-3)
energy.show()
write.psf_card(f"{out}/lsd.psf")
write.coor_pdb(f"{out}/lsd_min.pdb")
write.coor_card(f"{out}/lsd_min.crd")
print("LSD_CHECK natoms", coor.get_natom(), "E_start %.3f" % e0, "E_min %.3f kcal/mol" % energy.get_total())
