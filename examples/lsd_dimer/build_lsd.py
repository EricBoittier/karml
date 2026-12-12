"""Build a CHARMM residue LSD from SMILES with CGenFF atom types assigned by analogy.

Types and charges are assigned by hand from CGenFF model compounds (EIND, DMPR, TMAM, STYR,
CHXE); they are NOT output of the CGenFF program. The script writes lsd.rtf, lsd.pdb, lsd.xyz
and a report of the bonded terms that par_all36_cgenff.prm does not contain.
"""
import itertools
import re
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

SMILES = "CCN(CC)C(=O)[C@H]1CN([C@@H]2CC3=CNC4=CC=CC(=C34)C2=C1)C"
PRM = Path(sys.argv[1])
OUT = Path(sys.argv[2])

# heavy atom index (RDKit order of the SMILES) -> (type, charge, type of its H, charge of each H, source)
HEAVY = {
    0: ("CG331", -0.27, "HGA3", 0.09, "ethyl CH3 (DMPR C4)"),
    1: ("CG321", 0.00, "HGA2", 0.09, "N-CH2 of amide (DMPR C2 methyl -0.09, +0.09 for H->C)"),
    2: ("NG2S0", -0.35, None, 0, "N,N-disubstituted amide N (DMPR N)"),
    3: ("CG321", 0.00, "HGA2", 0.09, "as atom 1"),
    4: ("CG331", -0.27, "HGA3", 0.09, "ethyl CH3"),
    5: ("CG2O1", 0.43, None, 0, "amide C (DMPR C)"),
    6: ("OG2D1", -0.52, None, 0, "amide O (DMPR O)"),
    7: ("CG311", -0.01, "HGA1", 0.09, "CH alpha to amide (DMPR C1 -0.10, +0.09 for H->C)"),
    8: ("CG321", 0.03, "HGA2", 0.09, "CH2 on neutral amine (TMAM C -0.06, +0.09)"),
    9: ("NG301", -0.63, None, 0, "neutral tertiary amine N (TMAM N1)"),
    10: ("CG311", 0.12, "HGA1", 0.09, "CH on neutral amine (TMAM C -0.06, +0.18)"),
    11: ("CG321", -0.18, "HGA2", 0.09, "CH2 on indole C3 (EIND CB)"),
    12: ("CG2R51", -0.03, None, 0, "indole C3 (EIND CG)"),
    13: ("CG2R51", -0.15, "HGR52", 0.22, "indole C2 (EIND CD1)"),
    14: ("NG2R51", -0.51, "HGP1", 0.37, "indole N1 (EIND NE1)"),
    15: ("CG2RC0", 0.24, None, 0, "indole C7a (EIND CE2)"),
    16: ("CG2R61", -0.27, "HGR61", 0.16, "indole C7 (EIND CZ2)"),
    17: ("CG2R61", -0.14, "HGR61", 0.14, "indole C6 (EIND CH2)"),
    18: ("CG2R61", -0.20, "HGR61", 0.14, "indole C5 (EIND CZ3)"),
    19: ("CG2R61", -0.08, None, 0, "indole C4 bearing the alkene (EIND CE3 -0.25 + its H 0.17)"),
    20: ("CG2RC0", 0.11, None, 0, "indole C3a (EIND CD2)"),
    21: ("CG2DC1", 0.00, None, 0, "alkene C conjugated to the ring, no H (STYR C1 type; R2C= charge 0)"),
    22: ("CG2DC1", -0.15, "HGA4", 0.15, "alkene CH (CHXE C5 charge)"),
    23: ("CG3AM0", -0.06, "HGAAM0", 0.09, "N-methyl of neutral tertiary amine (TMAM C1)"),
}

mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
assert rdMolDescriptors.CalcMolFormula(mol) == "C20H25N3O"
assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)

types, charges, names, counts = {}, {}, {}, {}
for atom in mol.GetAtoms():
    el = atom.GetSymbol()
    counts[el] = counts.get(el, 0) + 1
    names[atom.GetIdx()] = f"{el}{counts[el]}"
    if el != "H":
        types[atom.GetIdx()], charges[atom.GetIdx()] = HEAVY[atom.GetIdx()][:2]
    else:
        parent = atom.GetNeighbors()[0].GetIdx()
        types[atom.GetIdx()], charges[atom.GetIdx()] = HEAVY[parent][2], HEAVY[parent][3]
total = round(sum(charges.values()), 6)
assert total == 0.0, total

bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
nbrs = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()] for i in range(mol.GetNumAtoms())}
angles = [(a, b, c) for b in nbrs for a, c in itertools.combinations(nbrs[b], 2)]
dihedrals = [(a, b, c, d) for b, c in bonds for a in nbrs[b] for d in nbrs[c] if a != c and d != b and a != d]

# impropers as CGenFF writes them: amide C (C, alpha C, N, O)
impropers = [(5, 7, 2, 6)]

# ---- parameter coverage --------------------------------------------------------------------
sections = {"BONDS": set(), "ANGLES": set(), "DIHEDRALS": set(), "IMPROPERS": set()}
current = None
for line in PRM.read_text().splitlines():
    line = line.split("!")[0].strip()
    if not line:
        continue
    head = line.split()[0].upper()
    if head[:4] in ("BOND", "ANGL", "DIHE", "IMPR"):
        current = {"BOND": "BONDS", "ANGL": "ANGLES", "DIHE": "DIHEDRALS", "IMPR": "IMPROPERS"}[head[:4]]
        continue
    if head[:4] in ("NONB", "NBFI", "HBON", "CMAP", "END", "ATOM", "MASS"):
        current = None
        continue
    if current:
        n = {"BONDS": 2, "ANGLES": 3, "DIHEDRALS": 4, "IMPROPERS": 4}[current]
        parts = line.split()
        if len(parts) > n and re.match(r"^[A-Z]", parts[0]):
            sections[current].add(tuple(parts[:n]))

def has(section, key):
    pool = sections[section]
    if key in pool or key[::-1] in pool:
        return True
    if section == "DIHEDRALS":
        wild = ("X", key[1], key[2], "X")
        return wild in pool or wild[::-1] in pool
    if section == "IMPROPERS":
        return (key[0], "X", "X", key[3]) in pool or (key[3], "X", "X", key[0]) in pool
    return False

missing = {}
for section, terms in (("BONDS", bonds), ("ANGLES", angles), ("DIHEDRALS", dihedrals), ("IMPROPERS", impropers)):
    for term in terms:
        key = tuple(types[i] for i in term)
        if not has(section, key):
            canon = min(key, key[::-1])
            missing.setdefault(section, {}).setdefault(canon, []).append("-".join(names[i] for i in term))

# ---- output --------------------------------------------------------------------------------
rtf = ["* LSD (lysergic acid diethylamide, neutral), C20H25N3O", "* CGenFF types and charges by analogy; not CGenFF program output", "*", "36 1", "",
       "RESI LSD           0.00 ! C20H25N3O, (5R,8R)-LSD, types by analogy to EIND, DMPR, TMAM, STYR, CHXE", "GROUP"]
for i in range(mol.GetNumAtoms()):
    note = HEAVY[i][4] if i in HEAVY else ""
    rtf.append(f"ATOM {names[i]:<5}{types[i]:<8}{charges[i]:6.2f}" + (f" ! {note}" if note else ""))
double = {tuple(sorted(p)) for p in ((5, 6), (21, 22))}
for a, b in bonds:
    word = "DOUBLE" if tuple(sorted((a, b))) in double else "BOND"
    rtf.append(f"{word} {names[a]:<4} {names[b]}")
for imp in impropers:
    rtf.append("IMPR " + " ".join(names[i] for i in imp))
rtf += ["", "END", ""]
(OUT / "lsd.rtf").write_text("\n".join(rtf))

conf = mol.GetConformer()
pdb, xyz = [], [str(mol.GetNumAtoms()), "LSD neutral, MMFF94 geometry from RDKit ETKDG"]
for i in range(mol.GetNumAtoms()):
    p = conf.GetAtomPosition(i)
    el = mol.GetAtomWithIdx(i).GetSymbol()
    pdb.append(f"HETATM{i + 1:5d} {names[i]:<4} LSD A   1    {p.x:8.3f}{p.y:8.3f}{p.z:8.3f}  1.00  0.00      LSD {el:>2}")
    xyz.append(f"{el} {p.x:.5f} {p.y:.5f} {p.z:.5f}")
(OUT / "lsd.pdb").write_text("\n".join(pdb + ["END", ""]))
(OUT / "lsd.xyz").write_text("\n".join(xyz) + "\n")

print(f"atoms {mol.GetNumAtoms()}  bonds {len(bonds)}  angles {len(angles)}  dihedrals {len(dihedrals)}  charge {total}")
print("types:", " ".join(sorted(set(types.values()))))
for section in ("BONDS", "ANGLES", "DIHEDRALS", "IMPROPERS"):
    rows = missing.get(section, {})
    print(f"missing {section}: {len(rows)}")
    for key, where in sorted(rows.items()):
        print("   ", " ".join(f"{k:<7}" for k in key), "  e.g.", where[0], f"({len(where)})")
