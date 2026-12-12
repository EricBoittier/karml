"""Fill the bonded parameters CGenFF lacks for LSD by analogy: replace atom types by close ones
until an existing parameter is found (fewest replacements first). Writes lsd.str (RTF + parameters)."""
import itertools
import re
import subprocess
import sys
from pathlib import Path

PRM, OUT = Path(sys.argv[1]), Path(sys.argv[2])
# close types, best first; penalty = position in the list (+1)
SIMILAR = {
    "CG311": ["CG321", "CG331", "CG314", "CG3C51", "CG324"],
    "CG321": ["CG311", "CG331", "CG3AM0", "CG324"],
    "CG3AM0": ["CG331", "CG321", "CG3AM1", "CG334"],
    "CG2DC1": ["CG2D1", "CG2DC2", "CG2R61", "CG2D1O", "CG2D2", "CG321", "CG331"],
    "CG2R61": ["CG2DC1", "CG2R67", "CG2RC0"],
    "CG2RC0": ["CG2R61", "CG2R67"],
    "CG2R51": ["CG2R61", "CG2RC0", "CG2D1", "CG321"],
    "NG301": ["NG311", "NG321", "NG3P1", "NG3C51"],
    "HGA1": ["HGA2", "HGA3"],
    "HGA2": ["HGA1", "HGA3", "HGAAM0"],
    "HGAAM0": ["HGA3", "HGAAM1", "HGA2"],
    "HGA4": ["HGA5", "HGR61"],
    "CG2O1": ["CG2O2", "CG2O3", "CG2O5", "CG2O4", "CG321"],
    "NG2S0": ["NG2S1", "NG2S2", "OG302"],
    "OG2D1": ["OG2D3"],
}
N = {"BONDS": 2, "ANGLES": 3, "DIHEDRALS": 4}
params = {k: {} for k in N}
current = None
for raw in PRM.read_text().splitlines():
    line = raw.split("!")[0].strip()
    if not line:
        continue
    head = line.split()[0].upper()[:4]
    if head in ("BOND", "ANGL", "DIHE"):
        current = {"BOND": "BONDS", "ANGL": "ANGLES", "DIHE": "DIHEDRALS"}[head]
        continue
    if head in ("IMPR", "NONB", "NBFI", "HBON", "CMAP", "END", "ATOM", "MASS"):
        current = None
        continue
    if current:
        parts = line.split()
        n = N[current]
        if len(parts) > n and re.match(r"^[A-Z]", parts[0]):
            params[current].setdefault(tuple(parts[:n]), []).append(" ".join(parts[n:]))

def lookup(section, key):
    pool = params[section]
    return pool.get(key) or pool.get(key[::-1])

report = subprocess.run([sys.executable, str(OUT / "build_lsd.py"), str(PRM), str(OUT)], capture_output=True, text=True, check=True).stdout
missing, section = {k: [] for k in N}, None
for line in report.splitlines():
    m = re.match(r"missing (\w+):", line)
    if m:
        section = m.group(1)
    elif section in N and line.startswith("    "):
        missing[section].append(tuple(line.split("e.g.")[0].split()))

out = {k: [] for k in N}
unresolved = []
for section, keys in missing.items():
    for key in keys:
        best = None
        choices = [[(t, 0)] + [(s, i + 1) for i, s in enumerate(SIMILAR.get(t, []))] for t in key]
        for combo in itertools.product(*choices):
            cost = sum(c for _, c in combo) + 2 * sum(1 for _, c in combo if c)
            if cost == 0:
                continue
            # for dihedrals the two central atoms matter most: make their replacement dearer
            if section == "DIHEDRALS":
                cost += 3 * sum(1 for _, c in combo[1:3] if c)
            cand = tuple(t for t, _ in combo)
            values = lookup(section, cand)
            if values and (best is None or cost < best[0]):
                best = (cost, cand, values)
        if best is None:
            unresolved.append((section, key))
            continue
        cost, cand, values = best
        for value in values:
            out[section].append(f"{' '.join(f'{t:<7}' for t in key)} {value:<28} ! LSD, from {' '.join(cand)}, penalty {cost}")

rtf = (OUT / "lsd.rtf").read_text().split("36 1", 1)[1].replace("\nEND\n", "\n")
text = ["* Toppar stream file for LSD (lysergic acid diethylamide, neutral)", "* Atom types and charges by analogy to CGenFF model compounds; missing bonded",
        "* parameters copied from similar types (see comments). Not CGenFF program output:", "* validate against QM before production use.", "*", "",
        "read rtf card append", "* Topology for LSD", "*", "36 1", rtf.strip("\n"), "", "END", "",
        "read param card flex append", "* Parameters for LSD by analogy", "*", ""]
for section in ("BONDS", "ANGLES", "DIHEDRALS"):
    text += [section, *out[section], ""]
text += ["END", "RETURN", ""]
(OUT / "lsd.str").write_text("\n".join(text))
for section in N:
    pen = [int(l.rsplit("penalty", 1)[1]) for l in out[section]]
    print(f"{section}: {len(missing[section])} missing, {len(out[section])} lines written, penalties {min(pen)}-{max(pen)}")
print("unresolved:", unresolved)
