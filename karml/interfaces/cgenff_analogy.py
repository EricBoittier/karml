"""Build a new CHARMM residue from SMILES with CGenFF atom types assigned by analogy.

This module is **not** the CGenFF program. It reproduces, with simple published-looking
rules, what a person does by hand when a molecule is missing from ``top_all36_cgenff.rtf``:

1. **Atom types** from a rule-based typer driven by RDKit (element, bond orders,
   aromaticity, ring sizes, neighbours). The rules were written against the ``MASS``
   descriptions and ``RESI`` blocks of the bundled CGenFF topology and are checked by
   re-typing existing CGenFF residues from their own connectivity
   (:func:`retype_cgenff_residue`). Atoms the rules do not cover raise
   :class:`AtomTypingError`; nothing is guessed silently.
2. **Charges** by environment lookup among all CGenFF residues (same type with the same
   neighbours and second neighbours, then same type with the same neighbours, then the
   average of the type); the remainder is spread over the carbons so that the total is the
   formal charge exactly, in units of 0.01 e.
3. **Missing bonded parameters** copied from the closest existing parameter, where
   closeness is derived from the type names (same element required; family, hybridisation
   class). Every copied line carries its source types and a penalty.

The output (``<name>.rtf``, ``<name>.prm``, ``<name>.str``, ``<name>.pdb``, ``<name>.xyz``,
``report.json``) needs validation against the CGenFF program and QM before production use.

Only the Python standard library is needed to import this module; RDKit is imported
lazily by the functions that need it.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

NOT_CGENFF_NOTE = (
    "NOT output of the CGenFF program. Atom types come from karml's rule-based typer, "
    "charges from analogy to CGenFF residues, and missing bonded parameters were copied "
    "from similar atom types. Validate against the CGenFF program and QM (geometry, "
    "dipole, torsion scans) before production use."
)
RDKIT_INSTALL_HINT = (
    "karml make-res --smiles needs RDKit, which is an optional dependency. "
    "Install it with: pip install 'karml[custom-residue]'  (or: pip install rdkit)"
)
EMBED_SEED = 7
SUPPORTED_ELEMENTS = ("H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
_NAME_RE = re.compile(r"^[A-Z0-9]{1,4}$")


class CustomResidueError(ValueError):
    """A custom residue cannot be built from the given input."""


class AtomTypingError(CustomResidueError):
    """The rule-based typer has no rule for an atom."""


# --------------------------------------------------------------------------------------
# CGenFF topology (RTF) and parameter (PRM) libraries
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RtfResidue:
    """One ``RESI`` block: atoms as ``(name, type, charge)``, bonds as index pairs."""

    name: str
    charge: float
    description: str
    atoms: tuple[tuple[str, str, float], ...]
    bonds: tuple[tuple[int, int], ...]
    impropers: tuple[tuple[str, ...], ...]
    usable: bool  # False: bonds to other residues or types without an element (halogen lone pairs are folded in)


@dataclass(frozen=True)
class CgenffLibrary:
    """Atom types (``MASS`` records) and residues of a CGenFF topology file."""

    elements: dict[str, str]  # type -> element symbol ("C", "Cl", ...)
    descriptions: dict[str, str]  # type -> MASS comment
    residues: dict[str, RtfResidue]


def default_cgenff_files() -> tuple[Path, Path]:
    """Bundled ``top_all36_cgenff.rtf`` and ``par_all36_cgenff.prm``."""
    from karml.interfaces.pycharmmInterface.cgenff_residues import default_cgenff_rtf_path

    rtf = Path(default_cgenff_rtf_path())
    return rtf, rtf.with_name("par_all36_cgenff.prm")


def _strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


@lru_cache(maxsize=4)
def load_cgenff_library(rtf_path: str | None = None) -> CgenffLibrary:
    """Parse MASS records and RESI blocks (PRES patches are skipped)."""
    path = Path(rtf_path) if rtf_path else default_cgenff_files()[0]
    elements: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    residues: dict[str, RtfResidue] = {}
    current: dict[str, Any] | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        # Halogen lone-pair sites (LONEPAIR COLINEAR LP CL C6): fold the site charge into its halogen
        for lone_pair, host in current["lone_pairs"]:
            atoms = current["atoms"]
            lp = next((a for a in atoms if a[0] == lone_pair), None)
            at = next((k for k, a in enumerate(atoms) if a[0] == host), None)
            if lp is None or at is None:
                current["usable"] = False
                continue
            atoms[at] = (atoms[at][0], atoms[at][1], round(atoms[at][2] + lp[2], 6))
            atoms.remove(lp)
        index = {a[0]: i for i, a in enumerate(current["atoms"])}
        usable = current["usable"] and bool(current["atoms"])
        bonds = []
        for a, b in current["bonds"]:
            if a not in index or b not in index:
                usable = False
                continue
            bonds.append((index[a], index[b]))
        if any(t not in elements or elements[t] == "X" for _, t, _ in current["atoms"]):
            usable = False
        residues[current["name"]] = RtfResidue(
            name=current["name"],
            charge=current["charge"],
            description=current["description"],
            atoms=tuple(current["atoms"]),
            bonds=tuple(bonds),
            impropers=tuple(current["impropers"]),
            usable=usable,
        )
        current = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        parts = line.split()
        key = parts[0].upper()[:4]
        if key == "MASS" and len(parts) >= 4:
            type_name = parts[2].upper()
            symbol = parts[4] if len(parts) > 4 and parts[4].isalpha() else "X"
            elements[type_name] = symbol.capitalize()
            descriptions[type_name] = raw.split("!", 1)[1].strip() if "!" in raw else ""
        elif key == "RESI" and len(parts) >= 3:
            close()
            try:
                charge = float(parts[2])
            except ValueError:
                continue
            current = {
                "name": parts[1].upper(),
                "charge": charge,
                "description": raw.split("!", 1)[1].strip() if "!" in raw else "",
                "atoms": [],
                "bonds": [],
                "impropers": [],
                "lone_pairs": [],
                "usable": True,
            }
        elif key == "PRES" or key == "END":
            close()
        elif current is None:
            continue
        elif key == "ATOM" and len(parts) >= 4:
            current["atoms"].append((parts[1].upper(), parts[2].upper(), float(parts[3])))
        elif key in ("BOND", "DOUB", "TRIP"):
            names = [p.upper() for p in parts[1:]]
            current["bonds"].extend(zip(names[0::2], names[1::2]))
        elif key == "IMPR":
            names = [p.upper() for p in parts[1:]]
            current["impropers"].extend(tuple(names[i : i + 4]) for i in range(0, len(names) - 3, 4))
        elif key == "LONE":
            if len(parts) >= 4 and parts[1].upper().startswith("COLI"):
                current["lone_pairs"].append((parts[2].upper(), parts[3].upper()))
            else:
                current["usable"] = False
    close()
    return CgenffLibrary(elements=elements, descriptions=descriptions, residues=residues)


_PRM_SECTIONS = {"BOND": ("BONDS", 2), "ANGL": ("ANGLES", 3), "THET": ("ANGLES", 3),
                 "DIHE": ("DIHEDRALS", 4), "PHI": ("DIHEDRALS", 4), "IMPR": ("IMPROPERS", 4),
                 "IMPH": ("IMPROPERS", 4)}
_PRM_OTHER = ("NONB", "NBFI", "HBON", "CMAP", "END", "ATOM", "MASS", "NBON")
SECTION_ORDER = ("BONDS", "ANGLES", "DIHEDRALS", "IMPROPERS")


@dataclass(frozen=True)
class PrmTable:
    """Bonded parameters of a CHARMM parameter file: section -> type tuple -> value fields."""

    sections: dict[str, dict[tuple[str, ...], tuple[str, ...]]]

    def lookup(self, section: str, key: tuple[str, ...]) -> tuple[str, ...] | None:
        """Parameter lines for ``key`` the way CHARMM finds them (reverse order, wildcards)."""
        pool = self.sections[section]
        for cand in (key, key[::-1]):
            if cand in pool:
                return pool[cand]
        if section == "DIHEDRALS":
            for cand in (("X", key[1], key[2], "X"), ("X", key[2], key[1], "X")):
                if cand in pool:
                    return pool[cand]
        if section == "IMPROPERS":
            for cand in ((key[0], "X", "X", key[3]), (key[3], "X", "X", key[0])):
                if cand in pool:
                    return pool[cand]
        return None


@lru_cache(maxsize=4)
def load_cgenff_parameters(prm_path: str | None = None) -> PrmTable:
    """Parse BONDS / ANGLES / DIHEDRALS / IMPROPERS of a CHARMM parameter file."""
    path = Path(prm_path) if prm_path else default_cgenff_files()[1]
    found: dict[str, dict[tuple[str, ...], list[str]]] = {name: {} for name in SECTION_ORDER}
    current: tuple[str, int] | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = _strip_comment(raw)
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        head = parts[0].upper()[:4]
        if head in _PRM_SECTIONS and (len(parts) == 1 or not _is_number(parts[-1])):
            current = _PRM_SECTIONS[head]
            continue
        if head in _PRM_OTHER:
            current = None
            continue
        if current is None:
            continue
        section, n = current
        if len(parts) > n and _is_number(parts[n]):
            key = tuple(p.upper() for p in parts[:n])
            found[section].setdefault(key, []).append(" ".join(parts[n:]))
    return PrmTable({name: {k: tuple(v) for k, v in rows.items()} for name, rows in found.items()})


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------------------
# Residue name
# --------------------------------------------------------------------------------------


def validate_residue_name(name: str, *, rtf_path: str | None = None) -> str:
    """Return the upper-case residue name or raise :class:`CustomResidueError`.

    The name must be 1-4 upper-case letters or digits (the PDB residue-name field that
    karml reads and writes is four columns wide, although CHARMM itself allows eight) and
    must not be a residue, alias or library name karml already knows.
    """
    text = str(name).strip()
    if not _NAME_RE.fullmatch(text.upper()) or text != text.upper():
        raise CustomResidueError(
            f"Residue name {name!r} is not valid: use 1-4 upper-case letters or digits (e.g. LSD, MOL1)."
        )
    from karml.interfaces.pycharmmInterface.cgenff_residues import CGENFF_RESIDUE_ALIASES

    if text in load_cgenff_library(rtf_path).residues:
        raise CustomResidueError(
            f"Residue name {text!r} already exists in CGenFF (use 'karml make-res --res {text}' "
            "to build it, or choose another --name)."
        )
    if text in CGENFF_RESIDUE_ALIASES:
        raise CustomResidueError(
            f"Residue name {text!r} is a karml alias for {CGENFF_RESIDUE_ALIASES[text]}; choose another --name."
        )
    reserved = _reserved_library_names()
    if text in reserved:
        raise CustomResidueError(f"Residue name {text!r} is reserved ({reserved[text]}); choose another --name.")
    return text


def _reserved_library_names() -> dict[str, str]:
    reserved = {"TIP3": "water model", "HOH": "water", "WAT": "water"}
    try:
        from karml.interfaces.pycharmmInterface import heme_electronic, heme_library
    except Exception:  # optional heavy imports; the CGenFF check above is the essential one
        return reserved
    for module, label in ((heme_library, "heme library residue"), (heme_electronic, "protein ion")):
        for value in vars(module).values():
            if isinstance(value, (set, frozenset, dict)) and value and all(isinstance(v, str) for v in value):
                for item in value:
                    if _NAME_RE.fullmatch(item):
                        reserved.setdefault(item, label)
    return reserved


# --------------------------------------------------------------------------------------
# RDKit helpers
# --------------------------------------------------------------------------------------


def require_rdkit():
    """Import RDKit or raise :class:`ImportError` with the install hint."""
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError(RDKIT_INSTALL_HINT) from exc
    return Chem


def mol_from_smiles(smiles: str):
    """RDKit molecule with explicit hydrogens; rejects mixtures and unsupported elements."""
    Chem = require_rdkit()
    text = str(smiles).strip()
    if not text:
        raise CustomResidueError("SMILES must not be empty.")
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise CustomResidueError(f"RDKit cannot parse the SMILES {smiles!r}.")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise CustomResidueError(
            f"SMILES {smiles!r} has several fragments; a residue must be one molecule (build salts and "
            "solvates as separate residues)."
        )
    mol = Chem.AddHs(mol)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in SUPPORTED_ELEMENTS:
            raise CustomResidueError(
                f"Element {atom.GetSymbol()} (atom {atom.GetIdx() + 1}) is not supported; supported: "
                + ", ".join(SUPPORTED_ELEMENTS)
            )
        if atom.GetNumRadicalElectrons():
            raise CustomResidueError(f"Atom {atom.GetIdx() + 1} ({atom.GetSymbol()}) is a radical; not supported.")
    return mol


_VALENCE = {"H": 1, "C": 4, "N": 3, "O": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1}


def perceive_bond_orders(
    elements: Sequence[str], bonds: Sequence[tuple[int, int]], total_charge: int
) -> tuple[dict[tuple[int, int], int], list[int]]:
    """Bond orders and formal charges from connectivity with explicit hydrogens.

    The CGenFF RTF marks double bonds only in some residues, so they are rebuilt from
    the valence each atom still has free. Charged atoms are placed where a valence
    cannot be filled (carboxylate O, ammonium N, iminium N next to an unfilled C).
    Raises :class:`CustomResidueError` when no assignment gives ``total_charge``.
    """
    n = len(elements)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in bonds:
        nbrs[a].append(b)
        nbrs[b].append(a)
    charge = [0] * n
    free = [0] * n
    for i, element in enumerate(elements):
        degree = len(nbrs[i])
        if element == "S":
            valence = {1: 2, 2: 2, 3: 4, 4: 6}.get(degree)
        elif element == "P":
            valence = {3: 3, 4: 5}.get(degree)
        else:
            valence = _VALENCE.get(element)
        if valence is None:
            raise CustomResidueError(f"Bond orders cannot be perceived for element {element} with {degree} neighbours.")
        terminal_o = [j for j in nbrs[i] if elements[j] == "O" and len(nbrs[j]) == 1]
        if element == "N" and degree == 4:
            charge[i], valence = 1, 4
        elif element == "N" and degree == 3 and len(terminal_o) >= 2:
            charge[i], valence = 1, 4  # nitro
        elif element == "O" and degree == 3:
            charge[i], valence = 1, 3
        free[i] = valence - degree
        if free[i] < 0:
            raise CustomResidueError(f"Atom {i + 1} ({element}) has more neighbours than its valence allows.")
    order = {(min(a, b), max(a, b)): 1 for a, b in bonds}
    todo = [i for i in range(n) if free[i] > 0]
    # visit connected unsaturated atoms consecutively so that dead ends show up early
    seen: set[int] = set()
    sequence: list[int] = []
    for start in todo:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            sequence.append(i)
            for j in nbrs[i]:
                if free[j] > 0 and j not in seen:
                    seen.add(j)
                    stack.append(j)
    position = {i: k for k, i in enumerate(sequence)}

    def leftover_charge(i: int) -> tuple[int, int | None] | None:
        """How an atom with one unfilled valence is charged: (own charge, N neighbour made N+=) or None."""
        element = elements[i]
        if element in ("O", "S") and len(nbrs[i]) == 1:
            return -1, None
        if element == "N" and charge[i] == 0:
            return -1, None
        if element == "C":
            for j in nbrs[i]:
                if elements[j] == "N" and len(nbrs[j]) == 3 and free[j] == 0 and charge[j] == 0 and j not in donors:
                    return 0, j
        return None

    donors: set[int] = set()
    budget = 0
    calls = 0

    def solve(k: int, left: int) -> bool:
        nonlocal calls
        calls += 1
        if calls > 200000:
            raise CustomResidueError("Bond-order perception did not converge.")
        while k < len(sequence) and free[sequence[k]] == 0:
            k += 1
        if k == len(sequence):
            return sum(charge) == total_charge
        i = sequence[k]
        for j in nbrs[i]:
            if free[j] > 0 and position[j] > k:
                key = (min(i, j), max(i, j))
                order[key] += 1
                free[i] -= 1
                free[j] -= 1
                if solve(k, left):
                    return True
                order[key] -= 1
                free[i] += 1
                free[j] += 1
        if left > 0 and free[i] == 1:
            how = leftover_charge(i)
            if how is not None:
                own, donor = how
                free[i] = 0
                charge[i] += own
                if donor is not None:
                    key = (min(i, donor), max(i, donor))
                    order[key] += 1
                    charge[donor] += 1
                    donors.add(donor)
                if solve(k + 1, left - 1):
                    return True
                if donor is not None:
                    order[(min(i, donor), max(i, donor))] -= 1
                    charge[donor] -= 1
                    donors.discard(donor)
                charge[i] -= own
                free[i] = 1
        return False

    for budget in range(0, 5):
        calls = 0
        if solve(0, budget):
            return order, charge
    raise CustomResidueError(f"No bond-order assignment reproduces the total charge {total_charge:+d}.")


def mol_from_rtf_residue(residue: RtfResidue, library: CgenffLibrary | None = None):
    """RDKit molecule of an existing CGenFF residue from its atoms and bonds (see :func:`perceive_bond_orders`)."""
    Chem = require_rdkit()
    library = library or load_cgenff_library()
    if not residue.usable:
        raise CustomResidueError(f"CGenFF residue {residue.name} has bonds to other residues or unknown atom types.")
    elements = [library.elements[t] for _n, t, _q in residue.atoms]
    bonds = sorted({(min(a, b), max(a, b)) for a, b in residue.bonds if a != b})
    try:
        order, charge = perceive_bond_orders(elements, bonds, int(round(residue.charge)))
    except CustomResidueError as exc:
        raise CustomResidueError(f"Bond orders of CGenFF residue {residue.name} could not be perceived: {exc}") from exc
    mol = Chem.RWMol()
    for element, formal in zip(elements, charge, strict=True):
        atom = Chem.Atom(element)
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(formal)
        mol.AddAtom(atom)
    kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (a, b), value in order.items():
        mol.AddBond(a, b, kinds[value])
    out = mol.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception as exc:
        raise CustomResidueError(f"Bond orders of CGenFF residue {residue.name} could not be perceived: {exc}") from exc
    if len(Chem.GetMolFrags(out)) != 1:
        raise CustomResidueError(f"Bond orders of CGenFF residue {residue.name} could not be perceived: several fragments.")
    return out


# --------------------------------------------------------------------------------------
# Atom typer
# --------------------------------------------------------------------------------------


class _Graph:
    """Cached per-atom facts the typing rules need (Kekulé bond orders, rings, aromaticity)."""

    def __init__(self, mol) -> None:
        Chem = require_rdkit()
        self.mol = mol
        self.n = mol.GetNumAtoms()
        self.sym = [a.GetSymbol() for a in mol.GetAtoms()]
        self.fc = [a.GetFormalCharge() for a in mol.GetAtoms()]
        self.arom = [a.GetIsAromatic() for a in mol.GetAtoms()]
        self.nbrs = [[x.GetIdx() for x in a.GetNeighbors()] for a in mol.GetAtoms()]
        kek = Chem.Mol(mol)
        Chem.Kekulize(kek, clearAromaticFlags=True)
        self.order: dict[tuple[int, int], int] = {}
        for bond in kek.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            value = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}.get(bond.GetBondType())
            if value is None:
                raise CustomResidueError(f"Unsupported bond type {bond.GetBondType()} between atoms {i + 1} and {j + 1}.")
            self.order[(i, j)] = self.order[(j, i)] = value
        self.rings = [tuple(r) for r in mol.GetRingInfo().AtomRings()]
        self.rings_of: list[list[tuple[int, ...]]] = [[] for _ in range(self.n)]
        for ring in self.rings:
            for i in ring:
                self.rings_of[i].append(ring)
        self.label = [f"{self.sym[i]}{i + 1}" for i in range(self.n)]

    # -- neighbours ---------------------------------------------------------------
    def count(self, i: int, symbol: str) -> int:
        return sum(1 for j in self.nbrs[i] if self.sym[j] == symbol)

    def heavy(self, i: int) -> list[int]:
        return [j for j in self.nbrs[i] if self.sym[j] != "H"]

    def n_h(self, i: int) -> int:
        return self.count(i, "H")

    def double_partners(self, i: int) -> list[int]:
        return [j for j in self.nbrs[i] if self.order[(i, j)] == 2]

    def has_triple(self, i: int) -> bool:
        return any(self.order[(i, j)] == 3 for j in self.nbrs[i])

    def is_sp2(self, i: int) -> bool:
        """Planar centre: aromatic or carrying a double bond."""
        return self.arom[i] or bool(self.double_partners(i))

    # -- rings --------------------------------------------------------------------
    def ring_sizes(self, i: int) -> set[int]:
        return {len(r) for r in self.rings_of[i]}

    def aromatic_ring_sizes(self, i: int) -> set[int]:
        return {len(r) for r in self.rings_of[i] if all(self.arom[j] for j in r)}

    def same_ring(self, i: int, j: int) -> bool:
        return any(j in r for r in self.rings_of[i])

    def smallest_ring(self, i: int) -> int:
        sizes = self.ring_sizes(i)
        return min(sizes) if sizes else 0

    # -- functional groups --------------------------------------------------------
    def is_carbonyl_c(self, i: int) -> bool:
        return self.sym[i] == "C" and any(self.sym[j] in ("O", "S") for j in self.double_partners(i))

    def is_positive_n(self, i: int) -> bool:
        return self.sym[i] == "N" and self.fc[i] > 0

    def is_amide_like_n(self, i: int) -> bool:
        """N single-bonded to C=O or C=S."""
        return any(self.order[(i, j)] == 1 and self.sym[j] == "C" and self.is_carbonyl_c(j) for j in self.nbrs[i])

    def exo_terminal_o(self, i: int) -> list[int]:
        return [j for j in self.nbrs[i] if self.sym[j] == "O" and len(self.nbrs[j]) == 1]

    def exocyclic_oxo(self, i: int) -> list[int]:
        """O or S double-bonded to ring atom ``i`` from outside its rings."""
        return [j for j in self.double_partners(i) if self.sym[j] in ("O", "S") and not self.same_ring(i, j)]

    def other_aromatic_six_ring_c(self, i: int) -> bool:
        """``i`` is bonded to an aromatic 6-ring C or N with which it shares no 6-membered ring (biphenyl bond)."""
        for j in self.nbrs[i]:
            if self.sym[j] not in ("C", "N") or not self.arom[j] or 6 not in self.aromatic_ring_sizes(j):
                continue
            if not any(len(r) == 6 and j in r for r in self.rings_of[i]):
                return True
        return False

    def six_ring_is_polarised(self, i: int) -> bool:
        """An aromatic 6-ring through ``i`` holds a carbonyl carbon or a positively charged N (CG2R62 rings)."""
        for ring in self.rings_of[i]:
            if len(ring) != 6 or not all(self.arom[j] for j in ring):
                continue
            for j in ring:
                if self.sym[j] == "C" and any(self.sym[k] == "O" for k in self.exocyclic_oxo(j)):
                    return True
                if self.sym[j] == "N" and self.fc[j] == 1:
                    return True
        return False


def _fail(g: _Graph, i: int, why: str) -> AtomTypingError:
    nbrs = ", ".join(g.label[j] for j in g.nbrs[i]) or "none"
    return AtomTypingError(
        f"No CGenFF atom-type rule for atom {g.label[i]} ({why}; neighbours: {nbrs}, formal charge {g.fc[i]:+d}). "
        "karml make-res --smiles covers common neutral organic groups only; use the CGenFF program for this molecule."
    )


def _conjugated_alkene_colours(g: _Graph) -> dict[int, int]:
    """Alternate CG2DC1 / CG2DC2 over conjugated non-aromatic C=C bonds (0 -> DC1, 1 -> DC2)."""
    doubles = []
    for (i, j), order in g.order.items():
        if i < j and order == 2 and g.sym[i] == g.sym[j] == "C" and not (g.arom[i] or g.arom[j]):
            doubles.append((i, j))
    owner = {}
    for k, (i, j) in enumerate(doubles):
        owner[i] = owner[j] = k
    adjacency: dict[int, set[int]] = {k: set() for k in range(len(doubles))}
    for k, pair in enumerate(doubles):
        for i in pair:
            for j in g.nbrs[i]:
                other = owner.get(j)
                if other is not None and other != k and g.order[(i, j)] == 1:
                    adjacency[k].add(other)
    colour: dict[int, int] = {}
    for start in range(len(doubles)):
        if start in colour:
            continue
        colour[start] = 0
        stack = [start]
        while stack:
            k = stack.pop()
            for other in sorted(adjacency[k]):
                if other not in colour:
                    colour[other] = 1 - colour[k]
                    stack.append(other)
    return {atom: colour[k] for atom, k in owner.items()}


def _type_carbon(g: _Graph, i: int, colours: dict[int, int], n_types: dict[int, str]) -> str:
    nbrs = g.nbrs[i]
    doubles = g.double_partners(i)
    n_h = g.n_h(i)
    if g.fc[i] != 0:
        raise _fail(g, i, "charged carbon")
    # ---- sp -----------------------------------------------------------------------
    if g.has_triple(i):
        partner = next(j for j in nbrs if g.order[(i, j)] == 3)
        if len(nbrs) != 2:
            raise _fail(g, i, "triple-bonded carbon without exactly two neighbours")
        if g.sym[partner] == "N":
            return "CG1N1"
        if g.sym[partner] == "C":
            return "CG1T2" if n_h else "CG1T1"
        raise _fail(g, i, "triple bond to an element other than C or N")
    if len(doubles) == 2:
        if len(nbrs) == 2 and all(g.sym[j] == "O" for j in doubles):
            return "CG2O7"
        raise _fail(g, i, "cumulated double bonds")
    # ---- aromatic rings -------------------------------------------------------------
    if g.arom[i]:
        if len(nbrs) != 3:
            raise _fail(g, i, "aromatic carbon without three neighbours")
        sizes = g.aromatic_ring_sizes(i)
        exo_o = g.exocyclic_oxo(i)
        if sizes - {5, 6}:
            raise _fail(g, i, f"aromatic ring of size {sorted(sizes - {5, 6})}")
        if 6 in sizes:
            if exo_o:
                return "CG2R63"
            if g.other_aromatic_six_ring_c(i):
                return "CG2R67"
            if 5 in g.ring_sizes(i):
                return "CG2RC0"
            ring_n = [j for j in nbrs if g.sym[j] == "N" and g.same_ring(i, j)]
            any_n = [j for j in nbrs if g.sym[j] == "N"]
            if len(ring_n) >= 1 and len(any_n) >= 2:
                return "CG2R64"
            if g.count(i, "F"):
                return "CG2R66"
            if g.six_ring_is_polarised(i):
                return "CG2R62"
            return "CG2R61"
        if 5 in sizes:
            if exo_o:
                return "CG2R53"
            n_double = [j for j in doubles if g.sym[j] == "N" and g.same_ring(i, j)]
            if n_double:
                hetero = [j for j in nbrs if g.sym[j] in ("N", "O", "S") and j not in n_double]
                return "CG2R53" if hetero else "CG2R52"
            for j in nbrs:
                if g.sym[j] == "C" and g.arom[j] and not g.same_ring(i, j) and g.aromatic_ring_sizes(j) == {5}:
                    return "CG2R57"
            return "CG2R51"
        raise _fail(g, i, "aromatic carbon outside 5- and 6-membered rings")
    # ---- sp2, not aromatic --------------------------------------------------------
    if len(doubles) == 1:
        partner = doubles[0]
        element = g.sym[partner]
        if len(nbrs) != 3:
            raise _fail(g, i, "sp2 carbon without three neighbours")
        others = [j for j in nbrs if j != partner]
        if element in ("O", "S"):
            n_single = [j for j in others if g.sym[j] == "N"]
            o_single = [j for j in others if g.sym[j] in ("O", "S")]
            if element == "S" and not (n_single or o_single):
                raise _fail(g, i, "thioketone")
            small_ring_hetero = bool(g.ring_sizes(i) & {4, 5}) and any(
                g.same_ring(i, j) for j in n_single + o_single
            )
            if small_ring_hetero and not any(g.fc[j] == -1 for j in o_single):
                return "CG2R53"
            if any(g.fc[j] == -1 for j in o_single):
                if len(o_single) + len(n_single) >= 2:
                    return "CG2O6"
                return "CG2O3"
            if len(n_single) + len(o_single) >= 2:
                return "CG2O6"
            if n_single:
                return "CG2O1"
            if o_single:
                return "CG2O2"
            if n_h:
                return "CG2O4"
            return "CG2O5"
        if element == "N":
            n_all = [j for j in nbrs if g.sym[j] == "N"]
            if 5 in g.ring_sizes(i) and g.same_ring(i, partner):
                hetero = [j for j in others if g.sym[j] in ("N", "O", "S")]
                return "CG2R53" if hetero else "CG2R52"
            if len(n_all) == 3:
                return "CG2N1"
            if len(n_all) == 2:
                if any(g.fc[j] > 0 for j in n_all):
                    return "CG2N2"
                return "CG2N1"
            return "CG2D1"
        if element == "C":
            hetero = [j for j in others if g.sym[j] in ("N", "O", "S")]
            conjugated = any(
                g.order[(a, b)] == 1 and g.is_sp2(b) and g.sym[b] in ("C", "N")
                for a in (i, partner)
                for b in g.nbrs[a]
                if b not in (i, partner)
            )
            ring5 = 5 in g.ring_sizes(i)
            in_ring_double = g.same_ring(i, partner)
            if ring5 and in_ring_double:
                return "CG2R51"
            if hetero:
                if ring5:
                    return "CG251O"
                return "CG2D2O" if n_h == 2 else "CG2D1O"
            if ring5 and not in_ring_double:
                return "CG25C1" if colours.get(i, 0) == 0 else "CG25C2"
            if n_h == 2:
                return "CG2DC3" if conjugated else "CG2D2"
            if conjugated:
                return "CG2DC1" if colours.get(i, 0) == 0 else "CG2DC2"
            return "CG2D1"
        raise _fail(g, i, f"double bond to {element}")
    # ---- sp3 ----------------------------------------------------------------------
    if len(nbrs) != 4:
        raise _fail(g, i, "saturated carbon without four neighbours")
    n_f = g.count(i, "F")
    plus_n = any(
        g.sym[j] == "N" and (str(n_types.get(j, "")).startswith(("NG3P", "NG2P1")) or (g.arom[j] and g.fc[j] == 1))
        for j in nbrs
    )
    smallest = g.smallest_ring(i)
    if len(g.rings_of[i]) >= 2 and smallest <= 5:
        # bridgehead: a ring-fusion bond starts here (spiro centres share no bond between rings)
        ring_nbrs = [j for j in g.heavy(i) if g.same_ring(i, j)]
        if len(ring_nbrs) == 3 and any(sum(1 for r in g.rings_of[i] if j in r) >= 2 for j in ring_nbrs):
            return "CG3RC1"
    if smallest == 3:
        return "CG3C31"
    if smallest == 4:
        return "CG3C41"
    if smallest == 5:
        if n_h == 2:
            return "CG3C54" if plus_n else "CG3C52"
        if n_h == 1:
            return "CG3C53" if plus_n else "CG3C51"
        if n_h == 0:
            return "CG3C50"
        raise _fail(g, i, "5-ring carbon with three hydrogens")
    if n_f:
        if n_f == 3:
            return "CG302"
        if n_f == 2:
            return "CG312"
        if n_f == 1:
            return "CG322"
        raise _fail(g, i, f"fluorinated carbon with {n_f} F and {n_h} H")
    if n_h >= 3:
        if plus_n:
            return "CG334"
        amines = [j for j in nbrs if g.sym[j] == "N"]
        if amines and _is_plain_amine(g, amines[0]):
            n = amines[0]
            n_heavy = g.heavy(n)
            # Tertiary amine: every N-methyl is CG3AM0 (the other substituents keep CG321/CG311).
            # Secondary/primary: only dimethylamine and methylamine themselves; CGenFF's own
            # N-methyl-alkylamines (PENM, CONA, ...) keep CG331.
            if len(n_heavy) == 3:
                return "CG3AM0"
            if all(g.n_h(k) == 3 for k in n_heavy):
                return {2: "CG3AM1", 1: "CG3AM2"}[len(n_heavy)]
        return "CG331"
    if n_h == 2:
        if plus_n:
            return "CG324"
        if any(g.sym[j] == "S" and g.fc[j] == -1 for j in nbrs):
            return "CG323"
        return "CG321"
    if n_h == 1:
        return "CG314" if plus_n else "CG311"
    return "CG301"


def _is_plain_amine(g: _Graph, i: int) -> bool:
    """Neutral sp3 amine N: three single bonds to C/H only, no sp2 neighbour (not amide/aniline/enamine)."""
    if g.sym[i] != "N" or g.fc[i] != 0 or g.arom[i]:
        return False
    if len(g.nbrs[i]) != 3 or g.double_partners(i):
        return False
    for j in g.nbrs[i]:
        if g.sym[j] not in ("C", "H"):
            return False
        if g.sym[j] == "C" and (g.is_sp2(j) or g.has_triple(j)):
            return False
    return True


def _type_nitrogen(g: _Graph, i: int) -> str:
    nbrs = g.nbrs[i]
    doubles = g.double_partners(i)
    n_h = g.n_h(i)
    heavy = g.heavy(i)
    if g.has_triple(i):
        if len(nbrs) == 1 and g.sym[nbrs[0]] == "C":
            return "NG1T1"
        raise _fail(g, i, "triple-bonded nitrogen other than a nitrile")
    oxygens = [j for j in nbrs if g.sym[j] == "O"]
    if len(oxygens) == 2 and len(nbrs) == 3 and all(len(g.nbrs[j]) == 1 for j in oxygens):
        return "NG2O1"
    if g.fc[i] not in (0, 1):
        raise _fail(g, i, "nitrogen with this formal charge")
    # ---- aromatic rings -------------------------------------------------------------
    if g.arom[i]:
        sizes = g.aromatic_ring_sizes(i)
        if sizes - {5, 6}:
            raise _fail(g, i, "aromatic nitrogen outside 5- and 6-membered rings")
        if 5 in sizes and 6 in sizes:
            if len(nbrs) == 3:
                return "NG2RC0"
            raise _fail(g, i, "ring-fusion nitrogen without three neighbours")
        if 5 in sizes:
            if g.fc[i] == 1:
                return "NG2R52"
            if len(nbrs) == 2:
                return "NG2R50"
            if len(nbrs) == 3:
                if _next_to_cationic_n(g, i):
                    return "NG2R52"
                for j in nbrs:
                    if g.sym[j] == "C" and g.arom[j] and not g.same_ring(i, j) and g.aromatic_ring_sizes(j) == {5}:
                        return "NG2R57"
                return "NG2R51"
            raise _fail(g, i, "5-ring aromatic nitrogen")
        if len(nbrs) == 2 and g.fc[i] == 0:
            ring = next(r for r in g.rings_of[i] if len(r) == 6 and all(g.arom[j] for j in r))
            pos = ring.index(i)
            near = [ring[(pos + d) % 6] for d in (1, 2, 4, 5)]
            if any(g.sym[j] in ("N", "O", "S") for j in near):
                return "NG2R62"
            return "NG2R60"
        if len(nbrs) == 3:
            for j in nbrs:
                if g.sym[j] == "C" and g.arom[j] and not g.same_ring(i, j) and 6 in g.aromatic_ring_sizes(j):
                    return "NG2R67"
            return "NG2R61"
        raise _fail(g, i, "6-ring aromatic nitrogen")
    # ---- sp2, not aromatic --------------------------------------------------------
    if doubles:
        if len(doubles) != 1 or g.sym[doubles[0]] not in ("C", "N"):
            raise _fail(g, i, "nitrogen double bond of an unsupported kind")
        if g.fc[i] == 1:
            return "NG2R52" if 5 in g.ring_sizes(i) else "NG2P1"
        if len(nbrs) != 2:
            raise _fail(g, i, "neutral imine nitrogen without two neighbours")
        if 5 in g.ring_sizes(i) and g.same_ring(i, doubles[0]):
            return "NG2R50"
        return "NG2D1"
    # ---- positive, saturated --------------------------------------------------------
    if g.fc[i] == 1:
        if len(nbrs) != 4:
            raise _fail(g, i, "cationic nitrogen without four neighbours")
        return {0: "NG3P0", 1: "NG3P1", 2: "NG3P2", 3: "NG3P3"}.get(n_h) or _raise(_fail(g, i, "NH4+"))
    if len(nbrs) != 3:
        raise _fail(g, i, "neutral saturated nitrogen without three neighbours")
    # ---- amides ---------------------------------------------------------------------
    if g.is_amide_like_n(i):
        carbonyls = [j for j in nbrs if g.sym[j] == "C" and g.is_carbonyl_c(j)]
        smallest = g.smallest_ring(i)
        if smallest == 4 and any(g.same_ring(i, j) for j in carbonyls):
            return "NG2R43"
        if 5 in g.ring_sizes(i) and any(g.same_ring(i, j) for j in carbonyls):
            fused_to_aromatic = any(g.arom[j] and g.same_ring(i, j) for j in nbrs)
            return "NG2R51" if fused_to_aromatic else "NG2R53"
        if any(g.sym[j] not in ("C", "H") for j in nbrs):
            raise _fail(g, i, "amide nitrogen bonded to a heteroatom")
        return {0: "NG2S0", 1: "NG2S1", 2: "NG2S2"}[n_h]
    if any(g.sym[j] == "P" for j in nbrs):
        return "NG2S3"
    hetero = [j for j in nbrs if g.sym[j] not in ("C", "H")]
    sulfonyl = [j for j in hetero if g.sym[j] == "S" and len(g.exo_terminal_o(j)) == 2]
    # ---- secondary amine in a 5-membered ring, hydrazines -----------------------------
    if len(heavy) == 2 and g.smallest_ring(i) == 5 and all(g.sym[j] in ("C", "N", "O") for j in heavy):
        if _next_to_cationic_n(g, i):
            return "NG2R52"
        return "NG3C51"
    if any(g.sym[j] == "N" for j in nbrs):
        if all(g.sym[j] in ("N", "H", "C") for j in nbrs) and all(
            not g.double_partners(j) and g.fc[j] == 0 for j in nbrs if g.sym[j] == "N"
        ):
            return "NG3N1"
        raise _fail(g, i, "N-N bonded nitrogen")
    if len(hetero) != len(sulfonyl):
        raise _fail(g, i, "nitrogen bonded to a heteroatom")
    # ---- N on an sp2 carbon: guanidine/amidine, aniline, enamine ----------------------
    sp2_c = [j for j in nbrs if g.sym[j] == "C" and g.is_sp2(j)]
    for j in sp2_c:
        partners = g.double_partners(j)
        if not g.arom[j] and any(g.sym[k] == "N" and g.fc[k] == 1 for k in partners):
            return "NG2P1"
    if any(g.arom[j] for j in sp2_c) and n_h == 2:
        return "NG2S3"
    # ---- neutral amines (also on sulfonyl, aromatic and vinyl carbons) -------------------
    return {3: "NG301", 2: "NG311", 1: "NG321", 0: "NG331"}[len(heavy)]


def _next_to_cationic_n(g: _Graph, i: int) -> bool:
    """N-C(=N+) in a 5-membered ring: both nitrogens of an amidinium carry the charge (NG2R52)."""
    for j in g.nbrs[i]:
        if g.sym[j] != "C" or not g.same_ring(i, j):
            continue
        for k in g.double_partners(j):
            if k != i and g.sym[k] == "N" and g.fc[k] == 1 and g.same_ring(j, k) and 5 in g.ring_sizes(k):
                return True
    return False


def _raise(exc: Exception):
    raise exc


def _type_oxygen(g: _Graph, i: int) -> str:
    nbrs = g.nbrs[i]
    n_h = g.n_h(i)
    if len(nbrs) == 1:
        j = nbrs[0]
        element = g.sym[j]
        if element == "N":
            if g.count(j, "O") == 2 and len(g.nbrs[j]) == 3:
                return "OG2N1"
            raise _fail(g, i, "N-oxide oxygen")
        if element in ("P", "S"):
            return "OG2P1"
        if element != "C":
            raise _fail(g, i, f"terminal oxygen on {element}")
        if g.order[(i, j)] == 2:
            if len(g.nbrs[j]) == 2:
                return "OG2D5"
            if g.arom[j]:
                return "OG2D4" if 6 in g.aromatic_ring_sizes(j) else "OG2D1"
            others = [k for k in g.nbrs[j] if k != i]
            if any(g.sym[k] == "O" and g.fc[k] == -1 for k in others):
                return "OG2D2"
            if all(g.sym[k] == "C" for k in others):
                return "OG2D3"
            return "OG2D1"
        if g.fc[i] == -1:
            if g.is_carbonyl_c(j):
                return "OG2D2"
            return "OG312"
        raise _fail(g, i, "one-coordinate oxygen")
    if len(nbrs) != 2 or g.fc[i] != 0:
        raise _fail(g, i, "oxygen that is not two-coordinate and neutral")
    if n_h == 2:
        raise _fail(g, i, "water (use the TIP3 residue)")
    if n_h == 1:
        return "OG311"
    if g.arom[i]:
        if g.aromatic_ring_sizes(i) == {5}:
            return "OG2R50"
        raise _fail(g, i, "aromatic oxygen outside a 5-membered ring")
    if any(g.sym[j] in ("P", "S") for j in nbrs):
        if all(g.sym[j] in ("P", "S") for j in nbrs):
            return "OG304"
        return "OG303"
    if not all(g.sym[j] == "C" for j in nbrs):
        raise _fail(g, i, "oxygen bonded to a heteroatom")
    smallest = g.smallest_ring(i)
    carbonyl = any(g.is_carbonyl_c(j) for j in nbrs)
    if smallest == 3:
        return "OG3C31"
    if smallest in (4, 5):
        return "OG3C51"
    if smallest == 6:
        if carbonyl or any(g.is_sp2(j) for j in nbrs):
            return "OG3R60"
        return "OG3C61"
    if carbonyl:
        return "OG302"
    return "OG301"


def _type_sulfur(g: _Graph, i: int) -> str:
    nbrs = g.nbrs[i]
    oxo = [j for j in nbrs if g.sym[j] == "O" and len(g.nbrs[j]) == 1]
    if g.arom[i]:
        if g.aromatic_ring_sizes(i) == {5} and len(nbrs) == 2:
            return "SG2R50"
        raise _fail(g, i, "aromatic sulfur outside a thiophene-like ring")
    if len(nbrs) == 1:
        j = nbrs[0]
        if g.order[(i, j)] == 2 and g.sym[j] == "C":
            return "SG2D1"
        if g.fc[i] == -1 and g.sym[j] == "C":
            return "SG302"
        raise _fail(g, i, "one-coordinate sulfur")
    if len(nbrs) == 2 and g.fc[i] == 0:
        if any(g.sym[j] == "S" for j in nbrs):
            return "SG301"
        if all(g.sym[j] in ("C", "H") for j in nbrs):
            return "SG311"
        raise _fail(g, i, "two-coordinate sulfur bonded to a heteroatom")
    if len(nbrs) == 3 and len(oxo) == 1:
        return "SG3O3"
    if len(nbrs) == 4 and len(oxo) == 2:
        return "SG3O2"
    if len(nbrs) == 4 and len(oxo) == 3:
        return "SG3O1"
    raise _fail(g, i, "sulfur oxidation state")


def _type_phosphorus(g: _Graph, i: int) -> str:
    nbrs = g.nbrs[i]
    if len(nbrs) != 4 or not all(g.sym[j] in ("O", "C", "N", "S") for j in nbrs):
        raise _fail(g, i, "phosphorus that is not a four-coordinate phosphate/phosphonate")
    negative = sum(1 for j in nbrs if g.fc[j] == -1)
    if negative > 2:
        raise _fail(g, i, "phosphate with charge below -2")
    return ("PG0", "PG1", "PG2")[negative]


def _type_halogen(g: _Graph, i: int) -> str:
    element = g.sym[i]
    if len(g.nbrs[i]) != 1 or g.fc[i] != 0:
        raise _fail(g, i, "halogen that is not singly bonded and neutral")
    j = g.nbrs[i][0]
    if g.sym[j] != "C":
        raise _fail(g, i, "halogen not bonded to carbon")
    same = g.count(j, element)
    aromatic = g.arom[j]
    if not aromatic and (g.is_sp2(j) or g.has_triple(j)):
        raise _fail(g, i, "halogen on a non-aromatic unsaturated carbon")
    if element == "F":
        return "FGR1" if aromatic else {1: "FGA1", 2: "FGA2", 3: "FGA3"}.get(same) or _raise(_fail(g, i, "CF4"))
    if element == "Cl":
        return "CLGR1" if aromatic else {1: "CLGA1", 2: "CLGA1", 3: "CLGA3"}.get(same) or _raise(_fail(g, i, "CCl4"))
    if element == "Br":
        return "BRGR1" if aromatic else {1: "BRGA1", 2: "BRGA2", 3: "BRGA3"}.get(same) or _raise(_fail(g, i, "CBr4"))
    if element == "I":
        if aromatic:
            return "IGR1"
        raise _fail(g, i, "aliphatic iodine (CGenFF has only the aromatic type IGR1)")
    raise _fail(g, i, "unsupported halogen")


def _type_hydrogen(g: _Graph, i: int, types: list[str | None]) -> str:
    if len(g.nbrs[i]) != 1:
        raise _fail(g, i, "hydrogen without exactly one neighbour")
    j = g.nbrs[i][0]
    parent = types[j]
    element = g.sym[j]
    if element == "O":
        return "HGP1"
    if element == "S":
        return "HGP3"
    if element == "N":
        if any(g.sym[k] == "S" for k in g.nbrs[j]):
            return "HGP1"
        if parent == "NG311":
            return "HGPAM1"
        if parent == "NG321":
            return "HGPAM2"
        if parent == "NG331":
            return "HGPAM3"
        if parent == "NG2S3":
            return "HGP4"
        if g.fc[j] == 1 or str(parent).startswith(("NG3P", "NG2P1", "NG2R52")):
            return "HGP2"
        return "HGP1"
    if element != "C":
        raise _fail(g, i, f"hydrogen on {element}")
    assert parent is not None
    n_h = g.n_h(j)
    hetero_nbr = any(g.sym[k] in ("N", "O", "S") for k in g.nbrs[j])
    if parent.startswith("CG3AM"):
        return "HGAAM" + parent[-1]
    if parent.startswith("CG3") and any(types[k] == "NG3P0" for k in g.nbrs[j]):
        return "HGP5"
    if parent.startswith("CG3"):
        n_f = g.count(j, "F")
        if n_f == 1:
            return "HGA6"
        if n_f == 2:
            return "HGA7"
        return {1: "HGA1", 2: "HGA2", 3: "HGA3", 4: "HGA3"}[n_h]
    if parent == "CG1T2":
        return "HGPAM1"
    if parent in ("CG2O4", "CG2O1", "CG2O2", "CG2O3", "CG2O6"):
        return "HGR52"
    if parent in ("CG2R61", "CG2R62", "CG2R64", "CG2R66", "CG2R67", "CG2R63"):
        if any(g.sym[k] == "N" and g.fc[k] == 1 and g.arom[k] for r in g.rings_of[j] if len(r) == 6 for k in r):
            return "HGR63"
        if parent == "CG2R62" or any(
            (g.sym[k] == "N" and g.arom[k]) or any(g.sym[m] in ("F", "Cl", "Br", "I") for m in g.nbrs[k])
            for k in g.nbrs[j]
        ):
            return "HGR62"  # next to a ring N or ortho to a halogen
        return "HGR61"
    if parent in ("CG2R51", "CG2R52", "CG2R53", "CG2R57"):
        if parent == "CG2R53" and any(types[k] == "NG2R52" for k in g.nbrs[j]):
            return "HGR53"
        return "HGR52" if hetero_nbr else "HGR51"
    if parent in ("CG2D1", "CG2DC1", "CG2DC2", "CG2D1O", "CG25C1", "CG25C2", "CG251O", "CG2N1", "CG2N2"):
        if parent in ("CG2N1", "CG2N2"):
            return "HGR52"
        return "HGA4"
    if parent in ("CG2D2", "CG2DC3", "CG2D2O", "CG252O"):
        return "HGA5"
    raise _fail(g, i, f"hydrogen on carbon type {parent}")


def assign_cgenff_types(mol) -> list[str]:
    """CGenFF atom type of every atom of an RDKit molecule with explicit hydrogens.

    Raises :class:`AtomTypingError` naming the first atom no rule covers.
    """
    g = _Graph(mol)
    colours = _conjugated_alkene_colours(g)
    types: list[str | None] = [None] * g.n
    for i in range(g.n):
        if g.sym[i] == "N":
            types[i] = _type_nitrogen(g, i)
    n_types = {i: str(t) for i, t in enumerate(types) if t is not None}
    for i in range(g.n):
        element = g.sym[i]
        if element in ("H", "N"):
            continue
        if element == "C":
            types[i] = _type_carbon(g, i, colours, n_types)
        elif element == "O":
            types[i] = _type_oxygen(g, i)
        elif element == "S":
            types[i] = _type_sulfur(g, i)
        elif element == "P":
            types[i] = _type_phosphorus(g, i)
        elif element in ("F", "Cl", "Br", "I"):
            types[i] = _type_halogen(g, i)
        else:
            raise _fail(g, i, f"element {element} is not supported")
    for i in range(g.n):
        if g.sym[i] == "H":
            types[i] = _type_hydrogen(g, i, types)
    known = load_cgenff_library().elements
    for i, type_name in enumerate(types):
        if type_name not in known:
            raise _fail(g, i, f"rule produced the unknown type {type_name}")
    return [str(t) for t in types]


def retype_cgenff_residue(name: str, *, library: CgenffLibrary | None = None) -> dict[str, Any]:
    """Re-type an existing CGenFF residue from its own connectivity and compare with the RTF.

    Returns ``{"residue", "n_atoms", "n_match", "mismatches": [(atom, rtf_type, typed)], "error"}``.
    """
    library = library or load_cgenff_library()
    residue = library.residues[name.upper()]
    result: dict[str, Any] = {"residue": residue.name, "n_atoms": len(residue.atoms), "n_match": 0,
                              "mismatches": [], "error": None}
    try:
        mol = mol_from_rtf_residue(residue, library)
        typed = assign_cgenff_types(mol)
    except CustomResidueError as exc:
        result["error"] = str(exc)
        return result
    for (atom_name, rtf_type, _charge), mine in zip(residue.atoms, typed, strict=True):
        if rtf_type == mine:
            result["n_match"] += 1
        else:
            result["mismatches"].append((atom_name, rtf_type, mine))
    return result


# --------------------------------------------------------------------------------------
# Charges by analogy
# --------------------------------------------------------------------------------------

CHARGE_SOURCES = (
    "type average",
    "same type and neighbour classes",
    "same type and neighbour types",
    "same type, neighbour types and second neighbours",
)


def _type_class(type_name: str) -> str:
    """Element and hybridisation class of a type name: CG321 -> CG3, NG2S0 -> NG2, HGA2 -> HGA, CLGA1 -> CLGA."""
    cut = type_name.find("G")
    return type_name[: cut + 2] if cut >= 0 else type_name


def _environment_keys(types: Sequence[str], nbrs: Sequence[Sequence[int]], i: int) -> tuple[tuple, tuple, tuple, str]:
    """Environment of atom ``i``, most specific first."""
    first = tuple(sorted(types[j] for j in nbrs[i]))
    second = tuple(sorted((types[j], tuple(sorted(types[k] for k in nbrs[j]))) for j in nbrs[i]))
    classes = tuple(sorted(_type_class(types[j]) for j in nbrs[i]))
    return (types[i], second), (types[i], first), (types[i], "class", classes), types[i]


def _adjacency(n: int, bonds: Iterable[tuple[int, int]]) -> list[list[int]]:
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in bonds:
        if b not in nbrs[a]:
            nbrs[a].append(b)
            nbrs[b].append(a)
    return nbrs


@lru_cache(maxsize=4)
def _charge_table(rtf_path: str | None = None) -> tuple[dict, dict, dict, dict]:
    """Charges of every atom of the usable CGenFF residues, keyed by the four environment levels."""
    library = load_cgenff_library(rtf_path)
    tables: tuple[dict, dict, dict, dict] = ({}, {}, {}, {})
    for residue in library.residues.values():
        if not residue.usable:
            continue
        types = [a[1] for a in residue.atoms]
        nbrs = _adjacency(len(types), residue.bonds)
        for i, (atom_name, _type, charge) in enumerate(residue.atoms):
            for table, key in zip(tables, _environment_keys(types, nbrs, i), strict=True):
                table.setdefault(key, []).append((charge, residue.name, atom_name))
    return tables


def assign_charges(
    types: Sequence[str],
    bonds: Sequence[tuple[int, int]],
    formal_charge: int,
    *,
    elements: Sequence[str] | None = None,
    rtf_path: str | None = None,
) -> tuple[list[float], list[str]]:
    """Charges (two decimals, summing exactly to ``formal_charge``) and their per-atom source.

    Each atom takes the mean charge of CGenFF atoms in the most specific matching
    environment; what is then missing to the formal charge is spread over the carbons in
    steps of 0.01 e, least certain atoms first (all heavy atoms if there is no carbon).
    """
    library = load_cgenff_library(rtf_path)
    tables = _charge_table(rtf_path)
    n = len(types)
    nbrs = _adjacency(n, bonds)
    elements = list(elements) if elements is not None else [library.elements[t] for t in types]
    cents: list[int] = []
    level: list[int] = []
    sources: list[str] = []
    for i in range(n):
        keys = _environment_keys(types, nbrs, i)
        for rank, table, key in zip((3, 2, 1, 0), tables, keys, strict=True):
            hits = table.get(key)
            if hits:
                mean = sum(h[0] for h in hits) / len(hits)
                cents.append(int(round(mean * 100)))
                level.append(rank)
                residues = sorted({h[1] for h in hits})
                example = f"{hits[0][1]} {hits[0][2]}"
                sources.append(
                    f"{CHARGE_SOURCES[rank]} (mean of {len(hits)} atom(s) in {len(residues)} residue(s), e.g. {example})"
                )
                break
        else:
            raise CustomResidueError(f"No CGenFF residue uses atom type {types[i]}; no charge can be assigned by analogy.")
    residual = int(formal_charge) * 100 - sum(cents)
    if residual:
        pool = [i for i in range(n) if elements[i] == "C"]
        if not pool:
            pool = [i for i in range(n) if elements[i] != "H"] or list(range(n))
        pool.sort(key=lambda i: (level[i], i))
        step = 1 if residual > 0 else -1
        each, extra = divmod(abs(residual), len(pool))
        for position, i in enumerate(pool):
            shift = step * (each + (1 if position < extra else 0))
            if shift:
                cents[i] += shift
                sources[i] += f"; shifted {shift / 100:+.2f} to reach the total charge"
    if sum(cents) != int(formal_charge) * 100:
        raise AssertionError("charge bookkeeping failed")
    return [c / 100 for c in cents], sources


# --------------------------------------------------------------------------------------
# Missing bonded parameters by type substitution
# --------------------------------------------------------------------------------------

PENALTY_SCALE = (
    "Penalty of a copied parameter = sum over its atoms of weight x type distance. Type distance: 0 same "
    "type; 1 same family (e.g. CG2R61/CG2R67, CG321/CG324, HGA1/HGA2); 2 same class (e.g. CG2R51/CG2R61, "
    "CG321/CG311); 4 same element and hybridisation digit (e.g. CG2R61/CG2DC1); 8 same element only. "
    "Weights: 2 for the central atom of an angle, the two central atoms of a dihedral and the first atom of "
    "an improper, otherwise 1. Elements are never substituted. This scale is karml's own, not the CGenFF "
    "program's penalty score."
)
_WEIGHTS = {"BONDS": (1, 1), "ANGLES": (1, 2, 1), "DIHEDRALS": (1, 2, 2, 1), "IMPROPERS": (2, 1, 1, 1)}


def type_distance(a: str, b: str, elements: dict[str, str]) -> int | None:
    """Similarity distance of two CGenFF types from their names; ``None`` across elements."""
    if a == b:
        return 0
    element = elements.get(a)
    if element is None or element != elements.get(b) or element == "X":
        return None
    prefix = len(element) + 1  # element symbol + "G"
    ta, tb = a[prefix:], b[prefix:]
    if not ta or not tb:
        return 8
    if element == "H":
        return 1 if ta[0] == tb[0] else 4
    if ta[0] != tb[0]:
        return 8
    if ta[0] == "3" or len(ta) < 3 or len(tb) < 3:
        # sp3 centres and short names (CLGA1, OG311, ...): the second character is the class
        return 1 if ta[:2] == tb[:2] else 2
    if ta[:2] != tb[:2]:
        return 4
    return 1 if ta[:3] == tb[:3] else 2


def find_closest_parameter(
    section: str, key: tuple[str, ...], prm: PrmTable, elements: dict[str, str]
) -> tuple[int, tuple[str, ...], tuple[str, ...]] | None:
    """Existing parameter with the lowest penalty for ``key``: ``(penalty, source types, value lines)``."""
    weights = _WEIGHTS[section]
    variants = [key, key[::-1]]
    if section == "IMPROPERS":
        variants = [key, (key[0], key[2], key[1], key[3])]
    best: tuple[int, tuple[str, ...], tuple[str, ...]] | None = None
    cache: dict[tuple[str, str], int | None] = {}
    for cand, values in prm.sections[section].items():
        if "X" in cand:
            continue
        for variant in variants:
            cost = 0
            for weight, mine, theirs in zip(weights, variant, cand, strict=True):
                pair = (mine, theirs)
                if pair not in cache:
                    cache[pair] = type_distance(mine, theirs, elements)
                distance = cache[pair]
                if distance is None:
                    cost = -1
                    break
                cost += weight * distance
                if best is not None and cost > best[0]:
                    break
            if cost < 0:
                continue
            if best is None or (cost, cand) < (best[0], best[1]):
                best = (cost, cand, values)
    return best


# --------------------------------------------------------------------------------------
# The residue
# --------------------------------------------------------------------------------------

_ALWAYS_IMPROPER = ("CG2O1", "CG2O2", "CG2O3", "CG2O4", "CG2O5", "CG2O6", "CG2R63", "CG2N1", "CG2N2")
_HALOGEN_LONE_PAIR = ("CLGR1", "BRGR1", "IGR1", "CLGA1", "CLGA3", "BRGA1", "BRGA2", "BRGA3")


@dataclass
class CustomResidue:
    """A residue typed and parametrised by analogy; see :func:`build_custom_residue`."""

    name: str
    smiles: str
    formula: str
    formal_charge: int
    atom_names: list[str]
    elements: list[str]
    types: list[str]
    charges: list[float]
    charge_sources: list[str]
    bonds: list[tuple[int, int, int]]  # i, j, order (Kekulé)
    impropers: list[tuple[int, int, int, int]]
    coordinates: list[tuple[float, float, float]]
    geometry: str
    counts: dict[str, int] = field(default_factory=dict)
    missing: list[dict[str, Any]] = field(default_factory=list)
    parameter_lines: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def highest_penalty(self) -> int:
        return max((m["penalty"] for m in self.missing), default=0)

    @property
    def total_charge(self) -> float:
        return round(sum(int(round(q * 100)) for q in self.charges) / 100, 2)


def _atom_names(elements: Sequence[str]) -> list[str]:
    counts: dict[str, int] = {}
    names = []
    for element in elements:
        counts[element] = counts.get(element, 0) + 1
        name = f"{element.upper()}{counts[element]}"
        if len(name) > 4:
            raise CustomResidueError(f"Too many {element} atoms for four-character atom names ({name}).")
        names.append(name)
    return names


def _embed(mol) -> tuple[list[tuple[float, float, float]], str]:
    from rdkit.Chem import AllChem

    status = AllChem.EmbedMolecule(mol, randomSeed=EMBED_SEED)
    if status != 0:
        status = AllChem.EmbedMolecule(mol, randomSeed=EMBED_SEED, useRandomCoords=True)
    if status != 0:
        raise CustomResidueError("RDKit could not embed a 3D geometry for this molecule (ETKDG failed).")
    method = f"RDKit ETKDG (seed {EMBED_SEED})"
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        method += " + MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        method += " + UFF"
    else:
        method += ", not optimised"
    conf = mol.GetConformer()
    coords = []
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        coords.append((float(p.x), float(p.y), float(p.z)))
    return coords, method


def _choose_impropers(
    g: _Graph, types: Sequence[str], prm: PrmTable
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Impropers as CGenFF residues carry them: ``(with a parameter, needing one by analogy)``.

    Carbonyl, amidine and guanidine carbons always get one (double-bonded atom last). Other
    three-coordinate centres get one only when CGenFF has an improper for exactly these types.
    """
    pool = prm.sections["IMPROPERS"]
    centre_types = {key[0] for key in pool}
    covered, to_fill = [], []
    for i in range(g.n):
        if len(g.nbrs[i]) != 3 or types[i] not in centre_types:
            continue
        exact = wildcard = None
        for perm in itertools.permutations(sorted(g.nbrs[i])):
            key = (types[i], *(types[j] for j in perm))
            if key in pool or key[::-1] in pool:
                exact = exact or perm
            elif prm.lookup("IMPROPERS", key) is not None:
                wildcard = wildcard or perm
        chosen = exact or wildcard
        if chosen is not None:
            covered.append((i, *chosen))
            continue
        oxo = [j for j in g.double_partners(i) if g.sym[j] in ("O", "S")]
        if types[i] in _ALWAYS_IMPROPER or (types[i] == "CG2R53" and oxo):
            last = oxo[0] if oxo else max(g.nbrs[i], key=lambda j: (g.sym[j] == "H", g.sym[j] != "C", j))
            rest = sorted((j for j in g.nbrs[i] if j != last), key=lambda j: (g.sym[j] != "C", g.sym[j], j))
            to_fill.append((i, rest[0], rest[1], last))
    return covered, to_fill


def _is_linear(prm: PrmTable, angle: tuple[str, ...]) -> bool:
    values = prm.lookup("ANGLES", angle)
    if not values:
        return False
    fields = values[0].split()
    return len(fields) >= 2 and _is_number(fields[1]) and float(fields[1]) >= 170.0


def build_custom_residue(
    smiles: str,
    name: str,
    *,
    rtf_path: str | None = None,
    prm_path: str | None = None,
) -> CustomResidue:
    """Type, charge and parametrise a molecule given as SMILES (nothing is written)."""
    Chem = require_rdkit()
    from rdkit.Chem import rdMolDescriptors

    resname = validate_residue_name(name, rtf_path=rtf_path)
    library = load_cgenff_library(rtf_path)
    prm = load_cgenff_parameters(prm_path)
    mol = mol_from_smiles(smiles)
    types = assign_cgenff_types(mol)
    g = _Graph(mol)
    elements = list(g.sym)
    names = _atom_names(elements)
    formal_charge = sum(g.fc)
    pairs = sorted({(min(i, j), max(i, j)) for (i, j) in g.order})
    bonds = [(i, j, g.order[(i, j)]) for i, j in pairs]
    charges, sources = assign_charges(types, pairs, formal_charge, elements=elements, rtf_path=rtf_path)
    coordinates, geometry = _embed(mol)

    nbrs = g.nbrs
    angles = [(a, b, c) for b in range(g.n) for a, c in itertools.combinations(nbrs[b], 2)]
    dihedrals = [
        (a, b, c, d) for b, c in pairs for a in nbrs[b] for d in nbrs[c] if a != c and d != b and a != d
    ]
    impropers, impropers_to_fill = _choose_impropers(g, types, prm)

    missing: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    terms = (("BONDS", pairs), ("ANGLES", angles), ("DIHEDRALS", dihedrals), ("IMPROPERS", impropers_to_fill))
    for section, items in terms:
        for term in items:
            key = tuple(types[i] for i in term)
            if section != "IMPROPERS" and prm.lookup(section, key) is not None:
                continue
            if section == "DIHEDRALS" and (_is_linear(prm, key[:3]) or _is_linear(prm, key[1:])):
                continue  # CHARMM deletes dihedrals over a linear angle (nitriles, alkynes)
            canonical = key if section == "IMPROPERS" else min(key, key[::-1])
            entry = missing.setdefault(
                (section, canonical),
                {"section": section, "types": list(canonical), "occurrences": 0,
                 "example": "-".join(names[i] for i in term)},
            )
            entry["occurrences"] += 1
    lines: dict[str, list[str]] = {section: [] for section in SECTION_ORDER}
    unresolved = []
    for (section, key), entry in sorted(missing.items(), key=lambda kv: (SECTION_ORDER.index(kv[0][0]), kv[0][1])):
        found = find_closest_parameter(section, key, prm, library.elements)
        if found is None:
            unresolved.append(f"{section[:-1].lower()} {' '.join(key)} (e.g. {entry['example']})")
            continue
        penalty, source, values = found
        entry.update({"copied_from": list(source), "penalty": penalty, "lines": len(values)})
        for value in values:
            lines[section].append(
                f"{' '.join(f'{t:<7}' for t in key)} {value:<28} ! {resname}, from {' '.join(source)}, penalty {penalty}"
            )
    if unresolved:
        raise CustomResidueError(
            "No CGenFF parameter of the same elements exists to copy for: " + "; ".join(unresolved)
            + ". This molecule needs the CGenFF program or a manual parametrisation."
        )
    impropers = impropers + impropers_to_fill

    warnings = []
    if any(t in _HALOGEN_LONE_PAIR for t in types):
        warnings.append(
            "Halogen atoms are written without the lone-pair (LP) sites that current CGenFF residues carry on "
            "Cl/Br/I; halogen bonding is not represented."
        )
    if formal_charge != 0:
        warnings.append(f"Charged species (total {formal_charge:+d}): charges by analogy are least reliable for ions.")
    centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    unassigned = [c for c in centres if c[1] == "?"]
    if unassigned:
        warnings.append(
            f"{len(unassigned)} stereocentre(s) are not specified in the SMILES; the 3D geometry picks one configuration."
        )
    n_avg = sum(1 for s in sources if s.startswith(CHARGE_SOURCES[0]))
    if n_avg:
        warnings.append(f"{n_avg} atom charge(s) come from a type average only (no CGenFF atom with the same neighbours).")
    shifted = [charges[i] for i, s in enumerate(sources) if "shifted" in s]
    if shifted:
        looked_up = formal_charge - sum(float(s.rsplit("shifted ", 1)[1].split()[0]) for s in sources if "shifted" in s)
        warnings.append(
            f"The looked-up charges summed to {looked_up:+.2f}; the charges of {len(shifted)} atom(s) were shifted "
            f"so that the total is {formal_charge:d}."
            + (" This correction is LARGE: the charges are a rough guess." if abs(looked_up - formal_charge) > 0.2 else "")
        )

    residue = CustomResidue(
        name=resname,
        smiles=str(smiles).strip(),
        formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(mol)),
        formal_charge=formal_charge,
        atom_names=names,
        elements=elements,
        types=types,
        charges=charges,
        charge_sources=sources,
        bonds=bonds,
        impropers=impropers,
        coordinates=coordinates,
        geometry=geometry,
        counts={"atoms": g.n, "bonds": len(pairs), "angles": len(angles), "dihedrals": len(dihedrals),
                "impropers": len(impropers)},
        missing=[missing[k] for k in sorted(missing, key=lambda k: (SECTION_ORDER.index(k[0]), k[1]))],
        parameter_lines=lines,
        warnings=warnings,
    )
    return residue


# --------------------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------------------


def _title(residue: CustomResidue, what: str) -> list[str]:
    return [
        f"* {what} for {residue.name} ({residue.formula}, charge {residue.formal_charge:d}), written by karml make-res",
        f"* SMILES {residue.smiles}",
        "* Atom types, charges and copied parameters are assigned BY ANALOGY to CGenFF.",
        "* NOT output of the CGenFF program: validate before production use.",
        "*",
    ]


def format_rtf_body(residue: CustomResidue) -> list[str]:
    """``RESI`` block (no title, no version line)."""
    out = [
        f"RESI {residue.name:<8} {residue.total_charge:6.2f} ! {residue.formula}, by analogy (karml make-res), NOT CGenFF program output",
        "GROUP",
    ]
    for name, type_name, charge, source in zip(
        residue.atom_names, residue.types, residue.charges, residue.charge_sources, strict=True
    ):
        out.append(f"ATOM {name:<5}{type_name:<8}{charge:6.2f} ! {source.split(' (')[0]}")
    words = {1: "BOND", 2: "DOUBLE", 3: "TRIPLE"}
    for i, j, order in residue.bonds:
        out.append(f"{words[order]:<6} {residue.atom_names[i]:<4} {residue.atom_names[j]}")
    for improper in residue.impropers:
        out.append("IMPR   " + " ".join(f"{residue.atom_names[i]:<4}" for i in improper).rstrip())
    return out


def format_prm_body(residue: CustomResidue) -> list[str]:
    """Parameter sections (no title); sections without missing terms are left out."""
    out: list[str] = []
    for section in SECTION_ORDER:
        rows = residue.parameter_lines.get(section) or []
        if rows:
            out += [section, *rows, ""]
    return out


def format_rtf(residue: CustomResidue) -> str:
    return "\n".join([*_title(residue, "Topology"), "36 1", "", *format_rtf_body(residue), "", "END", ""])


def format_prm(residue: CustomResidue) -> str:
    return "\n".join([*_title(residue, "Parameters missing from CGenFF"), "", *format_prm_body(residue), "END", ""])


def format_stream(residue: CustomResidue) -> str:
    """Stream file for the CHARMM program (``stream <name>.str`` after the CGenFF files)."""
    return "\n".join([
        *_title(residue, "Toppar stream file"),
        "",
        "read rtf card append",
        f"* Topology for {residue.name}",
        "*",
        "36 1",
        "",
        *format_rtf_body(residue),
        "",
        "END",
        "",
        "read param card flex append",
        f"* Parameters for {residue.name} by analogy",
        "*",
        "",
        *format_prm_body(residue),
        "END",
        "RETURN",
        "",
    ])


def format_pdb(residue: CustomResidue) -> str:
    out = [f"REMARK  {residue.name} {residue.geometry}; types by analogy, NOT CGenFF program output"]
    for serial, (name, element, xyz) in enumerate(
        zip(residue.atom_names, residue.elements, residue.coordinates, strict=True), start=1
    ):
        out.append(
            f"HETATM{serial:5d} {name:<4} {residue.name:<4}A{1:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{0.0:6.2f}      {residue.name:<4}{element.upper():>2}"
        )
    return "\n".join([*out, "END", ""])


def format_xyz(residue: CustomResidue) -> str:
    out = [str(len(residue.elements)), f"{residue.name} {residue.geometry}"]
    for element, xyz in zip(residue.elements, residue.coordinates, strict=True):
        out.append(f"{element} {xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f}")
    return "\n".join(out) + "\n"


def residue_report(residue: CustomResidue) -> dict[str, Any]:
    """JSON-ready report; the first key is the warning that this is not CGenFF program output."""
    by_section = {section: 0 for section in SECTION_ORDER}
    for entry in residue.missing:
        by_section[entry["section"]] += 1
    name = residue.name.lower()
    return {
        "note": NOT_CGENFF_NOTE,
        "residue": residue.name,
        "smiles": residue.smiles,
        "formula": residue.formula,
        "formal_charge": residue.formal_charge,
        "total_charge": residue.total_charge,
        "geometry": residue.geometry,
        "counts": {**residue.counts, "missing_parameters": by_section,
                   "copied_parameter_lines": sum(len(v) for v in residue.parameter_lines.values())},
        "highest_penalty": residue.highest_penalty,
        "penalty_scale": PENALTY_SCALE,
        "warnings": list(residue.warnings),
        "atoms": [
            {"name": n, "element": e, "type": t, "charge": q, "source": s}
            for n, e, t, q, s in zip(
                residue.atom_names, residue.elements, residue.types, residue.charges, residue.charge_sources,
                strict=True,
            )
        ],
        "missing_parameters": list(residue.missing),
        "files": {
            "rtf": f"{name}.rtf", "prm": f"{name}.prm", "str": f"{name}.str", "pdb": f"{name}.pdb",
            "xyz": f"{name}.xyz", "report": "report.json",
        },
    }


def write_custom_residue(residue: CustomResidue, out_dir: str | Path) -> dict[str, Path]:
    """Write ``<name>.rtf/.prm/.str/.pdb/.xyz`` (lower-case file names) and ``report.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = residue.name.lower()
    files = {
        "rtf": (out / f"{name}.rtf", format_rtf(residue)),
        "prm": (out / f"{name}.prm", format_prm(residue)),
        "str": (out / f"{name}.str", format_stream(residue)),
        "pdb": (out / f"{name}.pdb", format_pdb(residue)),
        "xyz": (out / f"{name}.xyz", format_xyz(residue)),
        "report": (out / "report.json", json.dumps(residue_report(residue), indent=2) + "\n"),
    }
    for path, text in files.values():
        path.write_text(text, encoding="utf-8")
    return {key: path for key, (path, _text) in files.items()}
