"""``karml make-res --smiles``: parser rules, residue by analogy, files written, CHARMM build."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from karml.cli.make.make_res import build_parser, validate_args

LSD_SMILES = "CCN(CC)C(=O)[C@H]1CN([C@@H]2CC3=CNC4=CC=CC(=C34)C2=C1)C"
LSD_PROTOTYPE = Path(__file__).resolve().parents[2] / "examples" / "lsd_dimer" / "lsd.rtf"


def _run(monkeypatch, *argv: str) -> int:
    from karml.cli.misc import make_res_cli

    monkeypatch.setattr(sys, "argv", ["karml make-res", *argv])
    return make_res_cli.main()


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--smiles", "CCO"],  # no --name
        ["--res", "ACO", "--smiles", "CCO", "--name", "ETX"],
        ["--res", "ACO", "--build"],
        ["--res", "ACO", "--name", "ACO2"],
        ["--res", "ACO", "--out", "x"],
        ["--list-residues", "--smiles", "CCO"],
    ],
)
def test_parser_refuses_flag_combinations_that_make_no_sense(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        validate_args(build_parser().parse_args(argv))
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--res", "ACO"], ["--list-residues"], ["--smiles", "CCO", "--name", "ETX", "--build"]])
def test_parser_accepts_the_three_ways_to_call_it(argv):
    validate_args(build_parser().parse_args(argv))


def test_existing_cgenff_residues_get_their_own_types_back():
    pytest.importorskip("rdkit")
    from karml.interfaces import cgenff_analogy as analogy

    library = analogy.load_cgenff_library()
    for name in ("ACO", "BENZ", "ETOH", "PHEN", "DMPR", "EIND"):
        result = analogy.retype_cgenff_residue(name, library=library)
        assert result["error"] is None, name
        assert result["mismatches"] == [], name


@pytest.mark.parametrize(
    ("smiles", "charge"),
    [("CC(=O)Nc1ccc(O)cc1", 0), ("CC(=O)[O-]", -1), ("C[NH3+]", 1), (LSD_SMILES, 0)],
)
def test_charges_add_up_to_the_formal_charge(smiles, charge):
    pytest.importorskip("rdkit")
    from karml.interfaces import cgenff_analogy as analogy

    residue = analogy.build_custom_residue(smiles, "XTST")
    assert residue.formal_charge == charge
    assert sum(round(q * 100) for q in residue.charges) == charge * 100


def test_lsd_gets_the_atom_types_of_the_hand_made_prototype():
    pytest.importorskip("rdkit")
    from karml.interfaces import cgenff_analogy as analogy

    residue = analogy.build_custom_residue(LSD_SMILES, "LSD")
    by_hand = {
        words[1]: words[2]
        for words in (line.split() for line in LSD_PROTOTYPE.read_text().splitlines())
        if words[:1] == ["ATOM"]
    }
    assert dict(zip(residue.atom_names, residue.types, strict=True)) == by_hand
    assert residue.counts == {"atoms": 49, "bonds": 52, "angles": 96, "dihedrals": 142, "impropers": 1}
    missing = [entry["section"] for entry in residue.missing]
    assert (missing.count("BONDS"), missing.count("ANGLES"), missing.count("DIHEDRALS")) == (2, 13, 39)


def test_smiles_writes_only_under_out_and_says_how_to_register(tmp_path, monkeypatch, capsys):
    pytest.importorskip("rdkit")
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, "--smiles", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "--name", "CAFF", "--out", "caffeine") == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["caffeine"]
    assert sorted(path.name for path in (tmp_path / "caffeine").iterdir()) == [
        "caff.pdb", "caff.prm", "caff.rtf", "caff.str", "caff.xyz", "report.json",
    ]
    report = json.loads((tmp_path / "caffeine" / "report.json").read_text())
    assert report["formula"] == "C8H10N4O2"
    assert report["total_charge"] == 0
    assert report["note"].startswith("NOT output of the CGenFF program")
    said = capsys.readouterr().out
    assert "NOT output of the CGenFF program" in said
    assert f"export KARML_CGENFF_EXTRA_RTF={tmp_path / 'caffeine' / 'caff.rtf'}" in said
    assert f"export KARML_CGENFF_EXTRA_PRM={tmp_path / 'caffeine' / 'caff.prm'}" in said


def test_default_out_is_the_residue_name_in_lower_case(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, "--smiles", "CCO", "--name", "ETX") == 0
    assert (tmp_path / "etx" / "etx.rtf").is_file()


@pytest.mark.parametrize(
    ("smiles", "name", "why"),
    [
        ("C[Si](C)(C)C", "TMS", "Element Si"),  # an element the rules do not cover
        ("CCO", "ACO", "ACO"),  # a name CGenFF already has
        ("not a smiles", "XXX", ""),
    ],
)
def test_what_cannot_be_made_fails_with_one_line_and_writes_nothing(tmp_path, monkeypatch, capsys, smiles, name, why):
    pytest.importorskip("rdkit")
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, "--smiles", smiles, "--name", name) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and why in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.pycharmm
def test_build_runs_charmm_and_lowers_the_energy(tmp_path, monkeypatch, capsys):
    pytest.importorskip("rdkit")
    pytest.importorskip("pycharmm")
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, "--smiles", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "--name", "CAFF", "--build") == 0
    assert (tmp_path / "caff" / "caff.psf").is_file()
    assert (tmp_path / "caff" / "caff_min.pdb").is_file()
    line = next(text for text in capsys.readouterr().out.splitlines() if text.startswith("CHARMM: 24 atoms"))
    numbers = [float(word) for word in line.replace(",", " ").split() if word.replace(".", "").replace("-", "").isdigit()]
    assert numbers[-1] < numbers[-2]


@pytest.mark.pycharmm
def test_res_finds_a_residue_registered_with_the_printed_export_lines(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    pytest.importorskip("pycharmm")
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, "--smiles", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "--name", "CAFF") == 0
    monkeypatch.setenv("KARML_CGENFF_EXTRA_RTF", str(tmp_path / "caff" / "caff.rtf"))
    monkeypatch.setenv("KARML_CGENFF_EXTRA_PRM", str(tmp_path / "caff" / "caff.prm"))
    assert _run(monkeypatch, "--res", "CAFF") == 0
    assert len((tmp_path / "xyz" / "caff.xyz").read_text().splitlines()) == 24 + 2
    # and a second --build with the files already registered does not read them twice into an error
    assert _run(monkeypatch, "--smiles", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "--name", "CAFF", "--build") == 0
