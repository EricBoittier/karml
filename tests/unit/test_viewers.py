"""Terminal viewer launcher: selection, conversion and the no-terminal failure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from karml.cli import view as cli
from karml.cli.commands_help import commands_main
from karml.cli.registry import KARML_COMMANDS
from karml.viewers import ViewerError, launch, plan_view

XYZ = "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"


def only(*names):
    return lambda exe: f"/usr/bin/{exe}" if exe in names else None


def test_native_format_goes_straight_to_the_first_installed_viewer(tmp_path: Path):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    plan = plan_view(f, which=only("moltui", "asciimol"))
    assert plan.argv == ("moltui", str(f)) and not plan.needs_conversion
    assert plan_view(f, which=only("asciimol")).viewer.name == "asciimol"
    assert plan_view(f, viewer="asciimol", which=only("moltui", "asciimol")).argv[0] == "asciimol"


def test_missing_viewer_or_file_says_what_to_do(tmp_path: Path):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    with pytest.raises(ViewerError, match="uv tool install moltui"):
        plan_view(f, which=only())
    with pytest.raises(ViewerError, match="asciimol is not installed"):
        plan_view(f, viewer="asciimol", which=only("moltui"))
    with pytest.raises(ViewerError, match="no such file"):
        plan_view(tmp_path / "absent.xyz", which=only("moltui"))


def test_other_formats_and_frame_selections_are_converted(tmp_path: Path):
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.io import read, write

    pdb = tmp_path / "w.pdb"
    frames = [Atoms("OH2", positions=[[0, 0, 0], [0.96 + 0.01 * i, 0, 0], [-0.24, 0.93, 0]]) for i in range(4)]
    write(str(pdb), frames)
    plan = plan_view(pdb, which=only("moltui"))
    assert plan.needs_conversion and plan.frames is None
    seen: dict = {}

    def run(argv: list[str]) -> int:
        seen["argv"] = argv
        seen["frames"] = len(read(argv[1], index=":"))     # the viewer gets a readable extended-XYZ file
        return 0

    assert launch(plan, isatty=lambda: True, run=run, on_convert=lambda path, n: seen.update(reported=n)) == 0
    assert seen["argv"][0] == "moltui" and seen["argv"][1].endswith(".xyz")
    assert seen["frames"] == 4 and seen["reported"] == 4
    assert not Path(seen["argv"][1]).exists()                # the temporary file is removed afterwards

    launch(plan_view(pdb, frames="::2", which=only("moltui")), isatty=lambda: True, run=run)
    assert seen["frames"] == 2
    # a selection also converts a format the viewer reads
    xyz = tmp_path / "w.xyz"
    xyz.write_text(XYZ)
    assert plan_view(xyz, frames="-1", which=only("moltui")).needs_conversion


def test_without_a_terminal_nothing_is_converted(tmp_path: Path, monkeypatch):
    pdb = tmp_path / "w.pdb"
    pdb.write_text("not read at all\n")
    monkeypatch.setattr("karml.viewers._convert_to_extxyz", lambda *a: pytest.fail("converted without a terminal"))
    with pytest.raises(ViewerError, match="interactive terminal"):
        launch(plan_view(pdb, which=only("moltui")), isatty=lambda: False)


def test_no_terminal_is_an_error_with_the_command_to_run(tmp_path: Path, capsys, monkeypatch):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    with pytest.raises(ViewerError, match=f"karml view {f}"):
        launch(plan_view(f, which=only("moltui")), isatty=lambda: False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("karml.viewers.shutil.which", only("moltui"))
    assert cli.main([str(f), "--print-command"]) == 0
    assert capsys.readouterr().out.strip() == f"moltui {f}"


def test_commands_json_lists_every_grouped_command(capsys):
    assert commands_main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    names = [c["name"] for g in data["groups"] for c in g["commands"]]
    assert {"view", "reference", "install-skills", "vpt2"} <= set(names)
    assert set(names) <= set(KARML_COMMANDS) and all(c["summary"] for g in data["groups"] for c in g["commands"])


# --- text pictures (karml.molview_text, `karml view --text`) ---------------------------------------------

np = pytest.importorskip("numpy")
pytest.importorskip("ase")

from karml.molview_text import (  # noqa: E402
    _bonds,
    _covalent_radii,
    count_molecules,
    describe,
    load_frame,
    render_cells,
    render_text,
    to_ansi,
)

WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
# glycine-like chain, not symmetric under a quarter turn: N-C-C(=O)-O
CHAIN = (
    ["N", "C", "C", "O", "O", "H", "H"],
    [[-1.9, 0.3, 0.2], [-0.6, -0.3, 0.0], [0.6, 0.6, -0.1], [0.5, 1.8, 0.4], [1.8, 0.0, -0.7], [-2.1, 0.9, -0.6], [-0.7, -1.0, 0.9]],
)
JSON_KEYS = {"file", "frame", "n_frames", "n_atoms", "formula", "width", "height", "yaw", "pitch", "text", "color_by", "n_molecules", "rows"}
WATER_DIMER = (WATER[0] * 2, WATER[1] + [[x + 3.0, y, z] for x, y, z in WATER[1]])


def is_braille(ch: str) -> bool:
    return 0x2800 < ord(ch) <= 0x28FF


def assert_shape(text: str, width: int, height: int) -> None:
    lines = text.split("\n")
    assert len(lines) == height and {len(line) for line in lines} == {width}
    assert "⠀" not in text                      # a blank cell is a space


def test_picture_has_the_requested_shape_and_is_deterministic():
    for width, height in ((72, 28), (44, 18), (7, 3), (1, 1)):
        assert_shape(render_text(*CHAIN, width=width, height=height), width, height)
    assert render_text(*CHAIN) == render_text(*CHAIN)
    assert_shape(render_text([], np.zeros((0, 3))), 72, 28)
    with pytest.raises(ValueError):
        render_text(*WATER, width=0)
    with pytest.raises(ValueError):
        render_text(["O"], WATER[1])


def test_water_is_drawn_with_braille_dots_and_an_oxygen_letter():
    text = render_text(*WATER)
    assert sum(is_braille(ch) for ch in text) > 10
    assert text.count("O") == 1 and "H" not in text
    plain = render_text(*WATER, labels=False)
    assert "O" not in plain and any(is_braille(ch) for ch in plain)
    assert {ch for ch in plain} <= {" ", "\n"} | {chr(c) for c in range(0x2801, 0x2900)}


def test_labels_mark_heteroatoms_and_never_carbon():
    text = render_text(*CHAIN)
    assert text.count("N") == 1 and text.count("O") == 2 and "C" not in text and "H" not in text
    # two-letter symbols are written in full when the next cell is free
    assert "Cl" in render_text(["C", "Cl"], [[0, 0, 0], [1.8, 0, 0]])
    # of two atoms on one cell the nearer one is written
    stacked = (["N", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    assert "O" in render_text(*stacked) and "N" not in render_text(*stacked)
    assert "N" in render_text(*stacked, yaw=180) and "O" not in render_text(*stacked, yaw=180)
    # a two-letter symbol is never cut to one letter: at the right edge it moves one cell left
    edge = render_text(["C", "C", "Cl"], [[-3.0, 0, 0], [-1.5, 0, 0], [0, 0, 0]], width=20, height=6, yaw=0)
    assert any(line.rstrip().endswith("Cl") for line in edge.split("\n"))
    assert "C" not in render_text(["Cl"], [[0, 0, 0]], width=1, height=1)


def test_rotation_changes_the_picture():
    front = render_text(*CHAIN)
    assert render_text(*CHAIN, yaw=90) != front
    assert render_text(*CHAIN, pitch=90) != front
    assert render_text(*CHAIN, yaw=360) == front


def test_a_flat_molecule_is_shown_face_on_unless_alignment_is_off():
    ring = [[1.4 * np.cos(a), 0.0, 1.4 * np.sin(a)] for a in np.arange(6) * np.pi / 3]     # benzene carbons in the xz plane
    face = render_text(["C"] * 6, ring, align=True)
    edge = render_text(["C"] * 6, ring)
    assert sum(bool(line.strip()) for line in face.split("\n")) > 10      # a hexagon fills many lines
    assert sum(bool(line.strip()) for line in edge.split("\n")) <= 2      # seen from the side it is one line
    # small noise in the positions does not turn the face-on picture over
    rng = np.random.default_rng(3)
    lopsided = ["N"] + ["C"] * 5

    def where_is_n(positions) -> tuple[int, int]:
        lines = render_text(lopsided, positions, align=True).split("\n")
        return next((row, line.index("N")) for row, line in enumerate(lines) if "N" in line)

    cells = {where_is_n(np.array(ring) + rng.normal(scale=0.03, size=(6, 3))) for _ in range(20)}
    rows, cols = {r for r, _ in cells}, {c for _, c in cells}
    assert max(rows) - min(rows) <= 2 and max(cols) - min(cols) <= 3


def test_a_bond_has_a_gap_where_it_passes_behind_a_nearer_one():
    def dots(text: str) -> int:
        return sum(bin(ord(ch) - 0x2800).count("1") for ch in text if is_braille(ch))

    # two crossing bonds at different depths
    back = (["C", "C"], [[-0.7, 0.0, -2.0], [0.7, 0.0, -2.0]])
    front = (["C", "C"], [[0.0, -0.7, 0.0], [0.0, 0.7, 0.0]])
    both = (back[0] + front[0], back[1] + front[1])
    crossed = dots(render_text(*both, width=40, height=20))
    same_depth = (both[0], [[x, y, 0.0] for x, y, _z in both[1]])
    flat = dots(render_text(*same_depth, width=40, height=20))
    assert crossed < flat


def test_degenerate_shapes_render(tmp_path: Path):
    for symbols, positions in (
        (["Ar"], [[1.0, 2.0, 3.0]]),
        (["H", "H"], [[0, 0, 0], [0, 0, 0.74]]),                       # along the viewing axis
        (["O", "C", "O"], [[0, 0, -1.16], [0, 0, 0], [0, 0, 1.16]]),   # collinear
        (["C", "C"], [[0, 0, 0], [0, 0, 0]]),                          # coincident
        (["X", "C"], [[0, 0, 0], [1, 0, 0]]),                          # unknown element
    ):
        for yaw in (0, 37):
            assert_shape(render_text(symbols, positions, yaw=yaw, pitch=yaw / 2), 72, 28)
    # a collinear molecule along the viewing axis is one atom wide; aligned, it is laid across the picture
    co2 = (["O", "C", "O"], [[0, 0, -1.16], [0, 0, 0], [0, 0, 1.16]])
    assert render_text(*co2).count("O") == 1 and render_text(*co2, align=True).count("O") == 2


def test_large_boxes_use_the_cell_grid_and_find_the_same_bonds(monkeypatch):
    rng = np.random.default_rng(7)
    symbols = list(rng.choice(["O", "H", "H", "C", "I"], 900))
    positions = rng.random((900, 3)) * 21.0
    radii = _covalent_radii(symbols)
    direct = _bonds(positions, radii)
    monkeypatch.setattr("karml.molview_text.GRID_ABOVE", 0)
    assert len(direct) > 100 and np.array_equal(_bonds(positions, radii), direct)
    monkeypatch.undo()
    many = rng.random((2400, 3)) * 29.0
    assert_shape(render_text(["O", "H", "H"] * 800, many), 72, 28)


def test_formula_is_in_hill_order():
    assert describe(["H", "O", "H"]) == "H2O"
    assert describe(["O", "C", "H", "H", "N", "C", "H"]) == "C2H3NO"
    assert describe(["Cl", "Na"]) == "ClNa" and describe([]) == ""


def write_trajectory(path: Path, n: int = 3) -> None:
    from ase import Atoms
    from ase.io import write

    # frame k has k + 3 atoms, so the frame that was read can be told from the atom count
    frames = [Atoms("OH2" + "N" * k, positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]] + [[2.0 + i, 1, 0] for i in range(k)]) for k in range(n)]
    write(str(path), frames, format="extxyz")


def test_load_frame_picks_frames_and_reports_bad_input(tmp_path: Path):
    traj = tmp_path / "t.extxyz"
    write_trajectory(traj)
    symbols, positions, n_frames = load_frame(traj)
    assert symbols == ["O", "H", "H"] and positions.shape == (3, 3) and n_frames == 3
    assert len(load_frame(traj, 2)[0]) == 5 and len(load_frame(traj, -1)[0]) == 5 and len(load_frame(traj, -3)[0]) == 3
    for bad in (3, -4):
        with pytest.raises(ViewerError, match="out of range.*3 frame"):
            load_frame(traj, bad)
    with pytest.raises(ViewerError, match="no such file"):
        load_frame(tmp_path / "absent.xyz")
    junk = tmp_path / "junk.xyz"
    junk.write_text("this is not a structure\n")
    with pytest.raises(ViewerError, match="cannot read"):
        load_frame(junk)
    unknown = tmp_path / "data.nosuchformat"
    unknown.write_text("1 2 3\n")
    with pytest.raises(ViewerError, match="cannot read"):
        load_frame(unknown)


def test_cli_text_prints_only_the_picture_without_viewer_or_terminal(tmp_path: Path, capsys, monkeypatch):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    monkeypatch.setattr("karml.viewers.shutil.which", only())                # no viewer installed
    monkeypatch.setattr("karml.viewers.launch", lambda *a, **k: pytest.fail("launched a viewer"))
    assert cli.main([str(f), "--text"]) == 0
    out = capsys.readouterr().out
    assert out.endswith("\n") and out[:-1] == render_text(*WATER)
    assert_shape(out[:-1], 72, 28)
    assert cli.main([str(f), "--text", "--width", "30", "--height", "9", "--yaw", "40", "--pitch", "-15", "--no-labels"]) == 0
    out = capsys.readouterr().out[:-1]
    assert_shape(out, 30, 9)
    assert out == render_text(*WATER, width=30, height=9, yaw=40, pitch=-15, labels=False)
    assert cli.main([str(f), "--text", "--align", "--yaw", "90"]) == 0
    assert capsys.readouterr().out[:-1] == render_text(*WATER, align=True, yaw=90)


def test_cli_text_json_contract(tmp_path: Path, capsys):
    traj = tmp_path / "t.extxyz"
    write_trajectory(traj)
    assert cli.main([str(traj), "--text", "--json", "--frame", "-1", "--width", "40", "--height", "12", "--yaw", "30"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "\x1b" not in out                         # one plain line
    data = json.loads(out)
    assert set(data) == JSON_KEYS
    assert data["file"] == str(traj) and data["frame"] == 2 and data["n_frames"] == 3 and data["n_atoms"] == 5
    assert data["formula"] == "H2N2O" and (data["width"], data["height"]) == (40, 12)
    assert data["yaw"] == 30.0 and data["pitch"] == 0.0 and isinstance(data["yaw"], float) and isinstance(data["pitch"], float)
    assert_shape(data["text"], 40, 12)
    assert data["text"] == render_text(*load_frame(traj, 2)[:2], width=40, height=12, yaw=30)
    assert cli.main([str(traj), "--text", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["frame"] == 0 and first["n_atoms"] == 3 and first["formula"] == "H2O"
    # the coloured runs spell the same picture; one molecule is coloured by element
    assert first["color_by"] == "element" and first["n_molecules"] == 1 and "\x1b" not in first["text"]
    assert ["".join(text for text, _colour in row) for row in first["rows"]] == first["text"].split("\n")
    assert {colour for row in first["rows"] for text, colour in row if "O" in text} == {"red"}
    assert data["n_molecules"] == 2 and data["color_by"] == "molecule"       # water and the two N atoms, 1 A apart
    assert cli.main([str(traj), "--json", "--frame", "2", "--color-by", "none"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert plain["color_by"] == "none" and {run[1] for row in plain["rows"] for run in row} == {None}


def test_cells_are_coloured_by_element_or_by_molecule():
    names = {"red", "green", "yellow", "blue", "magenta", "cyan", "white", None}
    for color_by in ("auto", "element", "molecule", "none"):
        for system in (WATER, WATER_DIMER, CHAIN):
            rows = render_cells(*system, color_by=color_by, yaw=20)
            assert "\n".join("".join(text for text, _c in row) for row in rows) == render_text(*system, yaw=20)
            assert {c for row in rows for _text, c in row} <= names
            assert all(a[1] != b[1] for row in rows for a, b in zip(row, row[1:]))      # runs are merged
    assert count_molecules(*WATER) == 1 and count_molecules(*WATER_DIMER) == 2 and count_molecules([], []) == 0

    def colours(rows) -> set:
        return {c for row in rows for _text, c in row} - {None}

    assert colours(render_cells(*WATER_DIMER)) == {"cyan", "yellow"}                    # auto: two molecules
    assert colours(render_cells(*WATER_DIMER, color_by="molecule")) == {"cyan", "yellow"}
    assert colours(render_cells(*WATER)) == {"red"} and colours(render_cells(*WATER, color_by="molecule")) == {"cyan"}
    assert colours(render_cells(*WATER, color_by="none")) == set()
    # by element the letters carry the colour of their element, and carbon keeps the default
    runs = [run for row in render_cells(*CHAIN, color_by="element") for run in row]
    assert {c for text, c in runs if "O" in text} == {"red"} and {c for text, c in runs if "N" in text} == {"blue"}
    halide = [run for row in render_cells(["C", "Cl", "S", "P"], [[0, 0, 0], [1.8, 0, 0], [-1.8, 0, 0], [0, 1.8, 0]]) for run in row]
    assert {c for text, c in halide if "Cl" in text} == {"green"} and {c for text, c in halide if "S" in text} == {"yellow"}
    assert {c for text, c in halide if "P" in text} == {"magenta"}
    assert colours(render_cells(["C", "C", "H"], [[0, 0, 0], [1.5, 0, 0], [-1, 0, 0]], color_by="element")) == set()
    # the first water is cyan (left), the second yellow (right)
    left = [c for row in render_cells(*WATER_DIMER) for text, c in row if "O" in text]
    assert left == ["cyan", "yellow"]
    with pytest.raises(ValueError, match="color_by"):
        render_cells(*WATER, color_by="rainbow")
    assert to_ansi([[("ab", None), ("O", "red")], [(" ", None)]]) == "ab\x1b[31mO\x1b[0m\n "


def test_cli_colour_codes_only_when_asked(tmp_path: Path, capsys, monkeypatch):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    assert cli.main([str(f), "--text", "--color", "never"]) == 0
    never = capsys.readouterr().out
    assert "\x1b" not in never and never[:-1] == render_text(*WATER)
    assert cli.main([str(f), "--text"]) == 0                                  # auto: captured output is not a terminal
    assert capsys.readouterr().out == never
    import re

    assert cli.main([str(f), "--text", "--color", "always"]) == 0
    always = capsys.readouterr().out
    assert re.search("\x1b\\[31m[^\x1b]*O[^\x1b]*\x1b\\[0m", always)
    assert re.sub("\x1b\\[[0-9]+m", "", always) == never
    assert cli.main([str(f), "--text", "--color", "always", "--color-by", "molecule"]) == 0
    assert "\x1b[36m" in capsys.readouterr().out
    assert cli.main([str(f), "--text", "--color", "always", "--color-by", "none"]) == 0
    assert capsys.readouterr().out == never
    # auto on a terminal: colour unless NO_COLOR is set
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert cli.main([str(f), "--text"]) == 0
    assert "\x1b[31m" in capsys.readouterr().out
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.main([str(f), "--text"]) == 0
    assert "\x1b" not in capsys.readouterr().out


def test_cli_text_errors_exit_2(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    traj = tmp_path / "t.extxyz"
    write_trajectory(traj)
    for argv, message in (
        ([str(tmp_path / "absent.xyz"), "--text"], "no such file"),
        ([str(traj), "--text", "--frame", "7"], "out of range"),
        ([str(traj), "--text", "--width", "0"], "at least 1"),
        ([str(traj), "--text", "--frames", "::2"], "--frame N"),
    ):
        assert cli.main(argv) == 2
        captured = capsys.readouterr()
        assert message in " ".join((captured.out + captured.err).split())
        assert cli.main(argv + ["--json"]) == 2
        data = json.loads(capsys.readouterr().out)
        assert set(data) == {"status", "message"} and data["status"] == "error" and message in data["message"]
    assert cli.main(["--text", "--json"]) == 2                                # no file: still one JSON object
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_view_parser_builds_without_numpy_or_ase():
    import subprocess
    import sys

    code = "import sys; from karml.cli.view import build_parser; build_parser(); print(sorted(m for m in ('numpy', 'ase') if m in sys.modules))"
    repo = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=repo)
    assert done.stdout.strip() == "[]"
