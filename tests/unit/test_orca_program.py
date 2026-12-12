"""Finding the ORCA program, the default input deck and run provenance. No ORCA binary needed."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from ase import Atoms

from karml.interfaces.qc_backends.orca_program import (
    OrcaNotFound,
    is_orca_program,
    orca_runtime_env,
    parse_orca_run_info,
    resolve_orca_executable,
)
from karml.interfaces.qc_backends.orca_qm import OrcaQMBackend, orca_available, render_orca_input


def make_executable(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def fake_orca(tmp_path: Path) -> Path:
    """A folder that looks like an ORCA installation: a compiled `orca` with module programs beside it."""
    home = tmp_path / "orca_7_0_0"
    make_executable(home / "orca_scf", b"\x7fELF....")
    (home / "lib").mkdir()
    return make_executable(home / "orca", b"\x7fELF....")


@pytest.fixture
def screen_reader(tmp_path: Path) -> Path:
    """What /usr/bin/orca is on a GNOME desktop: a Python script named orca."""
    return make_executable(tmp_path / "bin" / "orca", b"#!/usr/bin/python3\nprint('screen reader')\n")


def test_a_script_named_orca_is_rejected_with_the_reason(screen_reader: Path, fake_orca: Path):
    ok, reason = is_orca_program(screen_reader)
    assert not ok and "screen reader" in reason
    with pytest.raises(OrcaNotFound, match=r"\$ORCA"):
        resolve_orca_executable(env={}, which=lambda name: str(screen_reader))
    assert not orca_available(str(screen_reader))
    assert is_orca_program(fake_orca) == (True, "")


def test_a_compiled_program_without_orca_modules_is_rejected(tmp_path: Path):
    lonely = make_executable(tmp_path / "x" / "orca", b"\x7fELF....")
    ok, reason = is_orca_program(lonely)
    assert not ok and "module programs" in reason


def test_resolution_order_and_absolute_path(fake_orca: Path, screen_reader: Path, tmp_path: Path, monkeypatch):
    # explicit beats $ORCA beats PATH; the result is absolute
    assert resolve_orca_executable(fake_orca, env={"ORCA": str(screen_reader)}) == fake_orca.absolute()
    assert resolve_orca_executable(env={"ORCA": str(fake_orca)}, which=lambda n: str(screen_reader)) == fake_orca.absolute()
    assert resolve_orca_executable(env={}, which=lambda n: str(fake_orca)) == fake_orca.absolute()
    monkeypatch.chdir(fake_orca.parent)
    assert resolve_orca_executable("orca", env={}).is_absolute()
    # a symlink into the installation is followed when looking for the module programs
    link = tmp_path / "links" / "orca"
    link.parent.mkdir()
    link.symlink_to(fake_orca)
    assert resolve_orca_executable(link, env={}) == link.absolute()
    # what the user named is never silently replaced by something else
    with pytest.raises(OrcaNotFound, match="the given executable"):
        resolve_orca_executable(tmp_path / "absent" / "orca", env={"ORCA": str(fake_orca)}, which=lambda n: None)
    with pytest.raises(OrcaNotFound, match=r"\$ORCA"):
        resolve_orca_executable(env={"ORCA": str(screen_reader)}, which=lambda n: str(fake_orca))


def test_runtime_env_puts_orca_and_its_libraries_first(fake_orca: Path):
    env = orca_runtime_env(fake_orca, {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/opt/x"})
    home = str(fake_orca.parent)
    assert env["PATH"].split(os.pathsep) == [home, "/usr/bin"]
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [home, home + "/lib", "/opt/x"]
    assert orca_runtime_env(fake_orca, {})["LD_LIBRARY_PATH"] == os.pathsep.join([home, home + "/lib"])


def test_default_input_has_one_geometry_header_and_a_closing_star():
    water = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    lines = render_orca_input(atoms=water, charge=-1, multiplicity=2, template=None, method="PBE", basis="def2-SVP", pal=4).splitlines()
    assert lines[0] == "! PBE def2-SVP EnGrad" and lines[1] == "%pal nprocs 4 end"
    assert [ln for ln in lines if ln.startswith("*")] == ["* xyz -1 2", "*"]
    assert lines.index("*") - lines.index("* xyz -1 2") == 4          # three atoms between header and terminator
    assert "{charge}" not in "\n".join(lines)


def test_run_info_from_output_text():
    out = (
        "                         Program Version 7.0.0  -   RELEASE  -\n"
        "           ************************************************************\n"
        "           *        Program running with 8 parallel MPI-processes     *\n"
        "FINAL SINGLE POINT ENERGY       -76.123456789012\n"
        "                             ****ORCA TERMINATED NORMALLY****\n"
    )
    info = parse_orca_run_info(out)
    assert (info.version, info.nprocs, info.terminated_normally) == ("7.0.0", 8, True)
    crashed = parse_orca_run_info("Program Version 6.1.0\nORCA finished by error termination in SCF\n")
    assert (crashed.version, crashed.nprocs, crashed.terminated_normally) == ("6.1.0", None, False)
    assert parse_orca_run_info("").version is None


def test_backend_runs_the_resolved_program_with_its_environment(fake_orca: Path, monkeypatch, tmp_path: Path):
    seen: dict = {}

    def fake_run(cmd, cwd, capture_output, text, check, env):
        seen.update(cmd=cmd, env=env)
        (Path(cwd) / "job.engrad").write_text("1\n-2.9\n0.0\n0.0\n0.0\n")

        class Done:
            returncode = 0
            stdout = "Program Version 7.0.0\n****ORCA TERMINATED NORMALLY****\n"
            stderr = ""

        return Done()

    monkeypatch.setattr("karml.interfaces.qc_backends.orca_qm.subprocess.run", fake_run)
    backend = OrcaQMBackend(method="HF", basis="def2-SVP", orca_exe=str(fake_orca))
    energy, gradient = backend._run_single(Atoms("He", positions=[[0, 0, 0]]), tmp_path)
    assert energy == pytest.approx(-2.9) and gradient.shape == (1, 3)
    assert seen["cmd"] == [str(fake_orca.absolute()), "job.inp"]
    assert seen["env"]["LD_LIBRARY_PATH"].startswith(str(fake_orca.parent))
    assert backend.run_info[0].version == "7.0.0" and backend.run_info[0].terminated_normally


# --- GPU settings (ORCA 7: RI-JK only) -------------------------------------------------------

from karml.generate.sample.label_io import DEFAULT_ORCA_KEYWORDS, write_orca_inputs  # noqa: E402
from karml.generate.sample.label_io import render_orca_input as render_label_input  # noqa: E402
from karml.interfaces.qc_backends.orca_program import GPU_EXAMPLE_KEYWORDS, OrcaGpuSettingsError, orca_gpu_block  # noqa: E402


def test_gpu_block_for_an_rijk_level():
    assert orca_gpu_block(GPU_EXAMPLE_KEYWORDS) == "%method\n  UseGPU true\nend"
    assert orca_gpu_block("PBE0 def2-SVP RI-JK", '%basis\n AuxJK "def2/JKsmall"\nend') .startswith("%method")
    assert orca_gpu_block("! ROHF RIJK-MP2 def2-SVP def2/JK def2-SVP/C TightSCF EnGrad")


@pytest.mark.parametrize(
    ("keywords", "why"),
    [
        (DEFAULT_ORCA_KEYWORDS, "RIJCOSX"),                         # karml's default labelling level
        ("! PBE0 def2-SVP def2/JK", "no RI-JK"),
        ("! PBE def2-SVP RI-J def2/J", "RI-J"),
        ("! PBE0 def2-SVP RI-JK", "JK fitting basis"),
        ("! wB97X-D3 def2-SVP RI-JK def2/JK", "range-separated"),
        ("! CAM-B3LYP def2-SVP RI-JK def2/JK", "range-separated"),
    ],
)
def test_gpu_is_refused_rather_than_changing_the_level(keywords: str, why: str):
    with pytest.raises(OrcaGpuSettingsError, match=why):
        orca_gpu_block(keywords)


def test_label_inputs_with_and_without_gpu(tmp_path: Path):
    import numpy as np

    R = np.array([[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]], dtype=float)
    Z = np.array([[8, 1, 1]])
    plain = render_label_input(R[0], Z[0])
    assert "UseGPU" not in plain and plain.count("* xyz 0 1") == 1
    text = render_label_input(R[0], Z[0], keywords=GPU_EXAMPLE_KEYWORDS, gpu=True)
    assert text.index("UseGPU true") < text.index("* xyz 0 1") and text.splitlines()[0] == GPU_EXAMPLE_KEYWORDS
    # the default RIJCOSX level with --orca-gpu: refused before any file or folder is created
    with pytest.raises(OrcaGpuSettingsError):
        write_orca_inputs(tmp_path / "orca", R, Z, np.array([3]), gpu=True)
    assert not (tmp_path / "orca").exists()
    assert len(write_orca_inputs(tmp_path / "orca", R, Z, np.array([3]), keywords=GPU_EXAMPLE_KEYWORDS, gpu=True)) == 1


def test_cross_check_input_with_gpu_and_extra_keywords():
    he = Atoms("He", positions=[[0, 0, 0]])
    kw = dict(atoms=he, charge=0, multiplicity=1, method="PBE0", basis="def2-SVP", pal=8)
    lines = render_orca_input(template=None, extra_keywords="RI-JK def2/JK", gpu=True, **kw).splitlines()
    assert lines[0] == "! PBE0 def2-SVP RI-JK def2/JK EnGrad"
    assert lines[2:5] == ["%method", "  UseGPU true", "end"] and lines[-1] == "*"
    with pytest.raises(OrcaGpuSettingsError):
        render_orca_input(template=None, gpu=True, **kw)
    assert render_orca_input(template=None, **kw).splitlines()[0] == "! PBE0 def2-SVP EnGrad"
    templated = render_orca_input(template='! {method} {basis} RI-JK EnGrad\n%basis\n AuxJK "def2/JK"\nend\n{xyz}\n*\n', gpu=True, **kw)
    assert templated.index("UseGPU true") < templated.index("* xyz 0 1")


def test_run_info_reads_gpu_markers_of_orca_7():
    from karml.interfaces.qc_backends.orca_program import parse_orca_run_info

    echo = "|  2> %method\n|  3>   UseGPU true\n|  4> end\n"
    used = parse_orca_run_info(echo + "    SETTING UP GPU DATA\n   => Setting up GPU\nRIJK gradient   (SHARK) ... (ORB)GPU   => Setting up GPU\n")
    assert (used.gpu_requested, used.gpu_used, used.gpu_note) == (True, True, "GPU used for SCF and gradient")
    refused = parse_orca_run_info("WARNING: USEGPU is currently only implemented with RIJK!\n  ===> : USEGPU has been disabled\n" + echo)
    assert (refused.gpu_requested, refused.gpu_used) == (True, False) and "disabled" in refused.gpu_note
    plain = parse_orca_run_info("  * Working dir.:  /scratch/hf_gpu\n! HF def2-SVP\n")
    assert (plain.gpu_requested, plain.gpu_used, plain.gpu_note) == (False, False, None)
