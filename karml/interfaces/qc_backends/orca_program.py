"""Find the ORCA quantum chemistry program and read what a run reports about itself.

``orca`` on ``PATH`` is not a safe default: on many Linux desktops ``/usr/bin/orca`` is the
GNOME screen reader. :func:`resolve_orca_executable` therefore checks that the file it
returns is an ORCA installation (a compiled program with ORCA's module programs beside it)
and returns an absolute path, which ORCA itself requires for parallel runs.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping

__all__ = [
    "GPU_EXAMPLE_KEYWORDS",
    "OrcaGpuSettingsError",
    "OrcaNotFound",
    "OrcaRunInfo",
    "is_orca_program",
    "orca_gpu_block",
    "orca_runtime_env",
    "parse_orca_run_info",
    "resolve_orca_executable",
]

# Module programs that every ORCA 5, 6 and 7 installation ships beside ``orca``.
_SIBLINGS = ("orca_gtoint", "orca_scf", "orca_leanscf", "orca_grad", "orca_util")
_ELF_MAGIC = b"\x7fELF"
_VERSION = re.compile(r"Program Version\s+(\d+\.\d+(?:\.\d+)?)")
_NPROCS = re.compile(r"running with\s+(\d+)\s+parallel MPI-processes", re.IGNORECASE)


# A level that ORCA 7 can run on the GPU: RI-JK with a JK fitting basis. It is NOT the same
# level as RIJCOSX; data labelled with one must not be mixed with data labelled with the other.
GPU_EXAMPLE_KEYWORDS = "! RI-MP2 def2-TZVP def2-TZVP/C def2/JK RI-JK TightSCF EnGrad"

_GPU_BLOCK = "%method\n  UseGPU true\nend"
# Approximations for the Fock matrix that the GPU path does not cover (ORCA 7.0 manual, "GPU":
# "supported for SCF methods using RIJK only (not RIJ methods)").
_NOT_RIJK = ("RIJCOSX", "RIJONX", "RIJDX", "RI-J", "RIJ", "NORI", "NOCOSX", "COSX", "COSX26")
# Range-separated hybrids: the manual warns that with UseGPU "the energies are not correct".
_RANGE_SEPARATED = re.compile(
    r"^(?:W|ω)B97|^CAM-|^LC-|^LRC-|^RSX-|^LC_|^(?:W|ω)PBE|^(?:W|ω)R2SCAN|^HSE|^N12-SX|^MN12-SX|^M11$", re.IGNORECASE
)


class OrcaGpuSettingsError(ValueError):
    """The requested ORCA level cannot run on the GPU as written; nothing is changed silently."""


def orca_gpu_block(keywords: str, blocks: str = "") -> str:
    """Return the ``%method`` block that switches ORCA 7's GPU path on, after checking the level.

    ORCA 7.0 uses the GPU (through NVIDIA cuEST) only for the Coulomb and exchange matrices in
    the RI-JK approximation, and for their gradient. This function refuses instead of editing
    the level of theory, because swapping RIJCOSX for RI-JK changes the numbers:

    - the simple-input line must contain ``RI-JK`` (or ``RIJK``), and none of RIJCOSX / RI-J / NORI;
    - a JK fitting basis must be given (a ``.../JK`` keyword, or ``AUXJK`` in ``blocks``);
    - range-separated hybrids are refused: ORCA 7.0 documents wrong energies for them on the GPU.

    ``keywords`` is the simple-input line (with or without the leading ``!``); ``blocks`` is any
    further input text that is searched for ``AUXJK``.
    """
    tokens = [t for t in keywords.replace("!", " ").split() if t]
    upper = [t.upper() for t in tokens]
    problems = []
    if not any(t in ("RI-JK", "RIJK") or t.startswith("RIJK-") for t in upper):
        problems.append("the keyword line has no RI-JK (ORCA 7 uses the GPU for RI-JK only)")
    clash = [t for t, u in zip(tokens, upper) if u in _NOT_RIJK]
    if clash:
        problems.append(f"{', '.join(clash)} selects a Fock-matrix approximation that does not run on the GPU")
    if not any(u.endswith("/JK") or u.endswith("/JKSMALL") for u in upper) and "AUXJK" not in blocks.upper():
        problems.append('no JK fitting basis (add e.g. def2/JK, or AUXJK "def2/JK" in a %basis block)')
    bad = [t for t in tokens if _RANGE_SEPARATED.search(t)]
    if bad:
        problems.append(f"{', '.join(bad)} is range-separated; ORCA 7.0 documents incorrect energies for these with UseGPU")
    if problems:
        raise OrcaGpuSettingsError(
            "ORCA GPU run refused: " + "; ".join(problems) + ". Changing the approximation changes the level of theory, "
            f"so it is not done for you. A GPU-capable line looks like: {GPU_EXAMPLE_KEYWORDS}"
        )
    return _GPU_BLOCK


class OrcaNotFound(RuntimeError):
    """No usable ORCA program; the message says what was tried and how to fix it."""


def is_orca_program(path: Path) -> tuple[bool, str]:
    """Whether ``path`` is the ORCA program, and the reason when it is not."""
    if not path.is_file():
        return False, "no such file"
    if not os.access(path, os.X_OK):
        return False, "not executable"
    real = path.resolve()
    try:
        with real.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        return False, f"cannot be read ({exc})"
    if magic != _ELF_MAGIC:
        return False, "it is a script, not the ORCA program (on Linux desktops `orca` is often the GNOME screen reader)"
    if not any((real.parent / name).exists() for name in _SIBLINGS):
        return False, f"its folder {real.parent} holds none of ORCA's module programs ({', '.join(_SIBLINGS[:3])}, ...)"
    return True, ""


def resolve_orca_executable(
    explicit: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> Path:
    """Absolute path of the ORCA program.

    Tried in order: ``explicit``, the ``ORCA`` environment variable, ``orca`` on ``PATH``.
    The first one that is set decides: if it is not ORCA, this raises instead of falling
    through to another program the user did not name.
    """
    env = os.environ if env is None else env
    if explicit:
        source, name = "the given executable", str(explicit)
    elif env.get("ORCA"):
        source, name = "$ORCA", env["ORCA"]
    else:
        source, name = "`orca` on PATH", "orca"
    candidate = Path(name).expanduser()
    if not candidate.is_file():
        found = which(name)
        if found is None:
            raise OrcaNotFound(f"ORCA not found ({source}: {name}). Set $ORCA to the full path of the orca program.")
        candidate = Path(found)
    ok, reason = is_orca_program(candidate)
    if not ok:
        raise OrcaNotFound(f"{candidate} ({source}) is not usable as ORCA: {reason}. Set $ORCA to the full path of the orca program.")
    return candidate.absolute()


def orca_runtime_env(exe: Path, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for running ``exe``: its folder on ``PATH`` and its libraries on ``LD_LIBRARY_PATH``.

    ORCA starts its module programs by name and loads the shared libraries shipped in
    ``<orca>/lib``; both must be found without the user having exported anything.
    """
    out = dict(os.environ if env is None else env)
    home = exe.resolve().parent
    out["PATH"] = os.pathsep.join([str(home), out.get("PATH", "")]).rstrip(os.pathsep)
    libs = [str(home), str(home / "lib")] if (home / "lib").is_dir() else [str(home)]
    out["LD_LIBRARY_PATH"] = os.pathsep.join([*libs, out.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    return out


@dataclass(frozen=True)
class OrcaRunInfo:
    """What an ORCA output file says about the run, for provenance records."""

    version: str | None           # "7.0.0"
    nprocs: int | None            # MPI processes ORCA reports, None when not printed (serial)
    terminated_normally: bool
    gpu_requested: bool | None = None   # the input echo contains UseGPU true
    gpu_used: bool | None = None
    gpu_note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_GPU_REQUEST = re.compile(r"^\|\s*\d+>\s*UseGPU\s+true", re.IGNORECASE | re.MULTILINE)
_GPU_GRADIENT = re.compile(r"RIJK gradient.*GPU")


def parse_orca_run_info(text: str) -> OrcaRunInfo:
    """Version, process count and normal termination from ORCA output text."""
    version = _VERSION.search(text)
    nprocs = _NPROCS.search(text)
    # GPU markers as printed by ORCA 7.0.0 (observed, not documented): the input echo shows the
    # request, "USEGPU has been disabled" a refusal, "SETTING UP GPU DATA" the SCF on the GPU
    # and "RIJK gradient ... GPU" the gradient on the GPU.
    requested = bool(_GPU_REQUEST.search(text))
    disabled = "USEGPU has been disabled" in text
    scf_gpu = "SETTING UP GPU DATA" in text
    grad_gpu = bool(_GPU_GRADIENT.search(text))
    note = None
    if disabled:
        note = "ORCA disabled UseGPU: only implemented with RI-JK"
    elif scf_gpu or grad_gpu:
        note = "GPU used for " + " and ".join(n for n, on in (("SCF", scf_gpu), ("gradient", grad_gpu)) if on)
    elif requested:
        note = "UseGPU requested but the output shows no GPU set-up"
    return OrcaRunInfo(
        version=version.group(1) if version else None,
        nprocs=int(nprocs.group(1)) if nprocs else None,
        terminated_normally="ORCA TERMINATED NORMALLY" in text,
        gpu_requested=requested,
        gpu_used=(scf_gpu or grad_gpu) and not disabled,
        gpu_note=note,
    )
