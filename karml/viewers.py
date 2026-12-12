"""Launch an external terminal (TUI) molecule viewer on a structure file.

This module finds an installed terminal viewer, converts the file to extended XYZ when the
viewer cannot read its format, and hands the terminal over. A still picture that needs no
viewer and no terminal is drawn by :mod:`karml.molview_text` (``karml view FILE --text``).

Supported viewers (``tool <file>``):

- ``moltui``: XYZ and extended XYZ (trajectories, periodic cells), Molden, Cube, fchk, ORCA.
- ``asciimol``: XYZ.

A viewer needs an interactive terminal. It cannot run inside a coding-agent tool call; there
the caller gets the command to run instead (:class:`ViewerError`).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

__all__ = ["VIEWERS", "Viewer", "ViewerError", "ViewPlan", "installed_viewers", "plan_view", "launch"]


class ViewerError(RuntimeError):
    """No viewer can be started; the message says what to do."""


@dataclass(frozen=True)
class Viewer:
    name: str
    executable: str
    formats: tuple[str, ...]      # file suffixes read natively, lower case, with dot
    install: str                  # how to install it
    url: str


VIEWERS: tuple[Viewer, ...] = (
    Viewer(
        "moltui",
        "moltui",
        (".xyz", ".extxyz", ".molden", ".cube", ".cub", ".fchk", ".hess", ".gbw"),
        "uv tool install moltui   (or: pip install moltui)",
        "https://github.com/kszenes/moltui",
    ),
    Viewer("asciimol", "asciimol", (".xyz",), "uv tool install asciimol   (or: pip install asciimol)", "https://github.com/dewberryants/asciiMol"),
)


@dataclass(frozen=True)
class ViewPlan:
    viewer: Viewer
    source: Path
    frames: str | None            # ASE index string, or None for the whole file
    needs_conversion: bool        # the viewer does not read this format, or frames were selected

    @property
    def argv(self) -> tuple[str, ...]:
        """Command line when the file is read directly (the converted file replaces it otherwise)."""
        return (self.viewer.executable, str(self.source))


def installed_viewers(which: Callable[[str], str | None] = shutil.which) -> list[Viewer]:
    return [v for v in VIEWERS if which(v.executable)]


def _convert_to_extxyz(path: Path, frames: str) -> tuple[Path, int]:
    """Read ``path`` with ASE and write the selected frames as extended XYZ to a temporary file."""
    try:
        from ase.io import read, write
    except ImportError as exc:   # pragma: no cover - ase is a karml dependency
        raise ViewerError(f"{path.suffix or 'this'} files must be converted to XYZ, which needs ASE (pip install ase)") from exc
    try:
        images = read(str(path), index=frames)
    except Exception as exc:
        raise ViewerError(f"cannot read {path} with ASE: {exc}") from exc
    if not isinstance(images, list):
        images = [images]
    if not images:
        raise ViewerError(f"{path} holds no frames in the selection {frames!r}")
    handle, name = tempfile.mkstemp(prefix=f"karml-view-{path.stem}-", suffix=".xyz")
    os.close(handle)
    write(name, images, format="extxyz")
    return Path(name), len(images)


def plan_view(
    path: str | os.PathLike[str],
    *,
    viewer: str | None = None,
    frames: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> ViewPlan:
    """Choose a viewer for ``path`` and build its command line.

    ``viewer`` forces one by name. ``frames`` is an ASE index string (``":"``, ``"-1"``,
    ``"::10"``); giving it, or a format the viewer does not read, makes :func:`launch` convert
    the file to a temporary extended-XYZ file first. Planning reads and writes nothing.
    """
    source = Path(path)
    if not source.is_file():
        raise ViewerError(f"no such file: {source}")
    available = installed_viewers(which)
    if viewer is not None:
        known = {v.name: v for v in VIEWERS}
        if viewer not in known:
            raise ViewerError(f"unknown viewer {viewer!r}; expected one of {sorted(known)}")
        if known[viewer] not in available:
            raise ViewerError(f"{viewer} is not installed. Install it with: {known[viewer].install}")
        candidates = [known[viewer]]
    else:
        candidates = available
    if not candidates:
        hints = "\n".join(f"  {v.name:<9} {v.install}" for v in VIEWERS)
        raise ViewerError(f"no terminal molecule viewer is installed. Install one of:\n{hints}")
    suffix = source.suffix.lower()
    native = [v for v in candidates if suffix in v.formats]
    chosen = (native or candidates)[0]
    return ViewPlan(chosen, source, frames, needs_conversion=frames is not None or not native)


def launch(
    plan: ViewPlan,
    *,
    isatty: Callable[[], bool] | None = None,
    run: Callable[[list[str]], int] | None = None,
    on_convert: Callable[[Path, int], None] | None = None,
) -> int:
    """Run the viewer in the current terminal and return its exit code.

    The terminal is checked first, so a run without one converts nothing. A converted file is
    temporary and is removed when the viewer exits. ``on_convert(path, n_frames)`` reports it.
    """
    import subprocess
    import sys

    if isatty is None:
        isatty = lambda: sys.stdin.isatty() and sys.stdout.isatty()   # noqa: E731
    if not isatty():
        raise ViewerError(
            "a terminal viewer needs an interactive terminal. Run this in your own terminal:\n"
            f"  karml view {plan.source}\n"
            "or print a still picture here with:\n"
            f"  karml view {plan.source} --text"
        )
    if not plan.needs_conversion:
        return (run or subprocess.call)(list(plan.argv))
    converted, n_frames = _convert_to_extxyz(plan.source, plan.frames if plan.frames is not None else ":")
    try:
        if on_convert is not None:
            on_convert(converted, n_frames)
        return (run or subprocess.call)([plan.viewer.executable, str(converted)])
    finally:
        converted.unlink(missing_ok=True)
