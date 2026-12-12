"""Draw a molecule as text: braille dots for bonds and atoms, letters for heteroatoms.

This is a still picture for places without an interactive terminal (a side panel, a log, a
coding-agent tool call). :func:`render_text` returns ``height`` lines of ``width`` characters.

How the picture is made:

- The positions are rotated (yaw about the vertical axis, then pitch about the horizontal
  axis) and projected orthographically; x of the file points right, y up and z at the viewer.
  On request (``align=True``) a flat or flattish molecule is first turned to face the viewer
  (see :func:`_face_on`), so that rings look like rings whatever the axes of the file are. A braille character holds 2 x 4 dots and a terminal
  cell is about twice as tall as wide, so the dots form a square grid of ``2 * width`` by
  ``4 * height`` and one scale serves both directions.
- Bonds (distance below 1.25 times the sum of the covalent radii, no periodic images) are
  lines; atoms are filled discs whose radius grows with the covalent radius.
- Every dot keeps the depth of the nearest thing drawn on it. Each atom and bond also has a
  slightly wider outline; a dot that lies inside the outline of something clearly nearer is
  left blank. This leaves a gap in a bond where it passes behind an atom or another bond.
- With labels, the cell at the centre of each visible atom other than C and H shows its
  symbol. A two-letter symbol takes the next cell too (or the one before); when neither is
  free it is left out, because one letter alone would name another element.
- :func:`render_cells` gives the same picture as runs of ``(text, colour)``, coloured by
  element or by molecule (connected parts of the bond graph); :func:`to_ansi` turns the runs
  into text with ANSI colour codes.
"""

from __future__ import annotations

import os
from typing import Sequence

from karml.viewers import ViewerError

__all__ = ["render_text", "render_cells", "to_ansi", "count_molecules", "load_frame", "describe", "COLOURS"]

BOND_FACTOR = 1.25          # bonded when distance < BOND_FACTOR * (r_cov_i + r_cov_j)
GRID_ABOVE = 2000           # atom count above which a cell grid replaces the all-pairs search
MIN_SPAN = 3.5              # Angstrom; smallest extent the canvas is scaled to (keeps H2 or water small)
FLAT_RATIO = 0.6            # thinnest/middle variance below this: the molecule has a flat side to show
LONG_RATIO = 0.8            # middle/largest variance below this: the long axis is drawn horizontal
DISC_SCALE = 0.22           # disc radius in dots = DISC_SCALE * covalent radius * dots per Angstrom
DISC_MIN, DISC_MAX = 0.6, 3.2
OUTLINE = 1.5               # dots added around a disc for the occlusion outline
DEPTH_GAP = 0.45            # Angstrom; how much nearer something must be to blank what is behind it
_BRAILLE = 0x2800
COLOURS = ("red", "green", "yellow", "blue", "magenta", "cyan", "white")     # ANSI 31 to 37, in this order
MOLECULE_COLOURS = ("cyan", "yellow", "magenta", "green", "blue", "red")
ELEMENT_COLOURS = {"O": "red", "N": "blue", "S": "yellow", "P": "magenta", "F": "green", "Cl": "green", "Br": "green", "I": "green", "At": "green"}
# bit of the dot at (column, row) inside a cell
_DOT_BITS = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))


def describe(symbols: Sequence[str]) -> str:
    """Hill formula: C, then H, then the other elements in alphabetical order (all alphabetical without C)."""
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    order = sorted(counts)
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + [s for s in order if s not in ("C", "H")]
    return "".join(s if counts[s] == 1 else f"{s}{counts[s]}" for s in order)


def load_frame(path: str | os.PathLike[str], frame: int = 0) -> tuple[list[str], "object", int]:
    """Read one frame of ``path`` with ASE: ``(symbols, positions, n_frames)``.

    ``frame`` counts from 0; negative values count from the end. A missing file, a format ASE
    cannot read and a frame outside the file raise :class:`karml.viewers.ViewerError`.
    """
    from pathlib import Path

    source = Path(path)
    if not source.is_file():
        raise ViewerError(f"no such file: {source}")
    try:
        from ase.io import read
    except ImportError as exc:   # pragma: no cover - ase is a karml dependency
        raise ViewerError("reading structure files needs ASE (pip install ase)") from exc
    try:
        images = read(str(source), index=":")
    except Exception as exc:
        raise ViewerError(f"cannot read {source} with ASE: {exc}") from exc
    if not isinstance(images, list):
        images = [images]
    n_frames = len(images)
    if n_frames == 0:
        raise ViewerError(f"{source} holds no frames")
    if not -n_frames <= frame < n_frames:
        raise ViewerError(f"frame {frame} is out of range: {source} holds {n_frames} frame(s), numbered 0 to {n_frames - 1}")
    atoms = images[frame]
    return list(atoms.get_chemical_symbols()), atoms.get_positions(), n_frames


def _covalent_radii(symbols: Sequence[str]):
    import numpy as np
    from ase.data import atomic_numbers, covalent_radii

    numbers = [atomic_numbers.get(str(s).capitalize(), 0) for s in symbols]
    return np.asarray(covalent_radii)[numbers]


def _bonds(positions, radii):
    """Index pairs ``i < j`` closer than ``BOND_FACTOR`` times the sum of their covalent radii."""
    import numpy as np

    n = len(positions)
    if n < 2:
        return np.zeros((0, 2), dtype=int)
    reach = BOND_FACTOR * radii
    if n > GRID_ABOVE:
        pairs = _grid_pairs(positions, reach)
    else:
        found = []
        for start in range(0, n, 512):     # rows in blocks: memory stays near 512 * n
            block = positions[start:start + 512]
            d = np.linalg.norm(block[:, None, :] - positions[None, :, :], axis=2)
            limit = reach[start:start + 512, None] + reach[None, :]
            bi, bj = np.nonzero((d < limit) & (d > 1e-6))
            bi += start
            keep = bi < bj
            found.append(np.stack([bi[keep], bj[keep]], axis=1))
        pairs = np.concatenate(found)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def _grid_pairs(positions, reach):
    """The same pairs as the all-pairs search, found through a grid of cubic cells.

    The cell edge is twice the largest reach, so two bonded atoms sit in the same cell or in
    adjacent cells. Each cell is paired with itself and with 13 of its 26 neighbours (the other
    13 are covered from the other side).
    """
    import numpy as np

    edge = max(2.0 * float(reach.max()), 1e-3)
    low = positions.min(axis=0)
    extent = positions.max(axis=0) - low
    edge = max(edge, float(extent.max()) / 1000.0)          # at most 1000 cells per axis
    cell = np.floor((positions - low) / edge).astype(np.int64)
    shape = cell.max(axis=0) + 1
    key = (cell[:, 0] * shape[1] + cell[:, 1]) * shape[2] + cell[:, 2]
    order = np.argsort(key, kind="stable")
    cells, start, count = np.unique(key[order], return_index=True, return_counts=True)
    cell_xyz = cell[order[start]]
    found = []
    half = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) >= (0, 0, 0)]
    for shift in half:
        other = cell_xyz + np.array(shift)
        inside = ((other >= 0) & (other < shape)).all(axis=1)
        other_key = (other[:, 0] * shape[1] + other[:, 1]) * shape[2] + other[:, 2]
        where = np.minimum(np.searchsorted(cells, other_key), len(cells) - 1)
        a = np.nonzero(inside & (cells[where] == other_key))[0]
        b = where[a]
        per_pair = count[a] * count[b]
        which = np.repeat(np.arange(len(a)), per_pair)
        within = np.arange(per_pair.sum()) - np.repeat(np.cumsum(per_pair) - per_pair, per_pair)
        i = order[start[a][which] + within // count[b][which]]
        j = order[start[b][which] + within % count[b][which]]
        d = np.linalg.norm(positions[i] - positions[j], axis=1)
        keep = (d < reach[i] + reach[j]) & (d > 1e-6)
        if shift == (0, 0, 0):
            keep &= i < j
        i, j = i[keep], j[keep]
        found.append(np.stack([np.minimum(i, j), np.maximum(i, j)], axis=1))
    return np.concatenate(found)


def _rotate(positions, yaw: float, pitch: float):
    """Screen coordinates: x to the right, y up, z towards the viewer."""
    import numpy as np

    a, b = np.radians(yaw), np.radians(pitch)
    about_vertical = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    about_horizontal = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    return positions @ (about_horizontal @ about_vertical).T


def _face_on(positions):
    """Turn a flattish set of points so that its thinnest direction points at the viewer.

    The principal axes of the positions give three spreads. Only when the smallest is clearly
    below the middle one (ratio of variances under ``FLAT_RATIO``) is there a best side to look
    at; a cubic box or a rod is returned unchanged. Within the picture plane the longest axis
    goes horizontal when it is clearly the longest, otherwise the file's x axis stays as near
    to horizontal as it can. Signs are chosen towards the file's own axes and the result is a
    proper rotation, so the picture is never a mirror image.
    """
    import numpy as np

    if len(positions) < 2:
        return positions
    centred = positions - positions.mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred)      # ascending
    if values[1] <= 1e-9 * max(values[2], 1e-300):
        # collinear: no thinnest direction; lay the line horizontal
        if values[2] <= 0.0:
            return positions
        u = _towards(vectors[:, 2], 0)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([-1.0, 0.0, 0.0])
        n = ref - (ref @ u) * u
        n /= np.linalg.norm(n)
    elif values[0] < FLAT_RATIO * values[1]:
        n = _towards(vectors[:, 0], 2)
        if values[1] < LONG_RATIO * values[2]:
            u = _towards(vectors[:, 2], 0)
        else:
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = ref - (ref @ n) * n
            u /= np.linalg.norm(u)
    else:
        return positions
    return centred @ np.stack([u, np.cross(n, u), n]).T


def _towards(vector, axis: int):
    """``vector`` or its opposite: the one that points along ``axis`` of the file.

    The test direction leans a little away from the axis. A vector exactly perpendicular to
    the axis (the normal of a molecule built in the xz plane, say) then still has a definite
    sign, and small noise in the positions does not flip the picture.
    """
    import numpy as np

    lean = np.roll(np.array([1.0, 0.37, 0.23]), axis)
    return -vector if vector @ lean < 0 else vector


def _stamp(buffer, x, y, z) -> None:
    """Keep the largest depth ``z`` per dot, ignoring dots outside the canvas."""
    import numpy as np

    h, w = buffer.shape
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    np.maximum.at(buffer, (y[ok], x[ok]), z[ok])


def _disc_offsets(radius: float):
    import numpy as np

    k = int(np.floor(radius))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    inside = dx * dx + dy * dy <= radius * radius
    return dx[inside], dy[inside]


def _clean(symbols: Sequence[str], positions):
    """Symbols as strings and positions as an (n, 3) array, without atoms at non-finite positions."""
    import numpy as np

    symbols = [str(s) for s in symbols]
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(symbols) != len(pos):
        raise ValueError(f"{len(symbols)} symbols but {len(pos)} positions")
    finite = np.isfinite(pos).all(axis=1)
    if not finite.all():
        symbols = [s for s, ok in zip(symbols, finite) if ok]
        pos = pos[finite]
    return symbols, pos


def _molecules(n: int, bonds):
    """Molecule number of each atom: connected parts of the bond graph, numbered by their first atom."""
    import numpy as np

    label = np.arange(n)
    if len(bonds):
        i, j = bonds[:, 0], bonds[:, 1]
        while True:
            low = np.minimum(label[i], label[j])
            new = label.copy()
            np.minimum.at(new, i, low)
            np.minimum.at(new, j, low)
            new = new[new]                       # follow the pointer once: halves long chains
            if np.array_equal(new, label):
                break
            label = new
    return np.unique(label, return_inverse=True)[1].reshape(-1)


def count_molecules(symbols: Sequence[str], positions) -> int:
    """Number of molecules: connected parts of the bond graph (a lone atom counts as one)."""
    symbols, pos = _clean(symbols, positions)
    if not symbols:
        return 0
    return int(_molecules(len(symbols), _bonds(pos, _covalent_radii(symbols))).max()) + 1


def _atom_colours(symbols: Sequence[str], molecule, color_by: str) -> list[str | None]:
    if color_by == "auto":
        color_by = "molecule" if len(molecule) and int(molecule.max()) > 0 else "element"
    if color_by == "none":
        return [None] * len(symbols)
    if color_by == "molecule":
        return [MOLECULE_COLOURS[int(m) % len(MOLECULE_COLOURS)] for m in molecule]
    if color_by == "element":
        return [ELEMENT_COLOURS.get(s.capitalize()) for s in symbols]
    raise ValueError(f"color_by must be one of 'auto', 'element', 'molecule', 'none', got {color_by!r}")


def _draw(symbols: list[str], pos, *, width: int, height: int, yaw: float, pitch: float, labels: bool, align: bool):
    """Characters of the picture, the atom each cell belongs to (-1: none) and the molecule of each atom."""
    import numpy as np

    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise ValueError(f"width and height must be at least 1, got {width} x {height}")
    chars = [[" "] * width for _ in range(height)]
    cell_owner = np.full((height, width), -1, dtype=np.int64)
    n = len(symbols)
    if n == 0:
        return chars, cell_owner, np.zeros(0, dtype=np.int64)

    radii = _covalent_radii(symbols)
    bonds = _bonds(pos, radii)
    xyz = _rotate(_face_on(pos) if align else pos, float(yaw), float(pitch))

    # one scale for both directions; the margin leaves room for the discs at the edge
    grid_w, grid_h = 2 * width, 4 * height
    low, high = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    centre = (low + high) / 2.0
    span = np.maximum(high - low, MIN_SPAN)
    scale = min(grid_w / span[0], grid_h / span[1])
    for _ in range(3):
        margin = min(DISC_MAX, DISC_SCALE * float(radii.max()) * scale) + 1.5
        scale = max(1e-6, min(max(grid_w - 2 * margin, 1.0) / span[0], max(grid_h - 2 * margin, 1.0) / span[1]))
    px = (xyz[:, 0] - centre[0]) * scale + (grid_w - 1) / 2.0
    py = (centre[1] - xyz[:, 1]) * scale + (grid_h - 1) / 2.0
    pz = xyz[:, 2]

    outline = np.full((grid_h, grid_w), -np.inf)   # depth of the nearest outline (ink plus a rim)
    ink_x, ink_y, ink_z, ink_atom = [], [], [], []  # every drawn dot, with the atom it belongs to

    if len(bonds):
        i, j = bonds[:, 0], bonds[:, 1]
        length = np.hypot(px[j] - px[i], py[j] - py[i])
        steps = np.ceil(length * 1.5).astype(int) + 1
        which = np.repeat(np.arange(len(bonds)), steps)
        first = np.cumsum(steps) - steps
        t = (np.arange(steps.sum()) - first[which]) / np.maximum(steps[which] - 1, 1)
        bi, bj = i[which], j[which]
        lx = np.rint(px[bi] + (px[bj] - px[bi]) * t).astype(int)
        ly = np.rint(py[bi] + (py[bj] - py[bi]) * t).astype(int)
        lz = pz[bi] + (pz[bj] - pz[bi]) * t
        ink_x.append(lx)
        ink_y.append(ly)
        ink_z.append(lz)
        ink_atom.append(np.where(t < 0.5, bi, bj))           # each atom owns its half of the bond
        for ox, oy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            _stamp(outline, lx + ox, ly + oy, lz)

    disc = np.clip(DISC_SCALE * radii * scale, DISC_MIN, DISC_MAX)
    cx, cy = np.rint(px).astype(int), np.rint(py).astype(int)
    offsets: dict[float, tuple] = {}
    for a in range(n):
        r = round(float(disc[a]), 2)
        if r not in offsets:
            offsets[r] = (_disc_offsets(r), _disc_offsets(r + OUTLINE))
        (dx, dy), (ox, oy) = offsets[r]
        ink_x.append(cx[a] + dx)
        ink_y.append(cy[a] + dy)
        ink_z.append(np.full(len(dx), pz[a]))
        ink_atom.append(np.full(len(dx), a))
        _stamp(outline, cx[a] + ox, cy[a] + oy, np.full(len(ox), pz[a]))

    # paint back to front: the last dot written to a place is the nearest one
    x, y, z, atom = (np.concatenate(part) for part in (ink_x, ink_y, ink_z, ink_atom))
    ok = (x >= 0) & (x < grid_w) & (y >= 0) & (y < grid_h)
    x, y, z, atom = x[ok], y[ok], z[ok], atom[ok]
    back_to_front = np.argsort(z, kind="stable")
    x, y, z, atom = x[back_to_front], y[back_to_front], z[back_to_front], atom[back_to_front]
    ink = np.full((grid_h, grid_w), -np.inf)       # depth of the nearest drawn dot
    owner = np.full((grid_h, grid_w), -1, dtype=np.int64)
    ink[y, x] = z
    owner[y, x] = atom

    lit = np.isfinite(ink) & (ink >= outline - DEPTH_GAP)

    bits = np.zeros((height, width), dtype=int)
    for col in range(2):
        for row in range(4):
            bits |= lit[row::4, col::2] * _DOT_BITS[col][row]
    chars = [[" " if b == 0 else chr(_BRAILLE + int(b)) for b in line] for line in bits]

    # a cell belongs to the atom of its nearest lit dot

    def by_cell(dots):
        return dots.reshape(height, 4, width, 2).transpose(0, 2, 1, 3).reshape(height, width, 8)

    nearest = np.argmax(by_cell(np.where(lit, ink, -np.inf)), axis=2)
    cell_owner = np.take_along_axis(by_cell(np.where(lit, owner, -1)), nearest[:, :, None], axis=2)[:, :, 0]

    if labels:
        taken: set[tuple[int, int]] = set()
        on_canvas = (cx >= 0) & (cx < grid_w) & (cy >= 0) & (cy < grid_h)
        for a in sorted(range(n), key=lambda k: (-pz[k], k)):      # nearest first; it wins the cell
            symbol = symbols[a].capitalize()
            if symbol in ("C", "H") or not symbol or not on_canvas[a]:
                continue
            if outline[cy[a], cx[a]] - DEPTH_GAP > pz[a]:              # hidden behind something nearer
                continue
            cell = (cy[a] // 4, cx[a] // 2)
            if cell in taken:
                continue
            if len(symbol) == 1:
                cells = [cell]
            elif cell[1] + 1 < width and (cell[0], cell[1] + 1) not in taken:
                cells = [cell, (cell[0], cell[1] + 1)]
            elif cell[1] >= 1 and (cell[0], cell[1] - 1) not in taken:
                cells = [(cell[0], cell[1] - 1), cell]
            else:
                continue          # no room for both letters; one letter alone would name another element
            for where, letter in zip(cells, symbol):
                taken.add(where)
                chars[where[0]][where[1]] = letter
                cell_owner[where] = a
    return chars, cell_owner, _molecules(n, bonds)


def render_text(
    symbols: Sequence[str],
    positions,
    *,
    width: int = 72,
    height: int = 28,
    yaw: float = 0.0,
    pitch: float = 0.0,
    labels: bool = True,
    align: bool = False,
) -> str:
    """Picture of a molecule as ``height`` lines of exactly ``width`` characters.

    ``yaw`` turns the molecule about the vertical axis and ``pitch`` about the horizontal axis,
    in degrees, starting from the axes of the file (x to the right, y up, z towards the viewer).
    ``labels`` writes element letters on atoms other than C and H. ``align=True`` first turns a
    flattish molecule face-on (:func:`_face_on`), so yaw and pitch start from that view. The
    face-on view is chosen per structure: along a trajectory it can jump between frames.
    """
    symbols, pos = _clean(symbols, positions)
    chars, _owner, _molecule = _draw(symbols, pos, width=width, height=height, yaw=yaw, pitch=pitch, labels=labels, align=align)
    return "\n".join("".join(line) for line in chars)


def render_cells(
    symbols: Sequence[str],
    positions,
    *,
    width: int = 72,
    height: int = 28,
    yaw: float = 0.0,
    pitch: float = 0.0,
    labels: bool = True,
    align: bool = False,
    color_by: str = "auto",
) -> list[list[tuple[str, str | None]]]:
    """The picture of :func:`render_text` as coloured runs: one list of ``(text, colour)`` per line.

    The texts of a line joined together are that line of :func:`render_text`. ``colour`` is a
    name from :data:`COLOURS` or None for the default colour. A cell takes the colour of the
    nearest atom drawn in it; a dot of a bond belongs to the atom at its end of the bond.

    ``color_by``: ``"element"`` (O red, N blue, S yellow, halogens green, P magenta, others
    default), ``"molecule"`` (connected parts of the bond graph, cycling through
    :data:`MOLECULE_COLOURS` in the order of their first atom), ``"none"``, or ``"auto"``
    (``"molecule"`` when there is more than one molecule, otherwise ``"element"``).
    """
    symbols, pos = _clean(symbols, positions)
    chars, owner, molecule = _draw(symbols, pos, width=width, height=height, yaw=yaw, pitch=pitch, labels=labels, align=align)
    colour = _atom_colours(symbols, molecule, color_by)
    rows = []
    for line, owners in zip(chars, owner):
        runs: list[list] = []
        for ch, a in zip(line, owners):
            c = colour[a] if a >= 0 and ch != " " else None
            if runs and runs[-1][1] == c:
                runs[-1][0] += ch
            else:
                runs.append([ch, c])
        rows.append([(text, c) for text, c in runs])
    return rows


def to_ansi(rows: Sequence[Sequence[tuple[str, str | None]]]) -> str:
    """Rows of :func:`render_cells` as text with ANSI colour codes, reset after each coloured run."""
    return "\n".join(
        "".join(text if c is None else f"\x1b[{30 + COLOURS.index(c) + 1}m{text}\x1b[0m" for text, c in row) for row in rows
    )
