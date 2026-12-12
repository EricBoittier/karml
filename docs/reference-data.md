# Reference values and the molecule viewer

## `karml reference`: experimental values with their citations

`karml reference` looks a compound up in the NIST Chemistry WebBook and in PubChem and prints every matching row as
the source gives it: value, uncertainty, units, conditions, method and the citation of the primary work, with the
URL and the retrieval time. It does not average, select or convert. Which row is the right comparison for a
simulation (temperature, pressure, phase, definition) is a scientific decision that stays with you.

```bash
karml reference acetone --section phase --quantity 'vapH|Tboil'
karml reference 75-09-2 --section vibrations                      # dichloromethane, by CAS number
karml reference acetone --source pubchem --quantity 'density|viscosity'
karml reference acetone --json --out acetone_reference.json
```

| `--source` | Holds | Form |
|---|---|---|
| `nist-webbook` (default) | gas and condensed-phase thermochemistry, phase change (boiling and melting points, enthalpies of vaporization and fusion, Antoine parameters), ion energetics, tables of vibrational fundamentals | parsed numbers with units, method and citation |
| `pubchem` | identifiers; density, viscosity, refractive index, surface tension and other experimental properties | verbatim text from the depositors, not parsed |

WebBook sections (`--section`, repeatable; all by default): `gas`, `condensed`, `phase`, `ion`, `vibrations`.

- **Names and CAS numbers.** A CAS registry number is unambiguous. A name that matches several WebBook entries
  returns the candidates and exit code 1.
- **Failures.** `not_found`, `ambiguous` and `unavailable` appear in the JSON as records with that `status`; the
  exit code is nonzero when any requested source failed.
- **What is parsed.** `value` and `uncertainty` are numbers only when the source prints a plain number (`31.27`,
  `329.3 ± 0.3`). Bounds (`>47.`), fit parameters and PubChem strings keep `value: null` and the text in `value_text`.
- **Liquid densities** are not in the WebBook. PubChem has them as text ("0.7845 g/cu cm at 20 °C").
- **Cache.** Responses are kept for 30 days in `~/.cache/karml/reference` (`KARML_REFERENCE_CACHE` moves it,
  `--no-cache` skips it). The retrieval time in a record is the time of the original request.
- **Terms.** The WebBook is a copyrighted data compilation of NIST. Cite the WebBook and the primary reference
  given with each value, and keep the request rate low; the command makes one or two requests per look-up.

```python
from karml.reference import lookup, filter_values

record = lookup("67-64-1", source="nist-webbook", sections=["phase"])
for v in filter_values(record.values, "vapH"):
    print(v.quantity, v.value, v.uncertainty, v.units, v.conditions, v.method, v.reference, v.citation)
print(record.url, record.retrieved)
```

The pages are read as HTML because the WebBook has no programming interface. If NIST changes the page layout, the
parser can stop finding tables; the offline tests in `tests/unit/test_reference_data.py` document the layout it expects.

## `karml view`: a molecule viewer in the terminal

`karml view` opens a structure or a trajectory in a terminal viewer that is installed on the machine. With
`--text` it prints a still picture instead and needs no viewer (see below).

```bash
karml view molecule.xyz
karml view box.pdb                    # converted to extended XYZ with ASE first
karml view md.traj --frames ::10      # every tenth frame
karml view --list                     # supported viewers and whether they are installed
```

| Viewer | Reads | Install |
|---|---|---|
| [moltui](https://github.com/kszenes/moltui) | XYZ and extended XYZ (trajectories, periodic cells), Molden, Cube, fchk, ORCA | `uv tool install moltui` |
| [asciimol](https://github.com/dewberryants/asciiMol) | XYZ | `uv tool install asciimol` |

The first installed viewer that reads the format is used (`--viewer` forces one). Other formats, and any
`--frames` selection, go through a temporary extended-XYZ file. A viewer needs an interactive terminal: inside a
coding agent, run `karml view` in your own terminal (in Claude Code, a line that starts with `!`), or use `--text`.

### A still picture as text: `--text`

`karml view FILE --text` prints one frame as a picture made of Unicode braille characters and exits. It needs no
installed viewer and no interactive terminal, and it reads every format ASE reads (XYZ, PDB, trajectories, ...),
so it works in a log, in a side panel and inside a coding-agent session. Bonds are lines, atoms are dots, and atoms
other than C and H carry their element letter. A bond is broken where it passes behind a nearer atom.

```bash
karml view molecule.xyz --text                                     # 72 x 28 characters
karml view md.traj --text --frame -1 --yaw 60 --pitch 20 --width 44 --height 18
karml view molecule.xyz --text --json                              # picture, formula and frame count as JSON
```

The view starts from the axes of the file (x to the right, y up). `--yaw` turns the molecule about the vertical
axis and `--pitch` about the horizontal axis (degrees). `--align` first turns a flat molecule face-on, so that rings
look like rings; that view is chosen per structure and can jump from one frame of a trajectory to the next.
`--frame N` picks the frame (negative counts from the end) and `--no-labels` leaves the letters out.

`--color-by element` colours O red, N blue, S yellow, halogens green and P magenta; `--color-by molecule` gives each
molecule (a connected part of the bond graph) one of six colours, which keeps overlapping molecules apart;
`--color-by none` switches colour off. The default is `molecule` for more than one molecule and `element` otherwise.
`--color auto|always|never` decides whether the plain picture carries ANSI colour codes (`auto`: only on a terminal
and when `NO_COLOR` is unset).

The JSON object has `file`, `frame`, `n_frames`, `n_atoms`, `formula`, `width`, `height`, `yaw`, `pitch`, `text`
(no colour codes), `color_by`, `n_molecules` and `rows`: one list per line of `[text, colour]` runs, colour being a
name (`red`, `green`, `yellow`, `blue`, `magenta`, `cyan`, `white`) or `null`. An
error is `{"status": "error", "message": ...}` with exit code 2. Bonds are guessed from distances (1.25 times the sum
of the covalent radii) and are not drawn across periodic boundaries. From Python: `karml.molview_text.render_text` and `render_cells`.
