"""``karml view``: draw a structure as text, or open it in a terminal molecule viewer."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karml view",
        description=(
            "Look at a structure or trajectory. With --text, print a still picture made of braille characters (no "
            "terminal viewer and no interactive terminal needed). Without it, open the file in an installed terminal "
            "molecule viewer (moltui, asciimol); formats the viewer cannot read (PDB, trajectories, ...) are converted "
            "to extended XYZ with ASE first."
        ),
        epilog=(
            "Examples:\n"
            "  karml view molecule.xyz --text           # picture on stdout, 72 x 28 characters\n"
            "  karml view molecule.xyz --text --yaw 60 --pitch 20 --width 44 --height 18\n"
            "  karml view molecule.xyz --text --align   # a flat molecule turned face-on first\n"
            "  karml view dimer.xyz --text --color-by molecule --color always   # one colour per molecule\n"
            "  karml view traj.extxyz --text --frame -1 --json   # last frame, picture and counts as JSON\n"
            "  karml view molecule.xyz                  # interactive viewer\n"
            "  karml view box.pdb\n"
            "  karml view traj.traj --frames ::10       # every tenth frame\n"
            "  karml view --list                        # viewers and whether they are installed\n"
            "An interactive viewer needs a terminal; inside a coding agent use --text, or run the viewer with a leading "
            "'!' or in another terminal."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("file", nargs="?", type=Path, help="structure or trajectory file")
    parser.add_argument("--viewer", choices=("moltui", "asciimol"), help="viewer to use (default: the first installed one that reads the format)")
    parser.add_argument("--frames", help="ASE index string selecting frames for a viewer, e.g. ':' (all), '-1' (last), '::10'")
    parser.add_argument("--print-command", action="store_true", help="print the viewer command line and exit without launching")
    parser.add_argument("--list", action="store_true", help="list the supported viewers and exit")
    text = parser.add_argument_group("text picture")
    text.add_argument("--text", action="store_true", help="print a braille picture of one frame to stdout instead of launching a viewer")
    text.add_argument("--width", type=int, default=72, help="picture width in characters (default: 72)")
    text.add_argument("--height", type=int, default=28, help="picture height in lines (default: 28)")
    text.add_argument("--yaw", type=float, default=0.0, help="rotation about the vertical axis in degrees (default: 0)")
    text.add_argument("--pitch", type=float, default=0.0, help="rotation about the horizontal axis in degrees (default: 0)")
    text.add_argument("--frame", type=int, default=0, help="frame to draw, counted from 0; negative counts from the end (default: 0)")
    text.add_argument("--no-labels", action="store_true", help="do not write element letters on atoms other than C and H")
    text.add_argument(
        "--align",
        action="store_true",
        help="turn a flat molecule face-on before --yaw and --pitch (default: the axes of the file, x right and y up)",
    )
    text.add_argument(
        "--color-by",
        choices=("element", "molecule", "none"),
        help="colour by element (O red, N blue, S yellow, halogens green, P magenta) or by molecule "
        "(default: molecule when the structure has more than one molecule, otherwise element)",
    )
    text.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="ANSI colour codes in the plain picture: auto = only on a terminal and when NO_COLOR is unset (default: auto)",
    )
    text.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object with the picture, its coloured runs, formula, frame and molecule counts (implies --text)",
    )
    return parser


def _print(text: str) -> None:
    """Plain print; falls back to UTF-8 bytes when stdout has an encoding without braille."""
    import sys

    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.flush()
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()


def _text_main(args: argparse.Namespace, report) -> int:
    import json

    from karml.viewers import ViewerError

    try:
        if args.frames is not None:
            raise ViewerError("--frames selects frames for a viewer; with --text give one frame with --frame N")
        if args.width < 1 or args.height < 1:
            raise ViewerError(f"--width and --height must be at least 1, got {args.width} x {args.height}")
        if args.width * args.height > 1_000_000:
            raise ViewerError(f"a picture of {args.width} x {args.height} characters is too large (limit: 1000000 characters)")
        from karml.molview_text import count_molecules, describe, load_frame, render_cells, to_ansi

        symbols, positions, n_frames = load_frame(args.file, args.frame)
        n_molecules = count_molecules(symbols, positions)
        color_by = args.color_by or ("molecule" if n_molecules > 1 else "element")
        rows = render_cells(
            symbols,
            positions,
            width=args.width,
            height=args.height,
            yaw=args.yaw,
            pitch=args.pitch,
            labels=not args.no_labels,
            align=args.align,
            color_by=color_by,
        )
        picture = "\n".join("".join(text for text, _colour in row) for row in rows)
    except (ViewerError, ValueError) as exc:
        if args.json:
            print(json.dumps({"status": "error", "message": str(exc)}))
        else:
            report.status("error", str(exc))
        return 2
    if not args.json:
        import os
        import sys

        coloured = args.color == "always" or (args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
        _print(to_ansi(rows) if coloured else picture)
        return 0
    print(
        json.dumps(
            {
                "file": str(args.file),
                "frame": args.frame if args.frame >= 0 else n_frames + args.frame,
                "n_frames": n_frames,
                "n_atoms": len(symbols),
                "formula": describe(symbols),
                "width": args.width,
                "height": args.height,
                "yaw": float(args.yaw),
                "pitch": float(args.pitch),
                "text": picture,
                "color_by": color_by,
                "n_molecules": n_molecules,
                "rows": [[[text, colour] for text, colour in row] for row in rows],
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from karml.utils.rich_report import get_reporter
    from karml.viewers import VIEWERS, ViewerError, installed_viewers, launch, plan_view

    report = get_reporter()
    if args.list:
        present = installed_viewers()
        report.table(
            "Terminal molecule viewers",
            ["viewer", "installed", "reads", "install"],
            [[v.name, "yes" if v in present else "no", " ".join(v.formats), v.install] for v in VIEWERS],
        )
        return 0
    if args.file is None:
        if args.json:
            import json

            print(json.dumps({"status": "error", "message": "a file is required"}))
            return 2
        parser.error("a file is required (or --list)")
    if args.text or args.json:
        return _text_main(args, report)
    try:
        plan = plan_view(args.file, viewer=args.viewer, frames=args.frames)
        if args.print_command:
            target = f"<{plan.source.name} converted to extended XYZ>" if plan.needs_conversion else str(plan.source)
            print(f"{plan.viewer.executable} {target}")
            return 0
        return launch(
            plan,
            on_convert=lambda _path, n: report.status(
                "info", f"converted {n} frame(s) of {plan.source.name} to extended XYZ for {plan.viewer.name}"
            ),
        )
    except ViewerError as exc:
        report.status("error", str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
