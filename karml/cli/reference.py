"""``karml reference``: experimental and database values for comparison, with their citations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_SECTIONS = ("gas", "condensed", "phase", "ion", "vibrations")
_SOURCES = ("nist-webbook", "pubchem")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karml reference",
        description=(
            "Look up reference values for a compound in the NIST Chemistry WebBook and PubChem. Every row is "
            "printed as the source gives it, with units, method and citation; nothing is averaged or converted."
        ),
        epilog=(
            "Examples:\n"
            "  karml reference acetone --section phase --quantity vapH\n"
            "  karml reference 75-09-2 --section vibrations            # dichloromethane by CAS number\n"
            "  karml reference acetone --source pubchem --quantity 'density|viscosity'\n"
            "  karml reference acetone --json --out acetone_reference.json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", help="compound name or CAS registry number (a CAS number is unambiguous)")
    parser.add_argument("--source", action="append", choices=_SOURCES, help="data source; repeat for several (default: nist-webbook)")
    parser.add_argument(
        "--section",
        action="append",
        choices=_SECTIONS,
        help="WebBook section; repeat for several (default: all). phase = boiling/melting points, enthalpies of vaporization, Antoine",
    )
    parser.add_argument("--quantity", help="keep only rows whose quantity or table matches this regular expression (case-insensitive)")
    parser.add_argument("--json", action="store_true", help="machine-readable records on stdout")
    parser.add_argument("--out", type=Path, default=None, help="also write the JSON records to this file")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the on-disk cache (30 days, ~/.cache/karml/reference)")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds (default: 30)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from dataclasses import replace

    from karml.reference import ReferenceLookupError, filter_values, lookup
    from karml.reference.http import make_fetcher
    from karml.utils.rich_report import get_reporter, print_colored_json

    report = get_reporter(stderr=args.json)
    fetch = make_fetcher(use_cache=not args.no_cache, timeout_s=args.timeout)
    results: list[dict] = []
    n_failed = 0
    for source in args.source or ["nist-webbook"]:
        try:
            record = lookup(args.query, source=source, sections=args.section, fetch=fetch)
        except ReferenceLookupError as exc:
            n_failed += 1
            results.append({"source": source, **exc.payload})
            if not args.json:
                report.status("error", f"{source}: {exc}")
                for cand in exc.payload.get("candidates", [])[:15]:
                    report.status("info", f"{cand['name']} ({cand['formula']})", detail=f"karml reference {cand['id']}")
            continue
        if args.quantity:
            record = replace(record, values=tuple(filter_values(record.values, args.quantity)))
        results.append(record.to_dict())
        if args.json:
            continue
        c = record.compound
        report.summary(
            f"{c.name}  [{record.source}]",
            [("formula", c.formula), ("CAS", c.cas), ("InChIKey", c.inchikey), ("molar mass (g/mol)", c.molecular_weight),
             ("source", record.source_title), ("URL", record.url), ("retrieved", record.retrieved)],
        )
        if record.values:
            report.table(
                f"Values ({len(record.values)} rows; all rows of the source, none selected)",
                ["quantity", "value", "units", "conditions", "method", "reference"],
                [[v.quantity, v.value_text, v.units or "", "; ".join(f"{k} = {x}" for k, x in v.conditions.items()) if v.value is not None or not v.conditions else "",
                  v.method or "", v.reference or ""] for v in record.values],
            )
        if record.vibrations and (not args.quantity):
            report.table(
                "Vibrational fundamentals (cm^-1)",
                ["sym", "no", "mode", "selected", "rating", "infrared", "raman", "reference"],
                [[m.symmetry, m.number, m.description, m.selected_wavenumber, m.rating or "", m.infrared or "", m.raman or "", m.reference or ""]
                 for m in record.vibrations],
            )
        for note in record.notes:
            report.status("info", note)
        if not record.values and not record.vibrations:
            report.status("warning", "no rows matched")
    payload = {"query": args.query, "results": results, "n_failed": n_failed}
    if args.out is not None:
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print_colored_json(payload)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
