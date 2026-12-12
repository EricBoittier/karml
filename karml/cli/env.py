"""``karml env`` — resolved paths, bundled checkpoints, and shell export hints."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_DIR = _REPO_ROOT / "karml" / "cli" / "run" / "presets"
_DCM_RESILIENT = _REPO_ROOT / "karml" / "cli" / "run" / "dcm_liquid_workflow.resilient.example.yaml"


def _repo_root() -> Path:
    try:
        from karml.interfaces.pycharmmInterface.charmm_paths import karml_repo_root

        return karml_repo_root()
    except Exception:
        return _REPO_ROOT


def _resolve_karml_ckpt() -> tuple[Path | None, str]:
    """Return (path, source) for the checkpoint ``resolve_checkpoint`` would use."""
    explicit = (os.environ.get("KARML_CKPT") or os.environ.get("KARML_CHECKPOINT") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p.resolve(), "KARML_CKPT"
        return None, f"KARML_CKPT (missing: {p})"

    try:
        from karml.interfaces.pycharmmInterface.mlpot.cli_common import resolve_checkpoint

        return resolve_checkpoint(None), "bundled/default search"
    except FileNotFoundError:
        return None, "not found (set KARML_CKPT or pass --checkpoint)"


def _resolve_spooky_ckpt() -> tuple[Path | None, str]:
    """Return (path, source) for default SpookyNet checkpoint."""
    explicit = (os.environ.get("SPOOKYNET_CKPT") or os.environ.get("SPOOKY_CKPT") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p.resolve(), "SPOOKYNET_CKPT"
        return None, f"SPOOKYNET_CKPT (missing: {p})"

    try:
        from karml.models.spookynet_calc import resolve_spooky_checkpoint

        return resolve_spooky_checkpoint(), "bundled/default search"
    except Exception:
        return None, "not found (set SPOOKYNET_CKPT or pass checkpoint)"


def _resolve_mbd_ckpt() -> tuple[Path | None, str]:
    """Return (path, source) for default MBD checkpoint."""
    explicit = (os.environ.get("MBD_CKPT") or os.environ.get("MBD_CHECKPOINT") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p.resolve(), "MBD_CKPT"
        return None, f"MBD_CKPT (missing: {p})"

    try:
        from karml.models.mbd.calculator import resolve_mbd_checkpoint

        return resolve_mbd_checkpoint(), "bundled/default search"
    except Exception:
        return None, "not found (set MBD_CKPT or pass checkpoint)"


def _resolve_multipoles_ckpt() -> tuple[Path | None, str]:
    """Return (path, source) for default Multipoles checkpoint."""
    explicit = (
        os.environ.get("MULTIPOLES_CKPT") or os.environ.get("MULTIPOLES_CHECKPOINT") or ""
    ).strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p.resolve(), "MULTIPOLES_CKPT"
        return None, f"MULTIPOLES_CKPT (missing: {p})"

    try:
        from karml.models.multipoles.electrostatics import resolve_multipoles_checkpoint

        return resolve_multipoles_checkpoint(), "bundled/default search"
    except Exception:
        return None, "not found (set MULTIPOLES_CKPT or pass checkpoint)"


def _charmm_paths() -> dict[str, str | None]:
    try:
        from karml.interfaces.pycharmmInterface.charmm_paths import bootstrap_charmm_env

        home, lib = bootstrap_charmm_env(repo_root=_repo_root())
        return {
            "CHARMM_HOME": home or None,
            "CHARMM_LIB_DIR": lib or None,
        }
    except Exception as exc:
        return {"CHARMM_HOME": None, "CHARMM_LIB_DIR": None, "error": str(exc)}


def _bundled_checkpoints() -> list[dict[str, Any]]:
    try:
        from karml.models.physnetjax.defaults import (
            HF_JSON_DIR,
            list_hf_physnet_models,
            resolve_hf_physnet_checkpoint,
        )

        aliases = (
            ("karml-default", "karml-default"),
            ("best-forces", "best-forces"),
            ("joint-default", "default"),
        )
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for label, sel in aliases:
            try:
                path = resolve_hf_physnet_checkpoint(sel)
                key = str(path.resolve())
                if key in seen:
                    continue
                seen.add(key)
                out.append({"alias": label, "path": key})
            except (KeyError, OSError):
                continue
        for entry in list_hf_physnet_models():
            file_name = str(entry.get("file") or "")
            if not file_name:
                continue
            path = (HF_JSON_DIR / file_name).resolve()
            key = str(path)
            if key in seen or not path.is_file():
                continue
            seen.add(key)
            out.append(
                {
                    "id": entry.get("id"),
                    "label": entry.get("label"),
                    "path": key,
                }
            )
        return out
    except Exception:
        return []


def _published_models() -> dict[str, Any] | None:
    """Published checkpoints on the Hugging Face Hub and which of them are in the local cache."""
    try:
        from karml.models.published import published_models_report

        return published_models_report()
    except Exception:
        return None


def collect_env_report() -> dict[str, Any]:
    phys_ckpt, phys_source = _resolve_karml_ckpt()
    spooky_ckpt, spooky_source = _resolve_spooky_ckpt()
    mbd_ckpt, mbd_source = _resolve_mbd_ckpt()
    mult_ckpt, mult_source = _resolve_multipoles_ckpt()

    charmm = _charmm_paths()
    charmm.pop("error", None)

    return {
        "repo_root": str(_repo_root().resolve()),
        "KARML_CKPT": str(phys_ckpt) if phys_ckpt is not None else None,
        "KARML_CKPT_source": phys_source,
        "KARML_CKPT_set": bool((os.environ.get("KARML_CKPT") or "").strip()),
        "SPOOKYNET_CKPT": str(spooky_ckpt) if spooky_ckpt is not None else None,
        "SPOOKYNET_CKPT_source": spooky_source,
        "SPOOKYNET_CKPT_set": bool((os.environ.get("SPOOKYNET_CKPT") or "").strip()),
        "MBD_CKPT": str(mbd_ckpt) if mbd_ckpt is not None else None,
        "MBD_CKPT_source": mbd_source,
        "MBD_CKPT_set": bool((os.environ.get("MBD_CKPT") or "").strip()),
        "MULTIPOLES_CKPT": str(mult_ckpt) if mult_ckpt is not None else None,
        "MULTIPOLES_CKPT_source": mult_source,
        "MULTIPOLES_CKPT_set": bool((os.environ.get("MULTIPOLES_CKPT") or "").strip()),
        "CHARMM_HOME": charmm.get("CHARMM_HOME"),
        "CHARMM_LIB_DIR": charmm.get("CHARMM_LIB_DIR"),
        "presets_dir": str(_PRESETS_DIR.resolve()) if _PRESETS_DIR.is_dir() else None,
        "dcm_liquid_resilient_yaml": str(_DCM_RESILIENT.resolve())
        if _DCM_RESILIENT.is_file()
        else None,
        "md_system_defaults_doc": str((_repo_root() / "docs" / "md-system-configs.md").resolve()),
        "bundled_checkpoints": _bundled_checkpoints(),
        "published_models": _published_models(),
        "model_defaults": {
            "physnet": {
                "name": "PhysNet / Joint MLpot",
                "env_var": "KARML_CKPT",
                "path": str(phys_ckpt) if phys_ckpt is not None else None,
                "source": phys_source,
                "available": phys_ckpt is not None,
            },
            "spookynet": {
                "name": "SpookyNet",
                "env_var": "SPOOKYNET_CKPT",
                "path": str(spooky_ckpt) if spooky_ckpt is not None else None,
                "source": spooky_source,
                "available": spooky_ckpt is not None,
            },
            "mbd": {
                "name": "QCML MBD",
                "env_var": "MBD_CKPT",
                "path": str(mbd_ckpt) if mbd_ckpt is not None else None,
                "source": mbd_source,
                "available": mbd_ckpt is not None,
            },
            "multipoles": {
                "name": "QCML Multipoles",
                "env_var": "MULTIPOLES_CKPT",
                "path": str(mult_ckpt) if mult_ckpt is not None else None,
                "source": mult_source,
                "available": mult_ckpt is not None,
            },
        },
    }


def export_lines(report: dict[str, Any] | None = None) -> list[str]:
    report = report or collect_env_report()
    lines: list[str] = []

    model_vars = (
        ("KARML_CKPT", "KARML_CKPT_set"),
        ("SPOOKYNET_CKPT", "SPOOKYNET_CKPT_set"),
        ("MBD_CKPT", "MBD_CKPT_set"),
        ("MULTIPOLES_CKPT", "MULTIPOLES_CKPT_set"),
    )
    for var, is_set in model_vars:
        val = report.get(var)
        if val and not report.get(is_set):
            lines.append(f"export {var}={val!r}")
        elif val and report.get(is_set):
            lines.append(f"# {var} already set: {val}")

    home = report.get("CHARMM_HOME")
    lib = report.get("CHARMM_LIB_DIR")
    if home and not os.environ.get("CHARMM_HOME"):
        lines.append(f"export CHARMM_HOME={home!r}")
    if lib and not os.environ.get("CHARMM_LIB_DIR"):
        lines.append(f"export CHARMM_LIB_DIR={lib!r}")
    return lines


def render_env_report(report: dict[str, Any]) -> str:
    lines = [
        "KARML Environment & Model Default Parameters Status",
        "==================================================",
        f"repo_root:        {report['repo_root']}",
    ]

    models = report.get("model_defaults") or {}
    if models:
        lines.append("")
        lines.append("Default Model Checkpoints & Parameter Status:")
        lines.append("-" * 50)
        for key in ("physnet", "spookynet", "mbd", "multipoles"):
            info = models.get(key)
            if not info:
                continue
            status = "✓ READY" if info["available"] else "✗ MISSING"
            var = info["env_var"]
            path = info["path"] or f"<unset> ({info['source']})"
            lines.append(f"  [{status}] {info['name']:<18} ({var})")
            lines.append(f"           Path:   {path}")
            lines.append(f"           Source: {info['source']}")

    if report.get("CHARMM_HOME"):
        lines.append("")
        lines.append(f"CHARMM_HOME:      {report['CHARMM_HOME']}")
    if report.get("CHARMM_LIB_DIR"):
        lines.append(f"CHARMM_LIB_DIR:    {report['CHARMM_LIB_DIR']}")
    if report.get("presets_dir"):
        lines.append(f"md-system presets: {report['presets_dir']}")
    if report.get("dcm_liquid_resilient_yaml"):
        lines.append(f"DCM liquid YAML:   {report['dcm_liquid_resilient_yaml']}")

    bundled = report.get("bundled_checkpoints") or []
    if bundled:
        lines.append("")
        lines.append("Bundled PhysNet checkpoints (hf_json/manifest.json):")
        for entry in bundled[:12]:
            alias = entry.get("alias") or entry.get("id") or "?"
            label = entry.get("label")
            suffix = f"  ({label})" if label else ""
            lines.append(f"  {alias}{suffix}")
            lines.append(f"    {entry['path']}")
        if len(bundled) > 12:
            lines.append(f"  ... and {len(bundled) - 12} more")

    published = report.get("published_models")
    if published:
        lines.append("")
        lines.append(f"Published models (Hugging Face): {published['url']}")
        lines.append(f"  revision:   {published['revision'][:12]}  (manifest of {published['manifest_created']})")
        lines.append(f"  cache:      {published['cache']}")
        lines.append(f"  downloaded: {published['n_downloaded']} of {published['n_models']}")
        for model in published["models"]:
            if model["downloaded"]:
                lines.append(f"    hf:{model['name']}  ->  {model['checkpoint']}")
        lines.append("  List all: karml env --models    Download: karml env --fetch <name>    Use: --checkpoint hf:<name>")

    exports = export_lines(report)
    if exports:
        lines.append("")
        lines.append("Suggested shell exports (only for unset vars):")
        lines.extend(f"  {line}" for line in exports)
    lines.append("")
    lines.append("Tip: eval \"$(karml env --export)\"  or  karml env --export >> ~/.bashrc")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karml env",
        description=(
            "Show resolved KARML environment paths and status of default model "
            "parameters (PhysNet, SpookyNet, MBD, Multipoles)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Print export lines only (for eval \"$(karml env --export)\").",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="List the published models on the Hugging Face Hub and whether each is downloaded (no network).",
    )
    parser.add_argument(
        "--fetch",
        action="append",
        metavar="NAME",
        help="Download a published model into the cache and verify its SHA-256; repeat for several, 'all' for every model.",
    )
    return parser


def _models_main(args: argparse.Namespace) -> int:
    from karml.models.published import PublishedModelError, fetch_model, load_index, published_models_report

    failed = 0
    fetched: list[dict[str, Any]] = []
    if args.fetch:
        index = load_index()
        names = list(index["models"]) if "all" in args.fetch else list(dict.fromkeys(args.fetch))
        for name in names:
            try:
                records = fetch_model(name, index=index)
            except PublishedModelError as exc:
                failed += 1
                fetched.append({"model": name, "status": "error", "message": str(exc)})
                if not args.json:
                    print(f"ERROR  {exc}", file=sys.stderr)
                continue
            bad = [r for r in records if r.action == "failed"]
            failed += bool(bad)
            fetched.append({
                "model": name,
                "status": "incomplete" if bad else "ok",
                "downloaded": sum(r.action == "downloaded" for r in records),
                "present": sum(r.action == "present" for r in records),
                "failed": [r.to_dict() for r in bad],
            })
            if not args.json:
                done = fetched[-1]
                print(f"{'FAILED' if bad else 'OK':<7}{name}: {done['downloaded']} downloaded, {done['present']} already present"
                      + (f", {len(bad)} failed ({bad[0].file}: {bad[0].detail})" if bad else ""))
    report = published_models_report()
    if args.json:
        print(json.dumps({"published_models": report, "fetch": fetched, "n_failed": failed}, indent=2))
        return 1 if failed else 0
    if args.models:
        print(f"Published models: {report['url']}  (revision {report['revision'][:12]})")
        print(f"Cache: {report['cache']}   downloaded: {report['n_downloaded']} of {report['n_models']}")
        family = None
        for model in sorted(report["models"], key=lambda m: (m["family"] or "", m["name"])):
            if model["family"] != family:
                family = model["family"]
                print(f"\n{family}:")
            mark = "x" if model["downloaded"] else " "
            print(f"  [{mark}] {model['name']:<28} {model['size_bytes'] / 1e6:6.2f} MB  {model['title']}")
        print("\nDownload: karml env --fetch <name>     Use: --checkpoint hf:<name>")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.models or args.fetch:
        return _models_main(args)
    report = collect_env_report()
    if args.export:
        for line in export_lines(report):
            print(line)
        return 0 if report.get("KARML_CKPT") else 1
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(render_env_report(report))
    models = report.get("model_defaults") or {}
    all_ready = all(m.get("available") for m in models.values()) if models else True
    return 0 if all_ready else 1


if __name__ == "__main__":
    sys.exit(main())
