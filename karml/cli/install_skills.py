"""``karml install-skills``: copy the bundled agent skills into coding-agent tools."""

from __future__ import annotations

import argparse
from pathlib import Path

# The Claude Code panel lives in its own repository and is installed by Claude Code itself,
# so there is one copy of it and Claude Code keeps it up to date.
PANEL_INSTALL = "/plugin install karml-panel --marketplace EricBoittier/karml-panel"

_TARGET_CHOICES = ("auto", "all", "claude", "cursor", "opencode", "agents", "codex")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karml install-skills",
        description=(
            "Install the agent skills shipped with karml (SKILL.md folders) into the skills directory of "
            "Claude Code, Cursor, opencode and the shared agents folder read by Codex."
        ),
        epilog=(
            "Examples:\n"
            "  karml install-skills                       # every agent tool found on this machine, user scope\n"
            "  karml install-skills --target claude --target opencode\n"
            "  karml install-skills --scope project       # into ./.claude/skills, ./.cursor/skills, ...\n"
            "  karml install-skills --list                # bundled skills and detected tools; writes nothing\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--target",
        action="append",
        choices=_TARGET_CHOICES,
        help=(
            "where to install; repeat for several. 'auto' (default) = the tools detected on this machine, "
            "'all' = every supported tool, 'codex' = alias of 'agents' (~/.agents/skills)"
        ),
    )
    parser.add_argument(
        "--scope",
        choices=("user", "project"),
        default="user",
        help="user: under the home directory (default); project: under --project-dir",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=None,
        help="project root for --scope project (default: current directory)",
    )
    parser.add_argument("--skill", action="append", help="install only this skill; repeat for several (default: all)")
    parser.add_argument("--no-panel", action="store_true", help=argparse.SUPPRESS)  # kept for old callers; the panel is not copied any more
    parser.add_argument("--force", action="store_true", help="replace an installed skill that differs from the bundled copy")
    parser.add_argument("--dry-run", action="store_true", help="show what would be done without writing")
    parser.add_argument("--list", action="store_true", help="list the bundled skills and the detected tools, then exit")
    parser.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from karml.agent_skills import TARGETS, bundled_skills, detect_targets, install_skills, skills_dir
    from karml.utils.rich_report import get_reporter, print_colored_json

    report = get_reporter()
    detected = detect_targets()

    if args.list:
        payload = {
            "skills": bundled_skills(),
            "targets": {
                name: {
                    "label": spec.label,
                    "detected": name in detected,
                    "directory": str(skills_dir(name, args.scope, project_dir=args.project_dir)),
                }
                for name, spec in TARGETS.items()
            },
        }
        if args.json:
            print_colored_json(payload)
        else:
            report.table("Bundled skills", ["skill"], [[s] for s in payload["skills"]])
            report.table(
                f"Targets ({args.scope} scope)",
                ["target", "tool", "detected", "skills directory"],
                [[n, v["label"], "yes" if v["detected"] else "no", v["directory"]] for n, v in payload["targets"].items()],
            )
        return 0

    requested = args.target or ["auto"]
    targets: list[str] = []
    for name in requested:
        targets.extend(detected if name == "auto" else list(TARGETS) if name == "all" else [name])
    if not targets:
        report.status("error", "no agent tool detected", detail="pass --target claude|cursor|opencode|agents or --target all")
        return 1

    try:
        records = install_skills(
            targets,
            scope=args.scope,
            skills=args.skill,
            project_dir=args.project_dir,
            force=args.force,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        report.status("error", str(exc))
        return 2

    conflicts = [r for r in records if r.action == "conflict"]
    if args.json:
        print_colored_json({"records": [r.to_dict() for r in records], "conflicts": len(conflicts)})
    else:
        report.table(
            "Agent skills" + (" (dry run)" if args.dry_run else ""),
            ["skill", "target", "action", "destination"],
            [[r.skill, r.target, r.action, r.destination] for r in records],
        )
        if conflicts:
            report.status(
                "error",
                f"{len(conflicts)} skill(s) already exist with different content and were left untouched",
                detail="rerun with --force to replace them",
            )
    if not args.json and "claude" in targets:
        report.status("info", "panel for Claude Code (a separate plugin, installed once)", detail=PANEL_INSTALL)
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
