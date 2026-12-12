"""``karml commands`` and ``karml examples`` — browse help without wall-of-text ``-h``."""

from __future__ import annotations

import argparse
import sys

from karml.cli.help_text import format_commands_help, format_examples_help
from karml.cli.help_style import print_cli_text
from karml.cli.registry import format_audit_report


def build_commands_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karml commands",
        description="List KARML subcommands by category.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Per-command flags: karml <command> --help",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Show retired commands and tab-completion coverage",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Machine-readable list: groups, command names and one-line summaries",
    )
    return parser


def build_examples_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="karml examples",
        description="Copy-paste example invocations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Interactive setup: karml configure",
    )


def commands_main(argv: list[str] | None = None) -> int:
    args = build_commands_parser().parse_args(argv if argv is not None else [])
    if args.audit:
        print_cli_text(format_audit_report(), stream=sys.stdout)
        return 0
    if args.json:
        import json

        from karml.cli.help_text import COMMAND_GROUPS
        from karml.cli.registry import KARML_COMMANDS

        # Only commands that the dispatcher runs: a consumer (agent, panel) must be able to call each one.
        runnable = set(KARML_COMMANDS)
        groups = [
            {"group": group, "commands": [{"name": c.name, "summary": c.summary} for c in cmds if c.name in runnable]}
            for group, cmds in COMMAND_GROUPS
        ]
        groups = [g for g in groups if g["commands"]]
        try:
            from importlib.metadata import version

            karml_version: str | None = version("karml")
        except Exception:
            karml_version = None
        print(json.dumps({"version": karml_version, "groups": groups}, ensure_ascii=False))
        return 0
    print_cli_text(format_commands_help(), stream=sys.stdout)
    return 0


def examples_main(argv: list[str] | None = None) -> int:
    build_examples_parser().parse_args(argv if argv is not None else [])
    print_cli_text(format_examples_help(), stream=sys.stdout)
    return 0
