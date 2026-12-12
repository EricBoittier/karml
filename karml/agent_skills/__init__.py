"""Agent skills shipped with karml, and their installation into coding-agent tools.

A skill is a directory ``<name>/SKILL.md`` (the Agent Skills format). The bundled
skills live in ``karml/agent_skills/skills``. :func:`install_skills` copies them
into the skills directory of each requested tool, for the user or for one
project:

=========  ==============================  ====================
target     user scope                      project scope
=========  ==============================  ====================
claude     ``~/.claude/skills``            ``.claude/skills``
cursor     ``~/.cursor/skills``            ``.cursor/skills``
opencode   ``~/.config/opencode/skills``   ``.opencode/skills``
agents     ``~/.agents/skills``            ``.agents/skills``
=========  ==============================  ====================

``agents`` is the shared location read by Codex and by several other tools;
``codex`` is accepted as an alias for it.

The skill ``karml`` is the slash command ``/karml`` in tools that expose skills as slash
commands (Claude Code, Cursor). opencode keeps slash commands in a separate folder, so the
bundled command file ``commands/karml.md`` is also copied to ``~/.config/opencode/commands``
(project: ``.opencode/commands``); it is reported as ``command:karml``.

Claude Code also gets ``karml-panel``, a pane beside the chat (commands by task, flags of
the command in use, machine checks, reference values). It is a Claude Code plugin folder,
which Claude Code loads from its skills directory; it is reported as ``plugin:karml-panel``
and left out with ``plugins=False``.

Nothing is written at import time. An existing skill that differs from the
bundled copy is never overwritten unless ``force=True``; it is reported with
action ``"conflict"`` so that the caller can fail.
"""

from __future__ import annotations

import filecmp
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

__all__ = [
    "TARGETS",
    "TARGET_ALIASES",
    "AgentTarget",
    "InstallRecord",
    "bundled_commands",
    "bundled_commands_dir",
    "bundled_plugins",
    "bundled_skills",
    "bundled_skills_dir",
    "detect_targets",
    "install_skills",
    "resolve_targets",
    "skills_dir",
]

Scope = Literal["user", "project"]
Action = Literal["installed", "updated", "unchanged", "conflict", "would-install", "would-update"]


@dataclass(frozen=True)
class AgentTarget:
    """One coding-agent tool that reads ``<skills dir>/<name>/SKILL.md``."""

    name: str
    label: str
    user_dir: tuple[str, ...]
    """Skills directory relative to the home directory."""
    project_dir: tuple[str, ...]
    """Skills directory relative to a project root."""
    executables: tuple[str, ...]
    """Program names whose presence on ``PATH`` marks the tool as installed."""
    config_dirs: tuple[tuple[str, ...], ...]
    """Directories (relative to home) whose presence marks the tool as installed."""
    user_command_dir: tuple[str, ...] | None = None
    """Folder of slash-command files relative to home, for tools that do not run skills as slash commands."""
    project_command_dir: tuple[str, ...] | None = None
    plugins_dir: str | None = None
    """Sub-folder of this package with plugin folders that the tool loads from its skills directory."""


TARGETS: dict[str, AgentTarget] = {
    t.name: t
    for t in (
        AgentTarget("claude", "Claude Code", (".claude", "skills"), (".claude", "skills"), ("claude",), ((".claude",),), plugins_dir="claude_plugins"),
        AgentTarget("cursor", "Cursor", (".cursor", "skills"), (".cursor", "skills"), ("cursor", "cursor-agent"), ((".cursor",),)),
        AgentTarget(
            "opencode",
            "opencode",
            (".config", "opencode", "skills"),
            (".opencode", "skills"),
            ("opencode",),
            ((".config", "opencode"),),
            user_command_dir=(".config", "opencode", "commands"),
            project_command_dir=(".opencode", "commands"),
        ),
        AgentTarget("agents", "Codex / shared agents folder", (".agents", "skills"), (".agents", "skills"), ("codex",), ((".agents",), (".codex",))),
    )
}

TARGET_ALIASES: dict[str, str] = {"codex": "agents", "claude-code": "claude", "claudecode": "claude"}


@dataclass(frozen=True)
class InstallRecord:
    """Outcome for one skill in one target."""

    skill: str
    target: str
    destination: str
    action: Action

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def bundled_skills_dir() -> Path:
    """Directory that holds the skills shipped with this karml installation."""
    return Path(__file__).resolve().parent / "skills"


def bundled_skills() -> list[str]:
    """Names of the bundled skills, sorted."""
    root = bundled_skills_dir()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "SKILL.md").is_file())


def bundled_commands_dir() -> Path:
    """Directory of the slash-command files (``<name>.md``) shipped for tools with a commands folder."""
    return Path(__file__).resolve().parent / "commands"


def bundled_commands() -> list[str]:
    root = bundled_commands_dir()
    return sorted(p.stem for p in root.glob("*.md")) if root.is_dir() else []


def resolve_targets(names: Iterable[str]) -> list[str]:
    """Canonical target names for ``names`` (aliases resolved, order kept, duplicates removed)."""
    out: list[str] = []
    for raw in names:
        name = TARGET_ALIASES.get(raw.lower(), raw.lower())
        if name not in TARGETS:
            known = sorted([*TARGETS, *TARGET_ALIASES])
            raise ValueError(f"unknown target {raw!r}; expected one of {known}")
        if name not in out:
            out.append(name)
    return out


def detect_targets(
    *,
    home: Path | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """Targets whose tool is present: its program is on ``PATH`` or its config directory exists."""
    home = Path.home() if home is None else Path(home)
    found = []
    for target in TARGETS.values():
        on_path = any(which(exe) for exe in target.executables)
        has_dir = any(home.joinpath(*parts).is_dir() for parts in target.config_dirs)
        if on_path or has_dir:
            found.append(target.name)
    return found


def skills_dir(target: str, scope: Scope = "user", *, home: Path | None = None, project_dir: Path | None = None) -> Path:
    """Skills directory of ``target`` for the user or for the project at ``project_dir``."""
    spec = TARGETS[resolve_targets([target])[0]]
    if scope == "user":
        return (Path.home() if home is None else Path(home)).joinpath(*spec.user_dir)
    if scope == "project":
        return (Path.cwd() if project_dir is None else Path(project_dir)).joinpath(*spec.project_dir)
    raise ValueError(f"unknown scope {scope!r}; expected 'user' or 'project'")


def _same_tree(a: Path, b: Path, *, allow_extra: bool = False) -> bool:
    """True if the two directories hold the same files with the same bytes.

    With ``allow_extra`` the installed copy ``b`` may hold more files than the bundled ``a``
    (a tool writes generated files into a plugin folder it has loaded).
    """
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    if allow_extra:
        if not set(files_a) <= set(files_b):
            return False
    elif files_a != files_b:
        return False
    return all(filecmp.cmp(a / rel, b / rel, shallow=False) for rel in files_a)


def bundled_plugins(target: str) -> list[str]:
    """Names of the plugin folders shipped for ``target`` (empty for tools without plugins)."""
    spec = TARGETS[resolve_targets([target])[0]]
    if spec.plugins_dir is None:
        return []
    root = Path(__file__).resolve().parent / spec.plugins_dir
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def install_skills(
    targets: Sequence[str],
    *,
    scope: Scope = "user",
    skills: Sequence[str] | None = None,
    home: Path | None = None,
    project_dir: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    plugins: bool = True,
) -> list[InstallRecord]:
    """Copy bundled skills into the skills directories of ``targets``.

    Parameters
    ----------
    targets
        Target names (see :data:`TARGETS`; aliases allowed).
    scope
        ``"user"`` installs under the home directory, ``"project"`` under ``project_dir``.
    skills
        Skill names to install; all bundled skills when ``None``.
    force
        Replace an installed skill that differs from the bundled copy.
    dry_run
        Report what would be done without writing.
    plugins
        Also install the plugin folders of a target (the Claude Code panel) when all skills are
        installed. They contain code that the tool runs; ``False`` leaves them out.

    Returns
    -------
    list of InstallRecord
        One record per (skill, target). ``action == "conflict"`` marks a skill that
        exists with other content and was left untouched.
    """
    available = bundled_skills()
    chosen = list(available) if skills is None else list(skills)
    unknown = [s for s in chosen if s not in available]
    if unknown:
        raise ValueError(f"unknown skill(s) {unknown}; bundled: {available}")
    source_root = bundled_skills_dir()
    records: list[InstallRecord] = []
    for target in resolve_targets(targets):
        dest_root = skills_dir(target, scope, home=home, project_dir=project_dir)
        plugin_names = bundled_plugins(target) if plugins and skills is None else []
        plugin_root = Path(__file__).resolve().parent / (TARGETS[target].plugins_dir or "")
        items = [(skill, source_root / skill, False) for skill in chosen]
        items += [(f"plugin:{name}", plugin_root / name, True) for name in plugin_names]
        for skill, src, is_plugin in items:
            dest = dest_root / src.name
            if dest.is_symlink() or dest.is_file():
                action: Action = "conflict"   # not a directory we manage
            elif not dest.exists():
                action = "would-install" if dry_run else "installed"
            elif _same_tree(src, dest, allow_extra=is_plugin):
                action = "unchanged"
            elif force:
                action = "would-update" if dry_run else "updated"
            else:
                action = "conflict"
            if action == "installed":
                dest_root.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dest)
            elif action == "updated":
                staging = dest_root / f".{src.name}.karml-new"
                if staging.exists():
                    shutil.rmtree(staging)
                shutil.copytree(src, staging)
                shutil.rmtree(dest)
                os.replace(staging, dest)
            records.append(InstallRecord(skill, target, str(dest), action))
        spec = TARGETS[target]
        parts = spec.user_command_dir if scope == "user" else spec.project_command_dir
        if parts is None:
            continue
        base = (Path.home() if home is None else Path(home)) if scope == "user" else (Path.cwd() if project_dir is None else Path(project_dir))
        command_root = base.joinpath(*parts)
        for command in bundled_commands():
            if command not in chosen:   # a command file goes with the skill of the same name
                continue
            src_file = bundled_commands_dir() / f"{command}.md"
            dest_file = command_root / f"{command}.md"
            if dest_file.is_symlink() or dest_file.is_dir():
                action = "conflict"
            elif not dest_file.exists():
                action = "would-install" if dry_run else "installed"
            elif filecmp.cmp(src_file, dest_file, shallow=False):
                action = "unchanged"
            elif force:
                action = "would-update" if dry_run else "updated"
            else:
                action = "conflict"
            if action in ("installed", "updated"):
                command_root.mkdir(parents=True, exist_ok=True)
                staging_file = command_root / f".{command}.md.karml-new"
                shutil.copyfile(src_file, staging_file)
                os.replace(staging_file, dest_file)
            records.append(InstallRecord(f"command:{command}", target, str(dest_file), action))
    return records
