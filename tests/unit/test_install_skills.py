"""Agent skills: bundled content, target resolution and installation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from karml.agent_skills import (
    TARGETS,
    bundled_skills,
    bundled_skills_dir,
    detect_targets,
    install_skills,
    resolve_targets,
    skills_dir,
)
from karml.cli import install_skills as cli
from karml.cli.registry import KARML_COMMANDS


def test_bundled_skills_have_valid_frontmatter():
    names = bundled_skills()
    assert "karml-getting-started" in names
    for name in names:
        text = (bundled_skills_dir() / name / "SKILL.md").read_text(encoding="utf-8")
        assert text.startswith("---\n")
        header = text.split("---\n", 2)[1]
        fields = dict(line.split(": ", 1) for line in header.strip().splitlines())
        assert fields["name"] == name            # the Agent Skills format requires name == directory
        assert 20 < len(fields["description"]) <= 1024


def test_skills_name_only_registered_commands():
    """A skill must not teach a command that this version does not have."""
    import re

    for name in bundled_skills():
        text = (bundled_skills_dir() / name / "SKILL.md").read_text(encoding="utf-8")
        code = "\n".join(re.findall(r"```bash\n(.*?)```", text, flags=re.S))
        used = set(re.findall(r"^karml ([a-z][a-z0-9-]*)", code, flags=re.M)) | set(re.findall(r"`karml ([a-z][a-z0-9-]*)", text))
        assert used, name
        assert used <= set(KARML_COMMANDS), sorted(used - set(KARML_COMMANDS))


def test_resolve_targets_aliases_and_errors():
    assert resolve_targets(["codex", "agents", "Claude-Code"]) == ["agents", "claude"]
    with pytest.raises(ValueError, match="unknown target"):
        resolve_targets(["emacs"])


def test_skills_dir_per_target(tmp_path: Path):
    assert skills_dir("claude", "user", home=tmp_path) == tmp_path / ".claude" / "skills"
    assert skills_dir("opencode", "user", home=tmp_path) == tmp_path / ".config" / "opencode" / "skills"
    assert skills_dir("opencode", "project", project_dir=tmp_path) == tmp_path / ".opencode" / "skills"
    assert skills_dir("codex", "user", home=tmp_path) == tmp_path / ".agents" / "skills"


def test_detect_targets_by_program_and_directory(tmp_path: Path):
    assert detect_targets(home=tmp_path, which=lambda exe: None) == []
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    found = detect_targets(home=tmp_path, which=lambda exe: "/bin/claude" if exe == "claude" else None)
    assert found == ["claude", "opencode"]


def test_install_is_idempotent_and_keeps_user_edits(tmp_path: Path):
    first = install_skills(["claude", "opencode"], home=tmp_path)
    assert {r.action for r in first} == {"installed"}
    assert len(first) == 2 * len(bundled_skills()) + 1     # + the opencode slash-command file
    command = tmp_path / ".config" / "opencode" / "commands" / "karml.md"
    assert "$ARGUMENTS" in command.read_text(encoding="utf-8")
    assert not (tmp_path / ".claude" / "commands").exists()   # Claude Code runs the skill itself as /karml
    skill = tmp_path / ".claude" / "skills" / "karml-vpt2" / "SKILL.md"
    assert skill.read_bytes() == (bundled_skills_dir() / "karml-vpt2" / "SKILL.md").read_bytes()

    assert {r.action for r in install_skills(["claude"], home=tmp_path)} == {"unchanged"}
    assert {r.action for r in install_skills(["opencode"], home=tmp_path)} == {"unchanged"}
    command.write_text("mine\n", encoding="utf-8")
    actions = {r.skill: r.action for r in install_skills(["opencode"], home=tmp_path)}
    assert actions["command:karml"] == "conflict" and command.read_text(encoding="utf-8") == "mine\n"

    skill.write_text("edited by the user\n", encoding="utf-8")
    by_skill = {r.skill: r.action for r in install_skills(["claude"], home=tmp_path)}
    assert by_skill["karml-vpt2"] == "conflict"
    assert skill.read_text(encoding="utf-8") == "edited by the user\n"

    by_skill = {r.skill: r.action for r in install_skills(["claude"], home=tmp_path, force=True)}
    assert by_skill["karml-vpt2"] == "updated"
    assert skill.read_bytes() == (bundled_skills_dir() / "karml-vpt2" / "SKILL.md").read_bytes()


def test_dry_run_writes_nothing_and_unknown_skill_fails(tmp_path: Path):
    records = install_skills(list(TARGETS), scope="project", project_dir=tmp_path, dry_run=True)
    assert {r.action for r in records} == {"would-install"}
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="unknown skill"):
        install_skills(["claude"], home=tmp_path, skills=["nope"])


def test_install_leaves_other_skills_alone(tmp_path: Path):
    other = tmp_path / ".claude" / "skills" / "my-own-skill"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text("mine\n", encoding="utf-8")
    install_skills(["claude"], home=tmp_path, force=True)
    assert (other / "SKILL.md").read_text(encoding="utf-8") == "mine\n"


def test_cli_project_install_json_and_conflict_exit_code(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    argv = ["--target", "cursor", "--scope", "project", "--project-dir", str(tmp_path), "--skill", "karml-vpt2", "--json"]
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["conflicts"] == 0
    assert out["records"][0]["action"] == "installed"
    dest = tmp_path / ".cursor" / "skills" / "karml-vpt2" / "SKILL.md"
    assert dest.is_file()

    dest.write_text("changed\n", encoding="utf-8")
    assert cli.main(argv) == 1          # an existing, different skill is an incomplete install
    assert dest.read_text(encoding="utf-8") == "changed\n"
    assert cli.main([*argv, "--force"]) == 0


def test_slash_command_file_matches_the_karml_skill():
    """The opencode command is the skill body plus the argument placeholder: one text, two homes."""
    from karml.agent_skills import bundled_commands, bundled_commands_dir

    assert bundled_commands() == ["karml"]
    skill_body = (bundled_skills_dir() / "karml" / "SKILL.md").read_text(encoding="utf-8").split("---\n", 2)[2]
    command = (bundled_commands_dir() / "karml.md").read_text(encoding="utf-8")
    assert command.endswith(skill_body)
    assert "$ARGUMENTS" not in skill_body


def test_the_panel_is_not_copied_by_the_installer(tmp_path: Path):
    """The Claude Code panel is a separate plugin; the installer copies skills only."""
    records = install_skills(["claude"], home=tmp_path)
    assert all(not r.skill.startswith("plugin:") for r in records)
    assert not (tmp_path / ".claude" / "skills" / "karml-panel").exists()
