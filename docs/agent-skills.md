# Agent skills

karml ships a small set of *agent skills*: short instruction files (`SKILL.md`) that tell a coding agent how to
use karml correctly. `karml install-skills` copies them into the skills directory of the agent tools on your machine.

| Skill | Covers |
|---|---|
| `karml` | the slash command: `/karml <karml arguments> [request in plain words]` |
| `karml-reference-data` | `karml reference`: experimental values with citations, and how to compare with them |
| `karml-getting-started` | which command for which task, `karml doctor` and `karml env`, units and checkpoints |
| `karml-train-physnet` | the training NPZ contract, a `karml physnet-train` configuration, smoke run and outputs |
| `karml-hole-scans` | `karml sample bond-scan` and `karml sample pimd-beads`, reading the report, labelling |
| `karml-vpt2` | `karml vpt2`, soft modes, mass conventions and what to report |

## The `/karml` slash command

`/karml` runs the karml command line and then does what you ask with the output:

```text
/karml doctor
/karml reference acetone --section phase -- which enthalpy of vaporization fits a 298 K simulation?
/karml vpt2 --checkpoint model_best.json --xyz acetone.xyz and compare the CO stretch with experiment
/karml how do I scan my model for holes?
```

Quick, read-only commands run directly. For training, MD and other long jobs the agent shows the command and asks
first. Interactive commands (`karml view` without `--text`, `karml configure`) need your own terminal.

In Claude Code and Cursor the skill `karml` is the slash command. opencode keeps slash commands in a separate
folder, so the installer also writes `~/.config/opencode/commands/karml.md`. In Codex, call the skill with `$karml`.

## The panel (Claude Code)

`karml-panel` is a pane beside the chat in Claude Code: the commands by task, the flags of the command in use, machine
checks and reference values. It is a separate Claude Code plugin, so there is one copy and Claude Code updates it.
Install it once, at the prompt of a terminal session:

```text
/plugin install karml-panel --marketplace EricBoittier/karml-panel
```

`/karml-panel` opens it. When it opens it reads the commands of the installed karml and installs or updates the
karml skills (`karml install-skills`) if they are missing or out of date. The other tools have no panes and get the
slash command only.

## Install

```bash
karml install-skills                    # every agent tool found on this machine, for your user
karml install-skills --list             # bundled skills, detected tools and directories; writes nothing
karml install-skills --dry-run          # show what would be copied
karml install-skills --target claude --target opencode
karml install-skills --scope project    # into the current project instead of the home directory
```

| `--target` | Tool | User scope | Project scope |
|---|---|---|---|
| `claude` | Claude Code | `~/.claude/skills` | `.claude/skills` |
| `cursor` | Cursor | `~/.cursor/skills` | `.cursor/skills` |
| `opencode` | opencode | `~/.config/opencode/skills` | `.opencode/skills` |
| `agents` (alias `codex`) | Codex and other tools that read the shared folder | `~/.agents/skills` | `.agents/skills` |

`--target auto` (the default) installs for the tools that are detected: the program is on `PATH` or its
configuration directory exists. `--target all` installs for every tool in the table.

opencode and Cursor also read `~/.claude/skills` and `~/.agents/skills`. With several targets the same skill is
then found more than once; the copies are identical, so this is harmless. To keep a single copy, install for one
target only, for example `--target claude`.

Each skill is a directory `<skills dir>/<name>/SKILL.md`. The command only writes directories named after the
bundled skills. A skill that is already installed with different content, for example because you edited it or it
comes from an older karml version, is left untouched and the command returns a nonzero exit code; `--force`
replaces it. Rerun the command after upgrading karml to update the skills.

## Python

```python
from karml.agent_skills import bundled_skills, detect_targets, install_skills

records = install_skills(detect_targets(), scope="user")
for r in records:
    print(r.skill, r.target, r.action, r.destination)
```

## Adding a skill

Add `karml/agent_skills/skills/<name>/SKILL.md` with `name` (equal to the directory name) and `description` in the
front matter. Name only commands that exist in `karml commands`; a unit test checks this.
