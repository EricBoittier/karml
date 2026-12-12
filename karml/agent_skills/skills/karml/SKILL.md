---
name: karml
description: Run the karml command line from a slash command, optionally followed by a request in plain words. Use when the user types /karml, gives a karml command line to run, or asks to run a karml command and then do something with its output.
argument-hint: "[karml arguments] [-- or plain words: what to do with the result]"
---

# /karml: the karml CLI with a prompt

The text after the command is the input. It holds a karml command line, a request in plain words, or both:

| Input | Meaning |
|---|---|
| `doctor` | run `karml doctor`, report the result |
| `vpt2 --checkpoint m.json --xyz mol.xyz -- compare the CO stretch with experiment` | run the command, then do what follows `--` |
| `reference acetone --section phase and tell me which enthalpy of vaporization to use at 298 K` | the command ends where the words stop being arguments; the rest is the request |
| `how do I scan my model for holes?` | no command given: find the right one (below) and propose it |
| *(nothing)* | run `karml commands` and ask what the user wants to do |

## Steps

1. **Split the input.** A first word that is a karml subcommand starts a command line. Check with
   `karml commands --json` (groups, names, one-line summaries) when unsure. Text after a bare `--`, or trailing
   words that are not flags or values, is the request.
2. **Check the flags.** Run `karml <command> --help` before the first use of a command in a session. Do not invent
   flags; if the user's flag does not exist, say so and show the close ones.
3. **Decide whether to run it.**
   - Quick and read-only: run it. This covers `commands`, `examples`, `doctor`, `env`, `reference`, `view --list`,
     `view FILE --text` (a picture of the structure as text: the way to look at a structure from inside a session),
     `install-skills --list`, `validate` and any `--help`.
   - Quick but computing and writing files (`sample bond-scan`, `vpt2` on a small molecule): run it when the user
     gave the command; say where the output goes.
   - Long, GPU-bound or writing large outputs (`physnet-train`, `md-system`, `liquid-box`, `make-box`, PySCF
     commands, `sample pimd-beads` with many steps): show the exact command and ask before running, or write a job
     script if the user works on a cluster.
   - Interactive (`configure`, `view` without `--text`): these need the user's terminal. Give the command to run there; in Claude
     Code a line that starts with `!` runs in the session's terminal.
4. **Run it as given.** Keep the user's arguments in their order. Add `--json` only where the command has it and you
   need to read the result.
5. **Answer the request** from the real output. Quote numbers with their units. If the command failed, or failed
   for some of the requested items, show the error and stop; do not fill gaps from memory.

## Related skills

`karml-getting-started` (orientation), `karml-train-physnet`, `karml-hole-scans`, `karml-vpt2`,
`karml-reference-data` (experimental values for comparison).
