---
name: karml-getting-started
description: Orientation for working with karml (machine-learned potentials for molecular simulation with PhysNet, PyCHARMM MLpot and JAX-MD). Use when the user asks what karml can do, which karml command to use, whether the machine is set up for karml, or where checkpoints and CHARMM paths are found.
---

# karml: finding your way

karml trains machine-learned potentials (PhysNet and related models) and runs them in two MD engines, PyCHARMM
(MLpot) and JAX-MD. One checkpoint, written by training, is evaluated by both engines.

## Discover before you guess

Do not invent command names or flags. Ask the installed version:

```bash
karml -h                 # compact top-level help
karml commands           # all subcommands by category
karml examples           # copy-paste invocations
karml <command> --help   # flags of one command
```

## Check the machine first

```bash
karml doctor             # Python, JAX, CHARMM, Packmol: is this machine ready?
karml doctor --json      # the same as a machine-readable report
karml env                # resolved checkpoints and CHARMM paths
```

Run `karml doctor` before proposing a simulation. Without CHARMM or a working JAX install, restrict the work to
what the report shows as available, and say so.

## Which task, which skill or command

| Task | Start with |
|---|---|
| Train a PhysNet model from an NPZ data set | skill `karml-train-physnet`, `karml physnet-train` |
| Look for false minima (holes) in a trained model | skill `karml-hole-scans`, `karml sample bond-scan` |
| Anharmonic vibrational frequencies of one molecule | skill `karml-vpt2`, `karml vpt2` |
| Build a liquid box | `karml liquid-box --help`, `karml make-box --help` |
| Run MD of a liquid or mixture | `karml md-system --help` |
| Write a YAML configuration interactively | `karml configure` |
| Experimental values to compare with (NIST, PubChem) | skill `karml-reference-data`, `karml reference` |
| Look at a structure or trajectory in the terminal | `karml view file.xyz --text` (a still picture, works inside a session); `karml view file.xyz` (interactive, needs the user's own terminal) |
| Run any karml command from a slash command | skill `karml` (`/karml <arguments> [request]`) |

## Rules that hold everywhere

- Units of the training data are eV, eV/Å and Å. Ingest data (PySCF, Molpro) are in Hartree and are converted by
  `karml fix-and-split`. State the units whenever you report a number.
- A portable checkpoint is the `<tag>_best.json` file written by training. Pass it with `--checkpoint`.
- Long runs (training on a GPU, MD, box building) belong in a job script or a background job. Show the command and
  let the user decide where it runs.
- If a command fails for some of the requested items, report which ones. Do not present partial results as complete.
- Documentation: <https://github.com/EricBoittier/karml> (`docs/` in the repository).
