---
name: karml-train-physnet
description: Train a PhysNet machine-learned potential with karml from an NPZ data set of energies and forces. Use when the user wants to prepare training data, write or check a `karml physnet-train` YAML configuration, start or monitor a training run, or find the exported checkpoint.
---

# Training PhysNet with karml

## 1. Check the data

`karml physnet-train` reads an NPZ file in the training contract:

| Key | Shape | Unit |
|---|---|---|
| `R` | (n, pad, 3) | Å |
| `Z` | (n, pad) | atomic numbers, 0 = padding |
| `N` | (n,) | number of real atoms |
| `E` | (n,) | eV |
| `F` | (n, pad, 3) | eV/Å, the force (−∇E), not the gradient |

Data straight from PySCF or Molpro are in Hartree and Hartree/Bohr. Convert and split them:

```bash
karml validate --help                                     # check an ingest NPZ against the schema
karml fix-and-split --efd data.npz -o ./splits            # convert units, write train/valid/test
karml fix-and-split --efd data.npz -o ./splits --preserve-units   # data already in eV: split only
```

Before training, load the NPZ and confirm the shapes, that `F` has the sign of a force, and that the energies have
the reference the user intends (total energies, or energies relative to atomic references).

## 2. Write the configuration

Step-based training with a fixed schedule is the recommended recipe:

```yaml
data: data/train.npz
valid_data: data/valid.npz
ckpt_dir: runs/mymodel
tag: mymodel
seed: 0
# model
features: 32
max_degree: 1
num_iterations: 2
cutoff: 6.0
zbl: true
# loss and optimisation
energy_weight: 1.0
forces_weight: 52.91
batch_size: 32
learning_rate: 0.0005
ema_decay: 0.999
objective: valid_forces_mae
transform: none            # no reduce_on_plateau
schedule_fn: cosine_steps  # linear warm-up, then cosine decay over max_steps
lr_warmup_steps: 1000
lr_alpha: 0.01
max_steps: 600000
eval_every_steps: 1000
export_best_json: true     # writes <tag>_best.json, <tag>_final.json, <tag>_history.json
```

Model size, cutoff, loss weights and the number of steps are choices of the user. Ask if they are not given; do not
pick silently. Check every key against `karml physnet-train --help` for the installed version.

`conversion:` in the YAML and `--conversion` on the command line scale the printed errors only (for example
23.060549 to print kcal/mol). They do not change the data.

## 3. Run

```bash
karml physnet-train --config train.yaml
karml physnet-train --config train.yaml --seed 1     # second committee member; use another tag and ckpt_dir
```

- Start with a short smoke run (`max_steps: 300`, `eval_every_steps: 100`) to check that the configuration loads
  and the loss falls. It takes one to two minutes on a CPU for a small model.
- A production run needs a GPU and hours. Write it as a job script; do not start it in an interactive session
  without asking.
- Train at least three seeds if the model will be screened by committee disagreement (skill `karml-hole-scans`).

## 4. After training

- `<ckpt_dir>/<tag>_best.json` holds the weights with the best validation error (EMA weights). It is the portable
  `{params, config}` file that `karml md-system --checkpoint`, `karml sample` and `karml vpt2` read.
- `<tag>_history.json` holds the validation curve. Report the final validation errors of energy and forces with
  their units.
- Validation error alone does not show that a model is safe for MD. Scan for holes before any long simulation
  (skill `karml-hole-scans`).
