# ORCA 7 and its GPU path

karml writes ORCA inputs for labelling (`karml sample ... --orca`) and runs ORCA as a reference backend
(`karml cross-check`). This page covers what changes with ORCA 7.0.

## Pointing karml at ORCA

Set `ORCA` to the full path of the program, or pass `--orca-exe`:

```bash
export ORCA=/opt/orca_7_0_0/orca
karml cross-check ... --backend orca --orca-exe /opt/orca_7_0_0/orca --orca-pal 8
```

`orca` on `PATH` is not trusted blindly: on Linux desktops `/usr/bin/orca` is usually the GNOME screen reader.
karml checks that the file is a compiled program with ORCA's module programs beside it, and stops with a
message otherwise. It runs ORCA by its absolute path and adds `<orca folder>` and `<orca folder>/lib` to
`LD_LIBRARY_PATH`.

## What the CUDA builds need

The ORCA 7 CUDA builds link against NVIDIA cuEST (`libcuest.so.0`, version 0.3.0 or newer, built for the same
CUDA series) and the CUDA libraries (runtime, cuBLAS, cuSolver, cuSparse, nvrtc, nvJitLink). cuEST is not
shipped with ORCA and the pip package `nvidia-cuest-cu13` holds only Python bindings. Get the C library from
conda-forge (`conda install -c conda-forge libcuest`) or from NVIDIA's redistributable archive, under NVIDIA's
licence, and put its `lib` folder on `LD_LIBRARY_PATH`. Without it the CUDA build cannot be loaded, also for
CPU-only jobs.

Parallel runs need the OpenMPI version the build names (4.1.8 for `..._openmpi418_...`).

## What runs on the GPU

In ORCA 7.0 the GPU is used for the Coulomb and exchange matrices in the **RI-JK** approximation, and for
their analytic gradient. Exchange-correlation integration, COSX and the correlation step of MP2 stay on the
CPU. The manual documents one switch:

```text
! PBE0 def2-SVP RI-JK def2/JK TightSCF EnGrad
%method
  UseGPU true
end
%pal nprocs 8 end
```

Two consequences:

- **RIJCOSX and RI-J do not use the GPU.** RIJCOSX is ORCA's default for hybrids and the level of karml's
  default labelling keywords (`RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX`). Moving to RI-JK is a change of
  the level of theory. Do not mix RI-JK and RIJCOSX labels in one training set; relabel, or keep the CPU level.
- **Range-separated hybrids** (ωB97 family, CAM-B3LYP, LC-...) are documented as giving incorrect energies with
  `UseGPU` in 7.0.

## `--orca-gpu`

```bash
karml sample bond-scan --geometry mol.xyz --checkpoint m=model_best.json --out scan --orca --orca-gpu \
  --orca-keywords '! RI-MP2 def2-TZVP def2-TZVP/C def2/JK RI-JK TightSCF EnGrad'

karml cross-check ... --backend orca --functional PBE0 --basis def2-SVP \
  --orca-keywords 'RI-JK def2/JK' --orca-gpu --orca-pal 8
```

`--orca-gpu` adds the `%method` block. It first checks the keyword line and refuses, without writing
anything, when the line has no `RI-JK`, selects RIJCOSX / RI-J / NORI, has no JK fitting basis, or names a
range-separated hybrid. karml does not edit the level for you.

ORCA 7.0 documents no option to choose the device, the number of GPUs or a fall-back. The output does show
what happened, and karml records it (`OrcaRunInfo.gpu_requested`, `gpu_used`, `gpu_note`):

- `SETTING UP GPU DATA` before the SCF iterations: the SCF runs on the GPU;
- `RIJK gradient (SHARK) ... GPU`: the gradient runs on the GPU;
- `WARNING: USEGPU is currently only implemented with RIJK! ===> : USEGPU has been disabled`: the level is not
  RI-JK and ORCA ran on the CPU without stopping.

Measured with ORCA 7.0.0 on one RTX 4060 Ti, serial, acetone dimer, def2-TZVP, RI-JK with def2/JK, energy and
gradient: HF 46 s on the CPU and 7 s with the GPU; PBE0 60 s and 27 s (the exchange-correlation part stays on
the CPU). Energies agree to 4e-9 Eh and gradients to 1e-6 Eh/bohr.

RI-MP2 (same dimer, energy and gradient): the MP2 step runs on the CPU only, so the GPU helps little. Fastest was
RI-JK with the GPU and 8 MPI processes (46 s), against 57 s for RIJCOSX on 8 processes. MPI processes share the one
GPU: the GPU part of the SCF took 3 s serially and 14 s with 8 processes.

GPU memory limits the size: for a 98-atom dimer (PBE0/def2-SVP) the SCF ran on the 16 GB card but the RI-JK
gradient stopped with "Failed to allocate device buffer: out of memory", also with a single process. Run the
gradient of such systems on the CPU.

## Other ORCA 7 changes that matter here

- `RIJK-MP2` is a new module with analytic gradients (`! RIJK-MP2 def2-SVP def2/JK def2-SVP/C EnGrad`); it is
  not the same as `RI-JK RI-MP2`.
- The external-optimizer interface can now request a Hessian (an extra 0/1 line in the `.extinp.tmp` file) and
  expects a `.pcgrad` file when point charges and a gradient are requested. `karml-orca-external` does not
  write either yet.
- The `.engrad` format is unchanged.
