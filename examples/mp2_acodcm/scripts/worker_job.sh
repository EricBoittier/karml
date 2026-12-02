#!/bin/bash
# One GPU worker: K training threads in ONE process (GPUs in exclusive-process mode accept a single CUDA process),
# claiming runs from $MP2_ACODCM_WORK/runlist.jsonl. Several workers (one per GPU) share the claims.
#   sbatch -p gpu --gres=gpu:1 -c 8 --mem=48G -t 2-00:00:00 examples/mp2_acodcm/scripts/worker_job.sh 4 [groups...]
# Needs: MP2_ACODCM_WORK (working dir), PY (python of the karml env); run from the karml repository root.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); PY=${PY:-python}
export PYTHONPATH=$REPO PYTHONWARNINGS=ignore XLA_PYTHON_CLIENT_PREALLOCATE=false TERM=dumb
echo "host $(hostname) start $(date) job ${SLURM_JOB_ID:-} karml $(git -C $REPO rev-parse --short HEAD) work $MP2_ACODCM_WORK"
source $REPO/examples/mp2_acodcm/scripts/cuda_check.sh
SLOTS=$1; shift; G=""; [ $# -gt 0 ] && G="--groups $*"
"$PY" $REPO/examples/mp2_acodcm/scripts/worker_threads.py --slots $SLOTS $G
echo "done $(date)"
