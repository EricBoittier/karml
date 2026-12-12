#!/bin/bash
# CPU collection: evaluate missing eval files (incl. the liquid test set if present), fit power laws, plots, report.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); PY=${PY:-python}
export PYTHONPATH=$REPO JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore
"$PY" $REPO/examples/mp2_acodcm/scripts/collect.py --eval-missing
