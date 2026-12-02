# Sourced at job start: refuse to run without a CUDA device (some nodes fall back to CPU silently).
nvidia-smi -L || { echo "NO nvidia-smi"; exit 7; }
"${PY:-python}" -c "import jax,sys; d=jax.devices(); print('jax', jax.__version__, d); sys.exit(0 if d[0].platform=='gpu' else 7)" || { echo "NO CUDA DEVICE on $(hostname)"; exit 7; }
