#!/bin/bash -l
#SBATCH -p batch-milan,batch-skl
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 01:40:00
#SBATCH -o runs/v2/compare-%j.log
set -eu
export PYTHONPATH="$(pwd):$(pwd)/.." MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for shard in 0 1 2 3; do
    ../.venv/bin/python -u evaluate.py "$shard" "$@"
done
if [[ $# -eq 0 ]]; then
    ../.venv/bin/python summarize.py
fi
