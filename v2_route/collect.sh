#!/bin/bash -l
#SBATCH -p batch-milan,batch-skl
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 00:40:00
#SBATCH -o runs/v2/data-%j.log
set -eu
export PYTHONPATH="$(pwd):$(pwd)/.." MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for shard in {0..9}; do
    ../.venv/bin/python collect_keypoints.py "$shard"
done
