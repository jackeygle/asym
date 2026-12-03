#!/bin/bash -l
#SBATCH -p batch-milan
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 00:25:00
#SBATCH -o runs/v2/export-%j.log
set -eu
export PYTHONPATH="$(pwd):$(pwd)/.." MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
../.venv/bin/python -u export_failed_games.py
