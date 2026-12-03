#!/bin/bash -l
#SBATCH --partition=gpu-debug
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:30:00
#SBATCH --output=hierarchy/eval-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl EGL_PLATFORM=surfaceless
.venv/bin/python -u -m hierarchy.control evaluate
