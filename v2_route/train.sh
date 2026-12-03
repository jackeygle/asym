#!/bin/bash -l
#SBATCH -p gpu-v100-16g
#SBATCH --gpus=1
#SBATCH -c 2
#SBATCH --mem=7G
#SBATCH -t 00:30:00
#SBATCH -o runs/v2/train-%j.log
set -eu
export PYTHONPATH="$(pwd):$(pwd)/.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
../.venv/bin/python -u train_keypoints.py
