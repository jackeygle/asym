#!/bin/bash
set -eu
export PYTHONPATH=upstream:../.. MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
../../.venv/bin/python -u dock_pilot.py
