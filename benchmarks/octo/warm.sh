#!/bin/bash
set -eu
export PYTHONPATH=upstream OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "$EXPECTED" = cpu ]; then export JAX_PLATFORMS=cpu; fi
../../.venv/bin/python -u bench_warm.py
