#!/bin/sh
set -eu
EXPERIMENT_ROOT=/datapool/BESTTOOLBOX/gpu-daemon/data/results/precision_ablation_20261013
EXPERIMENT_PYTHON=/datapool/BESTTOOLBOX/gpu-daemon/.conda/bin/python
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export PYTHONDONTWRITEBYTECODE=1
"$EXPERIMENT_PYTHON" -u "$EXPERIMENT_ROOT/supplement.py" prepare-build
"$EXPERIMENT_PYTHON" -u "$EXPERIMENT_ROOT/supplement.py" run
