#!/usr/bin/env bash
# Bayesian change-point fits for the pruning curves, then figures. Log: results_pruning/fit.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for o in knowledge refusal; do
  [ -f "results_pruning/diagnostics_$o.csv" ] || $PY analysis/fit_pruning.py --outcome "$o"
done
$PY analysis/plots_pruning.py
echo "FIT_PRUNING DONE"
