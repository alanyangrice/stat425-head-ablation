#!/usr/bin/env bash
# Bayesian fits (prior sensitivity: regularized horseshoe vs Normal) and figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for b in sycophancy_did refusal_harmful refusal_harmless; do
  $PY analysis/fit_hierarchical.py --behavior "$b" --prior horseshoe
done
for b in sycophancy_did refusal_harmful; do
  $PY analysis/fit_hierarchical.py --behavior "$b" --prior normal
done
$PY analysis/plots.py --prior horseshoe
echo "FIT_ALL DONE"
