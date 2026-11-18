#!/usr/bin/env bash
# Dose-response: remove the top-k refusal heads (k = 1..67) and size-matched random sets, then
# knowledge benchmarks, refusal/sycophancy benchmarks + judge, Bayesian fits and figure.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results_bench_dose results_safety_dose
$PY scripts/run_benchmarks.py --variant-set dose --out results_bench_dose
$PY scripts/run_behavior_benchmarks.py --stage gen --variant-set dose --out results_safety_dose
$PY scripts/run_behavior_benchmarks.py --stage judge --out results_safety_dose
$PY analysis/fit_benchmarks.py --results results_bench_dose
$PY analysis/fit_behavior_benchmarks.py --results results_safety_dose
$PY analysis/plot_dose.py
echo "DOSE DONE"
