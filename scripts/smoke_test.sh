#!/usr/bin/env bash
# Small end-to-end check: tiny prompt sets, 2 layers x 2 heads, tiny Bayesian fit.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/prepare_prompts.py --out data_smoke --n-syc 20 --n-mmlu-candidates 60 \
    --n-harmful 20 --n-harmless 20
$PY scripts/run_ablation.py --data data_smoke --out results_smoke --layers 0,14 --heads 0-1
$PY analysis/fit_hierarchical.py --results results_smoke --behavior sycophancy --draws 200 --tune 200
echo "SMOKE TEST PASSED"
