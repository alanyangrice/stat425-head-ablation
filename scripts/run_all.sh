#!/usr/bin/env bash
# Full experiment: prompts, ablation (+ no-hint control), Bayesian fits, figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results results_control
[ -f data/prompts.jsonl ] || $PY scripts/prepare_prompts.py
[ -f data/prompts_control.jsonl ] || $PY scripts/add_control_prompts.py
$PY scripts/run_ablation.py
$PY scripts/run_ablation.py --prompts-file prompts_control.jsonl --means-prompts prompts.jsonl \
    --out results_control
bash scripts/fit_all.sh
