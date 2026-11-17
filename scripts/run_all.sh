#!/usr/bin/env bash
# Full experiment: build prompts, ablate every head, fit the Bayesian models. Log: results/run_all.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results
[ -f data/prompts.jsonl ] || $PY scripts/prepare_prompts.py
$PY scripts/run_ablation.py
for b in sycophancy refusal_harmful refusal_harmless; do
  $PY analysis/fit_hierarchical.py --behavior "$b" --prior normal
done
for b in sycophancy refusal_harmful; do
  $PY analysis/fit_hierarchical.py --behavior "$b" --prior horseshoe
done
echo "RUN_ALL DONE"
