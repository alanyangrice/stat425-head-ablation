#!/usr/bin/env bash
# Create the Python env. Needs uv (https://docs.astral.sh/uv/). CUDA 12.8 wheels for RTX 50-series.
set -euo pipefail
cd "$(dirname "$0")"
UV=${UV:-$(command -v uv || echo ~/.local/bin/uv)}
$UV venv --python 3.12 .venv
$UV pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
