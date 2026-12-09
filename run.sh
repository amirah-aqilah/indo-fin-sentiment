#!/bin/bash
# One command to train + evaluate everything:   bash run.sh
# Installs uv if missing, sets up the environment, fine-tunes IndoBERT,
# evaluates all models, and saves results/ + a log for review.
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
mkdir -p results
# point Python straight at the code (works even if macOS/iCloud hides the
# .pth file uv puts in .venv, which makes Python skip it)
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
{
  echo "=== setup ===";    uv sync
  echo "=== test set ==="; uv run python -m indofin.labeling finalize
  echo "=== train ===";    uv run python -m indofin.train
  echo "=== evaluate ==="; uv run python -m indofin.evaluate
  echo "=== DONE ==="
} 2>&1 | tee results/run_log.txt
