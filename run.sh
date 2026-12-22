#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
uv sync --locked
case "${1:-app}" in
  app) exec uv run --frozen python -m indofin.app ;;
  train)
    shift
    uv run --frozen python -m indofin.study "$@"
    uv run --frozen python -m indofin.audit > results/study/audit.json
    uv run --frozen python -m indofin.figures ;;
  verify) exec uv run --frozen python -m indofin.verify ;;
  audit) shift; exec uv run --frozen python -m indofin.audit "$@" ;;
  test)
    HF_HUB_OFFLINE=1 uv run --frozen python -m pytest -q
    if command -v node >/dev/null; then node --test tests/*.test.js; fi ;;
  export)
    mkdir -p dist
    uv run --frozen python - <<'PY'
from pathlib import Path
from indofin.demo import page
from indofin.routing import label_form
Path("dist/IndoFin_Study.html").write_text(page(offline=True), encoding="utf-8")
Path("dist/IndoFin_Review.html").write_text(label_form(), encoding="utf-8")
PY
    ;;
  *) echo 'Usage: bash run.sh [app|train|audit|verify|test|export]' >&2; exit 2 ;;
esac
