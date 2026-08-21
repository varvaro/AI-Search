#!/usr/bin/env bash
# Retrieval regression wrapper for AI-Search-LH-overnight.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/../AI Search/.venv/bin/python" ]]; then
  PYTHON="$ROOT/../AI Search/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

echo "project root: $ROOT"
echo "git branch:   $(git branch --show-current 2>/dev/null || echo '(unknown)')"
echo "git commit:   $(git rev-parse --short HEAD 2>/dev/null || echo '(unknown)')"
echo "git status:"
git status --short || true
echo "python:       $PYTHON"
echo

"$PYTHON" -m benchmark.run_retrieval_regression "$@"

echo
echo "latest retrieval regression artifact:"
shopt -s nullglob
artifacts=(benchmark/runs/retrieval_regression_*.json)
if ((${#artifacts[@]} == 0)); then
  echo "(none found under benchmark/runs/)"
else
  latest="$(ls -1t "${artifacts[@]}" | head -n 1)"
  echo "$latest"
fi
