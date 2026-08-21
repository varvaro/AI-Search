#!/usr/bin/env bash
# Unattended overnight LongHorizon-Harness launcher for AI-Search-LH-overnight.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TASK="${LHH_TASK:-$ROOT/lh_tasks/ai_search_retrieval_optimization.md}"
MAX_ROUNDS="${LHH_MAX_ROUNDS:-30}"
STAMP="$(date +%Y%m%dT%H%M%SZ)"
RUNTIME_ROOT="$ROOT/.lh-harness"
LOG_DIR="$RUNTIME_ROOT/logs"
RUNS_DIR="$RUNTIME_ROOT/runs"
LOG_FILE="$LOG_DIR/overnight_${STAMP}.log"
CONSOLE_LOG="$RUNTIME_ROOT/lhh_run_console.log"
PILOT_ROOT="${LH_OVERNIGHT_PILOT:-$HOME/Documents/AI-Search-LH-pilot}"

if [[ ! -f "$TASK" ]]; then
  echo "ERROR: task file not found: $TASK" >&2
  exit 1
fi

find_lh_overnight() {
  local candidate
  for candidate in \
    "$PILOT_ROOT/bin/lh-overnight" \
    "$HOME/.local/bin/lh-overnight"; do
    if [[ -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

ensure_runtime_layout() {
  mkdir -p "$LOG_DIR" "$RUNS_DIR" "$RUNTIME_ROOT"
}

record_run_pointer() {
  local run_id="$1"
  local run_dir="${2:-}"
  LHH_POINTER_RUN_ID="$run_id" \
  LHH_POINTER_RUN_DIR="$run_dir" \
  LHH_POINTER_LOG_FILE="$LOG_FILE" \
  LHH_POINTER_CONSOLE_LOG="$CONSOLE_LOG" \
  LHH_POINTER_ROOT="$ROOT" \
  python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

payload = {
    "run_id": os.environ["LHH_POINTER_RUN_ID"],
    "mode": "lh-overnight",
    "run_dir": os.environ.get("LHH_POINTER_RUN_DIR", ""),
    "log_file": os.environ["LHH_POINTER_LOG_FILE"],
    "console_log": os.environ["LHH_POINTER_CONSOLE_LOG"],
    "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
Path(os.environ["LHH_POINTER_ROOT"], ".lh-harness", "current_run.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
}

notify_done() {
  local exit_code="$1"
  /usr/bin/osascript -e \
    "display notification \"Exit code ${exit_code}. Log: .lh-harness/logs/\" with title \"LHH overnight\" subtitle \"Běh dokončen\"" \
    2>/dev/null || true
  /usr/bin/say -v "Zuzana" "Míro, právě doběhl LongHorizon Harness. Zkontroluj to." \
    2>/dev/null || true
}

resolve_run_after_overnight() {
  local pilot_logs="$PILOT_ROOT/logs"
  local latest_log_dir run_id pilot_run_dir
  [[ -d "$pilot_logs" ]] || return 0
  latest_log_dir="$(ls -1t "$pilot_logs" 2>/dev/null | head -n 1 || true)"
  [[ -n "$latest_log_dir" ]] || return 0
  if [[ -f "$pilot_logs/$latest_log_dir/harness-run-id.txt" ]]; then
    run_id="$(tr -d '[:space:]' < "$pilot_logs/$latest_log_dir/harness-run-id.txt")"
    pilot_run_dir="$PILOT_ROOT/runs/$run_id"
    record_run_pointer "$run_id" "$pilot_run_dir"
    echo "pilot run_id: $run_id" >> "$LOG_FILE"
  fi
}

LH_OVERNIGHT="$(find_lh_overnight)" || {
  echo "ERROR: lh-overnight wrapper not found (expected under $PILOT_ROOT/bin/)" >&2
  exit 127
}

echo ">>> validating lh-overnight (dry-run, no runtime dirs created yet)"
if ! "$LH_OVERNIGHT" \
  --task "$TASK" \
  --workspace "$ROOT" \
  --max-rounds "$MAX_ROUNDS" \
  --dry-run >/dev/null; then
  echo "ERROR: lh-overnight validation failed; refusing to start" >&2
  echo "hint: commit tracked project files; runtime under .lh-harness/ is ignored" >&2
  exit 2
fi

ensure_runtime_layout
echo ">>> mode: lh-overnight ($LH_OVERNIGHT)" | tee "$LOG_FILE"

set +e
"$LH_OVERNIGHT" \
  --task "$TASK" \
  --workspace "$ROOT" \
  --max-rounds "$MAX_ROUNDS" \
  2>&1 | tee -a "$LOG_FILE" "$CONSOLE_LOG"
EXIT_CODE=${PIPESTATUS[0]}
set -e

resolve_run_after_overnight
echo ">>> finished mode=lh-overnight exit=$EXIT_CODE" | tee -a "$LOG_FILE"
notify_done "$EXIT_CODE"
exit "$EXIT_CODE"
