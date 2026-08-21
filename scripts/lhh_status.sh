#!/usr/bin/env bash
# Live status for a LongHorizon-Harness run in AI-Search-LH-overnight.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNS_DIR="$ROOT/.lh-harness/runs"
POINTER="$ROOT/.lh-harness/current_run.json"

python3 - "$ROOT" "$RUNS_DIR" "$POINTER" <<'PY'
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
runs_dir = Path(sys.argv[2])
pointer = Path(sys.argv[3])


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def newest_run_dir() -> Path | None:
    if not runs_dir.is_dir():
        return None
    candidates = [
        p
        for p in runs_dir.iterdir()
        if p.is_dir() and p.name not in {"latest"}
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def resolve_run() -> tuple[str, Path | None, str]:
    meta = read_json(pointer)
    if meta:
        run_id = str(meta.get("run_id") or "").strip()
        run_dir_raw = str(meta.get("run_dir") or "").strip()
        mode = str(meta.get("mode") or "unknown")
        if run_dir_raw:
            run_dir = Path(run_dir_raw)
            if run_dir.is_dir():
                return run_id or run_dir.name, run_dir, mode
        if run_id and (runs_dir / run_id).is_dir():
            return run_id, runs_dir / run_id, mode

    latest = runs_dir / "latest"
    if latest.is_symlink():
        target = latest.resolve()
        if target.is_dir():
            return target.name, target, "lh-harness"

    fallback = newest_run_dir()
    if fallback is not None:
        return fallback.name, fallback, "lh-harness"
    return "(none)", None, "unknown"


def process_running() -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-fl", "lh-harness"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        out = ""
    if "lh-harness run" in out or "lh-harness" in out:
        return True
    try:
        out2 = subprocess.check_output(["pgrep", "-fl", "lh-overnight"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        out2 = ""
    return "lh-overnight" in out2


def load_events(run_dir: Path) -> list[dict]:
    events_path = run_dir / "lh_harness" / "role_orchestration" / "events.jsonl"
    if not events_path.is_file():
        return []
    events: list[dict] = []
    try:
        for line in events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
    except OSError:
        return []
    return events


def role_states(events: list[dict]) -> tuple[int, dict[str, str]]:
    last_round = 0
    roles = {"Manager": "idle", "Executor": "idle", "Auditor": "idle"}

    for event in events:
        round_no = event.get("round")
        if isinstance(round_no, int):
            last_round = max(last_round, round_no)

        name = str(event.get("event") or "")
        status = str(event.get("status") or "")

        if name == "manager_round_start":
            roles["Manager"] = "running"
        elif name == "manager_round_done":
            roles["Manager"] = status or "done"
        elif name == "executor_role_start":
            roles["Executor"] = "running"
        elif name == "executor_role_done":
            roles["Executor"] = status or "done"
        elif name == "auditor_role_start":
            roles["Auditor"] = "running"
        elif name == "auditor_role_done":
            roles["Auditor"] = status or "done"
        elif name == "agent_runtime_failed":
            phase = str(event.get("phase") or "")
            if phase == "manager":
                roles["Manager"] = "failed"
            elif phase == "executor":
                roles["Executor"] = "failed"
            elif phase == "auditor":
                roles["Auditor"] = "failed"

    return last_round, roles


def format_last_event(event: dict | None) -> str:
    if not event:
        return "(no events yet)"
    parts = [str(event.get("event") or "unknown")]
    if event.get("round") is not None:
        parts.append(f"round={event['round']}")
    if event.get("phase"):
        parts.append(f"phase={event['phase']}")
    if event.get("role"):
        parts.append(f"role={event['role']}")
    if event.get("status"):
        parts.append(f"status={event['status']}")
    if event.get("kind"):
        parts.append(f"kind={event['kind']}")
    if event.get("message"):
        msg = " ".join(str(event["message"]).split())
        parts.append(msg[:120])
    return " · ".join(parts)


run_id, run_dir, mode = resolve_run()
running = process_running()
events = load_events(run_dir) if run_dir else []
last_round, roles = role_states(events)
last_event = events[-1] if events else None

report = read_json(run_dir / "lh_harness" / "report.json") if run_dir else None
harness_status = str(report.get("status") or "n/a") if report else ("running" if running else "n/a")
rounds_run = report.get("rounds_run") if report else last_round
abort_reason = str(report.get("abort_reason") or "") if report else ""

now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
print(f"LHH status @ {now}")
print(f"process:   {'RUNNING' if running else 'not running'}")
print(f"run_id:    {run_id}")
print(f"mode:      {mode}")
print(f"run_dir:   {run_dir if run_dir else '(unknown)'}")
print(f"harness:   {harness_status}")
if rounds_run is not None:
    print(f"round:     {rounds_run}" + (f"/{report.get('max_rounds')}" if report and report.get("max_rounds") else ""))
else:
    print(f"round:     {last_round or 0}")
if abort_reason:
    print(f"abort:     {abort_reason}")
print(f"Manager:   {roles['Manager']}")
print(f"Executor:  {roles['Executor']}")
print(f"Auditor:   {roles['Auditor']}")
print(f"last_evt:  {format_last_event(last_event)}")
PY
