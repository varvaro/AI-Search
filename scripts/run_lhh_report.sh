#!/usr/bin/env bash
# Build benchmark/runs/nightly/latest_report.md from the newest nightly run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NIGHTLY_ROOT="benchmark/runs/nightly"
OUT="${NIGHTLY_ROOT}/latest_report.md"

if [[ ! -d "${NIGHTLY_ROOT}" ]]; then
  echo "ERROR: no nightly directory at ${NIGHTLY_ROOT}" >&2
  exit 1
fi

# Newest stamped folder YYYY-MM-DD_HH-MM (lexicographic order matches chronology).
shopt -s nullglob
night_dirs=( "${NIGHTLY_ROOT}"/[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9] )
if ((${#night_dirs[@]} == 0)); then
  echo "ERROR: no nightly runs under ${NIGHTLY_ROOT}" >&2
  exit 1
fi
# Sort descending; pick first.
LATEST="$(printf '%s\n' "${night_dirs[@]}" | LC_ALL=C sort -r | head -n 1)"
SUMMARY="${LATEST}/summary.md"
GIT_INFO="${LATEST}/git_info.txt"

if [[ ! -f "${SUMMARY}" ]]; then
  echo "ERROR: missing ${SUMMARY}" >&2
  exit 1
fi

# Prefer Python from the same fallback chain as the wrappers (JSON parsing only).
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/../AI Search/.venv/bin/python" ]]; then
  PYTHON="$ROOT/../AI Search/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

export LHH_REPORT_LATEST="${LATEST}"
export LHH_REPORT_SUMMARY="${SUMMARY}"
export LHH_REPORT_GIT_INFO="${GIT_INFO}"
export LHH_REPORT_OUT="${OUT}"

"$PYTHON" - <<'PY'
from __future__ import annotations

import json
import os
import re
from pathlib import Path

latest = Path(os.environ["LHH_REPORT_LATEST"])
summary_path = Path(os.environ["LHH_REPORT_SUMMARY"])
git_info_path = Path(os.environ["LHH_REPORT_GIT_INFO"])
out_path = Path(os.environ["LHH_REPORT_OUT"])

summary = summary_path.read_text(encoding="utf-8")
git_info = git_info_path.read_text(encoding="utf-8") if git_info_path.exists() else ""

def _field(pattern: str, text: str, default: str = "(unknown)") -> str:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else default

stamp = _field(r"\*\*datum:\*\*\s*(.+)", summary, latest.name)
branch = _field(r"\*\*branch:\*\*\s*`([^`]+)`", summary)
commit_line = _field(r"\*\*commit:\*\*\s*(.+)", summary)
sha_short = _field(r"sha_short:\s*(\S+)", git_info, "")
sha_full = _field(r"^sha:\s*(\S+)", git_info, "")
if not sha_short and commit_line:
    m = re.search(r"`([0-9a-f]+)`", commit_line)
    sha_short = m.group(1) if m else commit_line

# Parse table statuses from summary.md
reg_status = "(unknown)"
acc_status = "(unknown)"
for line in summary.splitlines():
    if "Retrieval regression" in line and "|" in line:
        parts = [p.strip() for p in line.split("|")]
        # | Test | Stav | Log | Artefakt |
        if len(parts) >= 4:
            reg_status = parts[2]
    if "NDS acceptance" in line and "|" in line:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 4:
            acc_status = parts[2]

reg_pass = reg_status.upper().startswith("PASS")
acc_pass = acc_status.upper().startswith("PASS")

# Regression JSON inside nightly folder (copied by run_lhh_night.sh)
reg_artifacts = sorted(latest.glob("retrieval_regression_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
reg_data = None
if reg_artifacts:
    reg_data = json.loads(reg_artifacts[0].read_text(encoding="utf-8"))

acc_dir = latest / "reports"
acc_artifacts = sorted(acc_dir.glob("acceptance_nds_smichov_*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if acc_dir.is_dir() else []
acc_excerpt = ""
if acc_artifacts:
    text = acc_artifacts[0].read_text(encoding="utf-8")
    # Keep a short head for the report.
    acc_excerpt = "\n".join(text.splitlines()[:40])

latency_lines: list[str] = []
baseline_lines: list[str] = []
has_blocking_regression = False
has_metric_changes = False

if reg_data:
    agg = reg_data.get("aggregate") or {}
    if agg.get("mean_latency_ms") is not None:
        latency_lines.append(f"- mean_latency_ms: **{agg['mean_latency_ms']}**")
    if agg.get("max_latency_ms") is not None:
        latency_lines.append(f"- max_latency_ms: **{agg['max_latency_ms']}**")
    latency_lines.append(f"- hit_count: {agg.get('hit_count')} / miss_count: {agg.get('miss_count')} / errored: {agg.get('errored_count')}")

    comp = reg_data.get("comparison")
    if isinstance(comp, dict):
        has_blocking_regression = bool(comp.get("has_regression"))
        deltas = comp.get("aggregate_deltas") or {}
        if deltas:
            baseline_lines.append("Aggregate deltas vs baseline:")
            for key, delta in deltas.items():
                baseline_lines.append(f"- {key}: {delta:+.4f}")
                if isinstance(delta, (int, float)) and abs(float(delta)) > 1e-9:
                    has_metric_changes = True
        improved = comp.get("improved") or []
        regressed = comp.get("regressed") or []
        if improved:
            has_metric_changes = True
            baseline_lines.append(f"- improved cases: {len(improved)}")
            for entry in improved[:10]:
                baseline_lines.append(f"  - `{entry.get('id')}`: {', '.join(entry.get('reasons') or [])}")
        if regressed:
            has_metric_changes = True
            baseline_lines.append(f"- regressed cases: {len(regressed)}")
            for entry in regressed[:10]:
                note = " [known limitation]" if entry.get("known_limitation") else ""
                baseline_lines.append(
                    f"  - `{entry.get('id')}`: {', '.join(entry.get('reasons') or [])}{note}"
                )
        blocking = comp.get("blocking_regression_ids") or []
        if blocking:
            baseline_lines.append("- blocking_regression_ids: " + ", ".join(f"`{i}`" for i in blocking))
        if not comp.get("same_index", True):
            has_metric_changes = True
            baseline_lines.append("- WARNING: baseline and current index fingerprints differ")
    else:
        baseline_lines.append("(no comparison block in regression artifact — run may have used --no-baseline)")

if not latency_lines:
    latency_lines.append("(latency not available)")
if not baseline_lines:
    baseline_lines.append("(baseline comparison not available)")

# Automatic verdict (report rules):
# FAIL  — regression failed / blocking regression
# KEEP  — both tests passed, no regression, no metric changes
# REVIEW — tests passed but metric changes, or acceptance failed while regression ok
if (not reg_pass) or has_blocking_regression or "FAIL" in reg_status.upper():
    verdict = "FAIL"
elif reg_pass and acc_pass and not has_blocking_regression and not has_metric_changes:
    verdict = "KEEP"
else:
    verdict = "REVIEW"

reg_art_rel = f"{latest.name}/{reg_artifacts[0].name}" if reg_artifacts else "(none)"
acc_art_rel = f"{latest.name}/reports/{acc_artifacts[0].name}" if acc_artifacts else "(none)"

lines = [
    "# LHH nightly latest report",
    "",
    f"- **datum běhu:** {stamp}",
    f"- **nightly dir:** `{latest.as_posix()}`",
    f"- **branch:** `{branch}`",
    f"- **git SHA:** `{sha_short or '(unknown)'}`" + (f" (`{sha_full}`)" if sha_full and sha_full != '(unknown)' else ""),
    f"- **automatický verdict:** **{verdict}**",
    "",
    "## 1. Regression stav",
    "",
    f"- status (summary): **{reg_status}**",
    f"- artifact: `{reg_art_rel}`",
    f"- blocking regression: **{'yes' if has_blocking_regression else 'no'}**",
    "",
    "## 2. Acceptance stav",
    "",
    f"- status (summary): **{acc_status}**",
    f"- artifact: `{acc_art_rel}`",
    "",
]
if acc_excerpt:
    lines += ["### Acceptance report excerpt", "", "```markdown", acc_excerpt, "```", ""]

lines += [
    "## 3. Latency",
    "",
    *latency_lines,
    "",
    "## 4. Změny proti baseline",
    "",
    *baseline_lines,
    "",
    "## 5. Verdict rules",
    "",
    "- **KEEP** — žádná regrese a testy prošly (bez změn metrik)",
    "- **REVIEW** — testy prošly, ale jsou změny metrik (nebo acceptance neprošla)",
    "- **FAIL** — regression selhal / blocking regression",
    "",
    "## Source summary.md",
    "",
    "```markdown",
    summary.rstrip(),
    "```",
    "",
]

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote: {out_path}")
print(f"nightly: {latest}")
print(f"verdict: {verdict}")
PY
