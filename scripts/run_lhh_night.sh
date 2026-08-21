#!/usr/bin/env bash
# Nightly orchestrator: runs existing LHH benchmark wrappers and writes a summary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y-%m-%d_%H-%M)"
NIGHT_DIR="benchmark/runs/nightly/${STAMP}"
mkdir -p "$NIGHT_DIR"

BRANCH="$(git branch --show-current 2>/dev/null || echo '(unknown)')"
SHA="$(git rev-parse HEAD 2>/dev/null || echo '(unknown)')"
SHA_SHORT="$(git rev-parse --short HEAD 2>/dev/null || echo '(unknown)')"

{
  echo "branch: ${BRANCH}"
  echo "sha: ${SHA}"
  echo "sha_short: ${SHA_SHORT}"
  echo "captured_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo
  echo "=== git status --short ==="
  git status --short || true
} >"${NIGHT_DIR}/git_info.txt"

echo "nightly dir: ${ROOT}/${NIGHT_DIR}"
echo "git branch:  ${BRANCH}"
echo "git commit:  ${SHA_SHORT}"
echo

# --- helpers ---------------------------------------------------------------

latest_match() {
  # Print newest path matching glob, or empty string.
  local pattern="$1"
  shopt -s nullglob
  local files=( ${pattern} )
  if ((${#files[@]} == 0)); then
    echo ""
    return 0
  fi
  ls -1t "${files[@]}" | head -n 1
}

status_label() {
  local rc="$1"
  if [[ "$rc" -eq 0 ]]; then
    echo "PASS"
  else
    echo "FAIL (exit ${rc})"
  fi
}

# --- step 1: retrieval regression ------------------------------------------

REG_LOG="${NIGHT_DIR}/regression.log"
REG_RC=0
echo ">>> running ./scripts/run_lhh_regression.sh"
set +e
./scripts/run_lhh_regression.sh >"${REG_LOG}" 2>&1
REG_RC=$?
set -e
REG_ARTIFACT="$(latest_match 'benchmark/runs/retrieval_regression_*.json')"
if [[ -n "${REG_ARTIFACT}" ]]; then
  cp -f "${REG_ARTIFACT}" "${NIGHT_DIR}/$(basename "${REG_ARTIFACT}")"
fi
echo "    exit=${REG_RC}  artifact=${REG_ARTIFACT:-'(none)'}"
echo

# --- step 2: NDS acceptance ------------------------------------------------

ACC_LOG="${NIGHT_DIR}/acceptance.log"
ACC_RC=0
echo ">>> running ./scripts/run_lhh_acceptance.sh"
set +e
./scripts/run_lhh_acceptance.sh >"${ACC_LOG}" 2>&1
ACC_RC=$?
set -e
ACC_ARTIFACT="$(latest_match 'benchmark/reports/acceptance_nds_smichov_*.md')"
if [[ -n "${ACC_ARTIFACT}" ]]; then
  mkdir -p "${NIGHT_DIR}/reports"
  cp -f "${ACC_ARTIFACT}" "${NIGHT_DIR}/reports/$(basename "${ACC_ARTIFACT}")"
fi
echo "    exit=${ACC_RC}  artifact=${ACC_ARTIFACT:-'(none)'}"
echo

# --- verdict ---------------------------------------------------------------

# PASS: both wrappers exited 0
# FAIL: both wrappers exited non-zero
# REVIEW: mixed outcomes (one passed, one failed)
if [[ "${REG_RC}" -eq 0 && "${ACC_RC}" -eq 0 ]]; then
  VERDICT="PASS"
elif [[ "${REG_RC}" -ne 0 && "${ACC_RC}" -ne 0 ]]; then
  VERDICT="FAIL"
else
  VERDICT="REVIEW"
fi

REG_STATUS="$(status_label "${REG_RC}")"
ACC_STATUS="$(status_label "${ACC_RC}")"

# Relative links from summary.md inside NIGHT_DIR
REG_LINK="(none)"
if [[ -n "${REG_ARTIFACT}" ]]; then
  REG_LINK="./$(basename "${REG_ARTIFACT}")"
fi
ACC_LINK="(none)"
if [[ -n "${ACC_ARTIFACT}" ]]; then
  ACC_LINK="./reports/$(basename "${ACC_ARTIFACT}")"
fi

SUMMARY="${NIGHT_DIR}/summary.md"
cat >"${SUMMARY}" <<EOF
# LHH nightly summary

- **datum:** ${STAMP}
- **branch:** \`${BRANCH}\`
- **commit:** \`${SHA_SHORT}\` (\`${SHA}\`)
- **verdict:** **${VERDICT}**

## Kroky

| Test | Stav | Log | Artefakt |
|------|------|-----|----------|
| Retrieval regression (\`run_lhh_regression.sh\`) | ${REG_STATUS} | [regression.log](./regression.log) | ${REG_LINK} |
| NDS acceptance (\`run_lhh_acceptance.sh\`) | ${ACC_STATUS} | [acceptance.log](./acceptance.log) | ${ACC_LINK} |

## Git

\`\`\`
$(cat "${NIGHT_DIR}/git_info.txt")
\`\`\`

## Verdict rules

- **PASS** — oba kroky exit 0
- **REVIEW** — právě jeden krok selhal
- **FAIL** — oba kroky selhaly
EOF

echo "summary: ${ROOT}/${SUMMARY}"
echo "verdict: ${VERDICT}"

# Orchestrator itself succeeds unless summary could not be written (set -e).
# Per-step failures are recorded in summary.md and do not abort the night run.
exit 0
