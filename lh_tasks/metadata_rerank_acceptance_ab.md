# LHH: Metadata rerank acceptance A/B audit

## Objective

Validate whether enabling `METADATA_RERANK_ENABLED=True` improves acceptance retrieval quality without production code changes.

This is a read-only benchmark experiment.

Do not modify:
- ai_search.py
- ai_search_config.py
- UI code
- production index

Use runtime monkeypatch only.

---

## Context

Previous audits confirmed:

- retrieval pool is not the remaining blocker for nds-status-03
- gold document `documents#941` is admitted into Phase-3
- failure is caused by Phase-3 ranking
- `metadata_rerank` is currently disabled
- enabling metadata rerank experimentally moved nds-status-03:
  - baseline rank 27
  - metadata rerank rank 1
  - HIT@10 true

Need regression validation on the complete acceptance dataset.

---

## Experiment

Run A/B comparison.

### Baseline A

Current production behavior:

- `METADATA_RERANK_ENABLED=False`
- `FAMILY_REVISION_RERANK_ENABLED=True`
- `RETRIEVAL_POOL_SIZE=120`
- `SEMANTIC_RERANK_MULTIPLIER=0.0`
- candidate strategy: legacy
- result_count=10

### Candidate B

Only change:

- `METADATA_RERANK_ENABLED=True`

Keep everything else identical.

---

## Dataset

Use:

`benchmark/dataset/acceptance_nds_smichov.jsonl`

Evaluate all available acceptance cases.

---

## Required metrics

Report:

- HIT@10
- HIT@20 final
- document_hit
- changed cases
- improved cases
- regressed cases
- unchanged cases
- rank delta
- score delta

Special attention:

- nds-status-03
- drawing/document lookup cases
- possible regressions caused by metadata bonuses

---

## Required analysis

Determine:

1. Is metadata rerank safe to enable globally?
2. Does it improve drawing/code/document lookup queries?
3. Does it create false positives?
4. Are there cases where metadata discriminator boosts wrong documents?

Analyze:

- number of candidates receiving metadata bonus
- bonus distribution
- top ranking changes

---

## Constraints

- Read-only benchmark.
- No production edits.
- No commit.
- Single-thread execution.
- Verify:
  - git status clean before run
  - production index unchanged
  - runtime flags restored after experiment

---

## Final report

Create:

`benchmark/runs/lhh_metadata_rerank_acceptance_ab_report.md`

Required sections:

- Executive summary
- Current behavior
- Experiment setup
- Results
- Improved cases
- Regressions
- Root cause interpretation
- Recommendation
- Risks

End exactly with:

- files changed
- files not changed
- tests/run commands
- git status
