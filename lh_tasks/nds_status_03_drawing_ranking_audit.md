# LHH task: nds-status-03 drawing ranking audit

## Objective

Perform a read-only root cause analysis of acceptance case nds-status-03.

Question:

Why does the query:

"existuje výkres výztuže 3.PP?"

fail to return the expected drawing:

"D.1.2.07 - schéma vyztužení 3.PP.pdf"

even though the document exists in the production index?

## Constraints

- Read-only analysis only.
- Do not modify production code.
- Do not modify index.
- Do not change configuration.
- Do not commit changes.
- Do not run parallel jobs.

## Context

Known facts:

- Production index:
  - doc_count=6380
  - chunk_count=161066

- Gold document:
  documents#941

Path contains:

03_SUB/.../OLD/D.1.2.07 - schéma vyztužení 3.PP.pdf

Known previous behavior:

- BM25 rank approximately 254
- vector retrieval misses
- RRF rank approximately 480
- legacy pipeline does not place document into useful ranking position

## Investigate

Analyze:

1. Query classification:
   - is_question
   - query intent
   - drawing intent detection

2. Retrieval:
   - FTS rank
   - vector rank
   - RRF position
   - candidate admission

3. Ranking signals:
   - document_class_affinity
   - drawing_intent_ranking
   - drawing_metadata_admission
   - metadata_rerank
   - filename/code matching

4. Determine:
   - which signals are active
   - which signals are inactive
   - why "D.1.2.07" does not dominate ranking

## Experiments

Only runtime/read-only experiments are allowed.

If useful, test:

- METADATA_RERANK_ENABLED=True
- drawing intent variants

Do not modify config files.

Measure:

- gold before Phase-3
- Phase-3 rank
- final rank
- HIT@10
- HIT@20

## Output

Create a report:

benchmark/runs/lhh_nds_status_03_drawing_ranking_audit_report.md

Report format:

- Executive summary
- Current pipeline behavior
- Root cause
- Evidence
- Tested hypotheses
- Recommended minimal change
- Risks

End with:
- files changed
- files not changed
- tests/run commands
- git status
