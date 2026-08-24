# LHH: Metadata rerank v2 acceptance A/B audit

## Objective

Validate a **restricted** metadata-rerank variant after v1 was rejected.

v1 (`METADATA_RERANK_ENABLED=True` with all signals) is **not safe globally**.
This experiment tests whether a narrower candidate is safe.

This is a read-only benchmark experiment.

Do not modify:
- ai_search.py
- ai_search_config.py
- metadata_rerank.py
- document_class_affinity.py
- UI code
- production index
- production configuration files

Use runtime monkeypatch / temporary in-process experimental state only.

Do not reuse v1 numeric results as the v2 run. Prior report is context only.
Must execute a fresh full-dataset A/B.

---

## Prior evidence (do not rerun v1)

Completed LHH run: `overnight_20260824T154313Z_de1712`

Report: `benchmark/runs/lhh_metadata_rerank_acceptance_ab_report.md`
Artifact: `benchmark/runs/lhh_metadata_rerank_acceptance_ab.json`

v1 conclusion:

- HIT@10 0.818 → 0.788 (27/33 → 26/33)
- HIT@20 0.818 → 0.727 (27/33 → 24/33)
- document_hit 1.0 → 1.0
- 1 improvement: `nds-status-03` (Phase-3 rank 27 → 1) via `floor:3.pp`
- 4 regressions: `nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06`
- Root cause of regressions: generic token-overlap / filename-token bonus flooding
- Recommendation: do **not** enable full metadata rerank globally

This v2 question is different: restricted discriminators only.

---

## Experiment

Run A/B comparison in the **same mode as v1**.

Harness pattern (required, production-faithful):

`run_pipeline_trace(query, env, result_count=10, include_answer=False, candidate_strategy="legacy", expand_query="fts")`

`expand_query="fts"` is mandatory. Without it, `nds-status-03` gold is not admitted.

Single-thread execution. Production environment / production index.

### Baseline A

Current production behavior. Do not change these:

- `METADATA_RERANK_ENABLED=False`
- `FAMILY_REVISION_RERANK_ENABLED=True`
- `RETRIEVAL_POOL_SIZE=120`
- `SEMANTIC_RERANK_MULTIPLIER=0.0`
- `DOCUMENT_CLASS_AFFINITY_ENABLED=True` (already production ON)
- candidate strategy: `legacy`
- result_count=10
- expand_query=`fts`

Do **not** disable production `FILENAME_MATCH_BONUS` / `ABBREVIATION_FILENAME_MATCH_BONUS`.
Those are held constant in both arms (not the v1 failure mode).

### Candidate B

Only experimental delta versus A:

1. `ai_search.METADATA_RERANK_ENABLED=True` via runtime monkeypatch.

2. Restrict `metadata_rerank` via runtime monkeypatch of
   `metadata_rerank.compute_metadata_score` (and/or its extract helpers /
   tunables). Production source files stay byte-identical.

   **Allowed signals:**
   - floor discriminator (`kind="floor"`, `_FLOOR_RE`, e.g. `floor:3.pp`)
   - drawing/code discriminator (`kind="drawing_code"`, `_DRAWING_CODE_RE`)
   - document class affinity — already ON in both arms; do not turn it off;
     do not treat enabling it as the B-only delta

   **Forbidden in Candidate B (must contribute 0 bonus / 0 penalty):**
   - generic token-overlap bonus (`CONTENT_TOKEN_NAME_BONUS`,
     `CONTENT_TOKEN_PATH_BONUS`, `TOKEN_OVERLAP_CAP`)
   - filename token boost from metadata_rerank (name-token overlap)
   - path-token overlap / general text overlaps
   - `alnum_id` discriminator
   - `iso_date` discriminator / date whitelist bonus

   Practical implementation (do not edit source):
   - force `skip_token_overlap=True` on every `compute_metadata_score` call
     (or set the token-overlap tunables to 0.0 in-process)
   - keep only discriminator kinds `floor` and `drawing_code`
   - restore every patch after the run

Keep everything else identical to Baseline A.

---

## Dataset

Use:

`benchmark/dataset/acceptance_nds_smichov.jsonl`

Evaluate **all** acceptance cases. No subset.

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

Mandatory per-case detail (A vs B: Phase-3 rank, final rank, HIT@10, HIT@20,
score, which allowed signals fired):

- nds-status-03
- nds-qa-06
- nds-status-05
- nds-adv-02
- nds-adv-06

Also report drawing/document-lookup subgroup if computed the same way as v1.

---

## Required analysis

Determine:

1. Is this restricted v2 variant safe to enable globally?
2. Does it keep the `nds-status-03` floor-discriminator win?
3. Do the four v1 regressions recover (hit status back to baseline)?
4. Are remaining bonuses only floor / drawing_code (no token-overlap flooding)?
5. Does document class affinity interact with the restricted discriminators?

Analyze:

- number of candidates receiving a metadata bonus
- bonus distribution (must not be dominated by 0.024 token-overlap)
- discriminator_hits / discriminator_mismatches kinds
- overlap_name / overlap_path must be empty in Candidate B
- top ranking changes
- false-positive top-10 flooding

Success target versus v1:

- keep `nds-status-03` HIT@10 True
- restore `nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06` to baseline hit status
- no new HIT@10 / HIT@20 regressions

---

## Constraints

- Read-only benchmark.
- No production edits.
- No commit.
- Single-thread execution.
- Temporary monkeypatch only; restore flags and function patches after the run.
- Verify:
  - production index unchanged (fingerprint before/after)
  - `ai_search.py`, `ai_search_config.py`, `metadata_rerank.py` md5 unchanged
  - runtime flags restored after experiment

Durable artifact (gitignored JSON, do not commit):

`benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab.json`

---

## Final report

Create:

`benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab_report.md`

Required sections:

- Experiment setup
- Baseline
- Candidate
- Metrics
- Regression analysis
- Per-signal analysis (floor, drawing_code, document class affinity,
  confirmation that token-overlap is off)
- Recommendation whether to enable globally
- Risks

End exactly with:

- files changed
- files not changed
- tests/run commands
- git status
