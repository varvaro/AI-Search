# LHH: Metadata rerank acceptance A/B audit

Source of truth: `benchmark/runs/lhh_metadata_rerank_acceptance_ab.json` (round_002 audited run artifact). All numbers below are read from that artifact; none were invented or recomputed against a different run.

## Executive summary

Enabling `METADATA_RERANK_ENABLED=True` (Candidate B) over the full 37-case acceptance dataset is a **net negative** and is **not safe to enable globally** in its current form.

- HIT@10 final: **0.818 (27/33) → 0.788 (26/33)** — 1 case improved, 2 cases regressed.
- HIT@20 final: **0.818 (27/33) → 0.727 (24/33)** — 1 case improved, 4 cases regressed.
- document_hit (gold admitted into the Phase-3 pool): **1.0 → 1.0** (33/33 both) — unchanged; retrieval pool remains a non-blocker.
- Gold surfaced in final results: 27/33 (A) → 26/33 (B).
- Changed cases: **5** (1 improved, 4 regressed); unchanged: 28.
- The one genuine improvement is `nds-status-03` (Phase-3 rank **27 → 1**, HIT@10 False→True, HIT@20 False→True), driven by the floor discriminator matching `3.PP`.
- The 4 regressions (`nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06`) are caused by **name/token-overlap metadata bonuses flooding the top of the reranked pool** with wrong documents, crowding the gold out.
- Drawing/document-lookup subgroup (`nds-doc-01..09`, `nds-draw-retence-02`, `nds-draw-retence-04`, 11 cases): HIT@10 0.9091 → 0.9091 and HIT@20 0.9091 → 0.9091 — **unchanged**; the metadata discriminator does not improve this subgroup overall (the persistent miss `nds-doc-07` is a miss in both arms).

## Current behavior

Baseline A is exactly the current production behavior:

- `METADATA_RERANK_ENABLED = False` (`ai_search_config.py:191`)
- `FAMILY_REVISION_RERANK_ENABLED = True` (`ai_search_config.py:262`)
- `RETRIEVAL_POOL_SIZE = 120` (`ai_search.py:1082`)
- `SEMANTIC_RERANK_MULTIPLIER = 0.0` (`ai_search_config.py:272-273`, default)
- candidate strategy `legacy`, `result_count = 10`, `expand_query = fts`

With metadata rerank disabled, gold is admitted to the Phase-3 pool in all 33/33 evaluable cases (`document_hit` 1.0), but Phase-3 ranking does not surface it for `nds-status-03` (Phase-3 rank 27) and for `nds-doc-07` (Phase-3 rank 32 in both arms), confirming the remaining blocker is Phase-3 ranking, not retrieval.

## Experiment setup

- Read-only benchmark. No edits to `ai_search.py`, `ai_search_config.py`, UI code, or the production index.
- Runtime monkeypatch only (`monkeypatch_only` in artifact): `ai_search.METADATA_RERANK_ENABLED`, `ai_search.FAMILY_REVISION_RERANK_ENABLED`, `ai_search.RETRIEVAL_POOL_SIZE`, `ai_search.SEMANTIC_RERANK_MULTIPLIER`.
- Candidate B differs from Baseline A **solely** by `METADATA_RERANK_ENABLED = True`. Everything else held identical (`held_constant`: candidate_strategy `legacy`, result_count `10`, expand_query `fts`, config file unchanged).
- Dataset: `benchmark/dataset/acceptance_nds_smichov.jsonl`, all 37 acceptance cases. 33 are evaluable (scoreable); 4 are non-evaluable because they carry `expected_document: []` / `expected_source: []` (negative/status queries with no ground-truth target): `nds-doc-10`, `nds-qa-10`, `nds-status-02`, `nds-adv-03`. All 37 were executed; no subset was used.
- Harness pattern: `run_pipeline_trace(query, env, result_count=10, include_answer=False, candidate_strategy="legacy")` (retrieval-only A/B), single-threaded.
- Integrity: source md5s `ai_search.py be1387dcaa569480949f0148c55b0927`, `ai_search_config.py ddba4c40a0279b574feda19e797e6596`, `metadata_rerank.py ecb36973d37519d6577140339ba70b74` — all match `source_md5`. Production index fingerprint `665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96` identical before and after (doc_count 6380, chunk_count 161066). Runtime flags restored after the run. No commit; working tree clean at `d6b5ef8`.
- Durable artifact: `benchmark/runs/lhh_metadata_rerank_acceptance_ab.json` (6.9 MB, gitignored) with keys `experiment, git_sha, monkeypatch_only, held_constant, index_before, index_after, source_md5, n_cases, aggregate, cases, analysis`.

## Results

Aggregate metrics (33 evaluable cases; 4 non-evaluable excluded from scoring):

| Metric | Baseline A | Candidate B | Delta |
|---|---|---|---|
| HIT@10 final | 0.818 (27/33) | 0.788 (26/33) | −1 case |
| HIT@20 final | 0.818 (27/33) | 0.727 (24/33) | −3 cases |
| document_hit (pool admission) | 1.0 (33/33) | 1.0 (33/33) | 0 |
| Gold in final results | 27/33 | 26/33 | −1 |

Changed / improved / regressed / unchanged (by hit status):

- improved_hit_any: 1 case — `nds-status-03`
- regressed_hit_any: 4 cases — `nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06`
- hit_unchanged: 28 cases — `nds-doc-01..09`, `nds-draw-retence-02`, `nds-draw-retence-04`, `nds-qa-01..05`, `nds-qa-07..09`, `nds-status-01`, `nds-status-04`, `nds-cm-01..04`, `nds-adv-01`, `nds-adv-04`, `nds-adv-05`

Rank movement (Phase-3 rank, 33 evaluable):

- better_rank: 3 — `nds-doc-01` (11→10), `nds-doc-02` (11→1), `nds-status-03` (27→1)
- worse_rank: 9 — `nds-doc-04` (3→4), `nds-qa-06` (11→29), `nds-qa-09` (2→15), `nds-status-01` (140→163), `nds-status-05` (17→22), `nds-cm-03` (1→18), `nds-adv-02` (3→34), `nds-adv-05` (8→10), `nds-adv-06` (17→112)
- same_rank: 21

Rank delta (Phase-3 rank, B − A): count 33, median 0, mean 5.09, min −26 (`nds-status-03`), max +95 (`nds-adv-06`).

Score delta (Phase-3 score, B − A): count 33, median 0.0, mean 0.0035, min 0.0, max 0.054 (`nds-doc-02`). The typical metadata bonus (0.024) is the same order as the max score delta — i.e. the bonus can dominate the semantic score spread.

Drawing / document lookup subgroup (`nds-doc-01..09`, `nds-draw-retence-02`, `nds-draw-retence-04`):

| Metric | Baseline A | Candidate B |
|---|---|---|
| HIT@10 final | 0.9091 (10/11) | 0.9091 (10/11) |
| HIT@20 final | 0.9091 (10/11) | 0.9091 (10/11) |

The persistent miss in this subgroup is `nds-doc-07` ("najdi KZP na monolit", expected `KZP monolit Smíchov`), Phase-3 rank 32 in both arms, unaffected by the metadata bonus (0 bonus rows).

Bonus distribution (evaluable pools only; `analysis.bonus_distribution`):

- Total bonus rows evaluated across pools: 635 — positive 583, negative 52.
- median bonus 0.024, mean 0.0202, min −0.025, max 0.054.
- Common values: −0.025 ×40, 0.012 ×53, 0.024 ×276, 0.03 ×28, 0.036 ×82, 0.054 ×6.

Bonus candidate counts (`analysis.bonus_candidate_counts`):

- Cases with any bonus: 15 of 33 (per-case median 0, mean 19.2, max 121).
- Bonus recipients by count: `nds-doc-01` (37), `nds-doc-02` (35), `nds-doc-04` (1), `nds-doc-09` (3), `nds-qa-04` (5), `nds-qa-06` (18), `nds-qa-09` (84), `nds-status-01` (121), `nds-status-03` (51), `nds-status-05` (5), `nds-cm-01` (82), `nds-cm-03` (19), `nds-adv-02` (54), `nds-adv-05` (4), `nds-adv-06` (116).

Top-10 changes (`analysis.top10_changes`, 15 cases with top-10 turnover): `nds-doc-01`, `nds-doc-02`, `nds-doc-04`, `nds-doc-09`, `nds-qa-04`, `nds-qa-06`, `nds-qa-09`, `nds-status-01`, `nds-status-02`, `nds-status-03`, `nds-status-05`, `nds-cm-03`, `nds-adv-02`, `nds-adv-05`, `nds-adv-06`.

## Improved cases

**`nds-status-03`** — "existuje výkres výztuže 3.PP?" (DOCUMENT_STATUS), gold `D.1.2.07 - schéma vyztužení 3.PP.pdf` (`D.1.2.07`).

| | Baseline A | Candidate B |
|---|---|---|
| Phase-3 rank | 27 | 1 |
| final rank | None (not surfaced) | 1 |
| HIT@10 final | False | True |
| HIT@20 final | False | True |
| Phase-3 score | 0.0140 | 0.0440 |

Mechanism: the floor discriminator matches `3.PP` (`discriminator_hits: ["floor:3.pp"]`) and applies a **+0.03 bonus** to `D.1.2.07` 3.PP chunks (19 positive rows, +0.57), while applying a **−0.025 penalty** (`discriminator_mismatches: ["floor:3.pp"]`) to wrong-floor drawings (`D.1.2.09` 2.PP, `D.1.2.11` 1.PP; 32 negative rows, −0.80). Net bonus sum −0.23 on 51 rows, yet the gold moves from rank 27 to rank 1. Candidate B top-10: ranks 1–7 and 9–10 are `D.1.2.07` 3.PP chunks, rank 8 is `D.1.4.j.3_03_3.PP.pdf` (a different 3.PP drawing, also bonus-boosted +0.03).

Minor rank improvements: `nds-doc-01` Phase-3 11→10 (final rank unchanged 1), `nds-doc-02` Phase-3 11→1 (final rank 2→1), both drawing-lookup cases whose gold documents receive the floor/name bonus; hit status unchanged.

## Regressions

4 cases regress (all by the same token-overlap mechanism — a lexically matching but wrong document receives the bonus on many chunks and floods the reranked pool).

**`nds-qa-06`** — "kdy mají začít podkladní betony?" (TECHNICAL_QA), gold folder `36_monolit_FERI_NOT251110/final`. Phase-3 rank 11→29, final rank 7→8, HIT@20 True→False. Bonus rows 18 (+0.432). "nabídka na podkladní betony Šedivý 9.3.2026.pdf" (name-token overlap with "podkladní betony") is bonus-boosted and occupies ranks 1–10 in B (10 copies), displacing the gold email thread that ranked 1–5 in A.

**`nds-status-05`** — "kdo dělá těsnění bílé vany?" (DOCUMENT_STATUS), gold `59_tešnění bílé vany_Illichman_NOT260916`. Phase-3 rank 17→22, final rank 10→None, HIT@10 True→False, HIT@20 True→False. Bonus rows 5 (+0.060). "PENTAFLEX_KB80_Montážní návod.pdf" (+0.012) is promoted into ranks 2/4/6/7 in B; the gold leaves the top-10.

**`nds-adv-02`** — "jaká je finální verze smlouvy o dílo s FERI?" (ADVERSARIAL), gold `36_monolit_FERI_NOT251110/final`. Phase-3 rank 3→34, final rank 3→4, HIT@20 True→False. Bonus rows 54 (+1.296). "SISxFERI_dohoda o ukončení smlouvy o dílo.docx" is duplicate-boosted to ranks 1–4 in B; the gold drops out of the top-20 of the reranked pool.

**`nds-adv-06`** — "co dělá na stavbě Hilt Rent?" (ADVERSARIAL), gold `Hilt Rent_NOT250647`. Phase-3 rank 17→112, final rank 9→None, HIT@10 True→False, HIT@20 True→False. Bonus rows 116 (+2.508, the largest individual case boost among regressions). "Re HILT Rent - podklad pro SPP - Ztužení sloupů na NDS 8-2025 - 5.9.2025.msg" (+0.024) at rank 9; the large token-overlap bonus cluster floods the pool and pushes the gold 95 positions down (worst rank delta).

## Root cause interpretation

The metadata rerank mechanism is a double-edged discriminator:

1. **Helpful when it fires on stable structural metadata.** For `nds-status-03`, the floor discriminator (`floor:3.pp`) correctly separates the 3.PP reinforcement drawing from 1.PP/2.PP drawings, including a negative penalty (−0.025) on mismatched floors. This is the only genuinely improved case.

2. **Harmful when it fires on surface name/token overlap.** The bonus pool is overwhelmingly positive (583/635 rows, 0.024 typical) and is dominated by name/path token overlap. Because the bonus is applied per chunk, a single wrong document that shares a query token can receive the bonus on many chunks and flood the top of the reranked pool:
   - `nds-qa-06`: 10 copies of "nabídka na podkladní betony…" in top-10.
   - `nds-adv-06`: 116 bonus rows, gold pushed rank 17→112.
   - `nds-status-02` (non-evaluable, not scored): "Podepsaná smlouva - Hejtmanec_Tom.pdf" (+0.024) floods ranks 1–10.

3. **False positives are observable in top-10 ranks.** `analysis.false_positive_top10_entries` records bonus-boosted wrong documents at top-10 positions in 11 distinct cases (`nds-doc-02`, `nds-doc-04`, `nds-qa-06`, `nds-qa-09`, `nds-status-01`, `nds-status-02`, `nds-status-03`, `nds-status-05`, `nds-cm-03`, `nds-adv-05`, `nds-adv-06`). Worst offenders: `nds-qa-06` (ranks 1–10 same wrong document), `nds-status-02` (ranks 1–4, 6–10), `nds-doc-04` ("TL AQUAFIN-RB400 … technický list.pdf" to rank 1, pushing the gold "technický list Pentaflex" document to rank 3).

4. **Bonus magnitude overwhelms semantic ranking.** Typical bonus 0.024 ≈ the largest observed score delta (0.054), so a single metadata hit reorders large portions of the pool: mean rank delta 5.09 with a worst-case +95 (`nds-adv-06`), while median is 0 (most cases are untouched, but the touched ones are extreme).

5. **Discriminator is not boosting wrong documents in drawing/floor cases** — in the drawing-lookup subgroup the floor/name discriminator only moves hits that were already hits (`nds-doc-01`, `nds-doc-02`) or creates contained false positives (`nds-doc-04` rank 2→3, still HIT@10); overall drawing subgroup HIT@10/HIT@20 unchanged. The regressions come from non-drawing queries (QA/status/construction/adversarial) where token overlap is noisier.

## Recommendation

**Do not enable `METADATA_RERANK_ENABLED=True` globally** in its current form — it is a net negative on the acceptance dataset (HIT@20 −9 percentage points, 4 regressions vs 1 improvement).

If the intent is to fix `nds-status-03` type cases, the discriminator must be narrowed:

1. **Restrict metadata bonuses to structural metadata discriminators** (e.g. floor/document-type for drawings), and **disable or strongly gate the name/path token-overlap bonus path** — it is the source of all 4 regressions and the top-10 flooding false positives.
2. **Deduplicate per-document before ranking / cap duplicate chunks per document in the reranked pool**, so one wrong document cannot occupy ranks 1–10 (`nds-qa-06`, `nds-status-02`).
3. **Re-tune bonus magnitude** relative to the Phase-3 score spread (max score delta 0.054); the current 0.024/0.03 typical bonus is large enough to dominate semantic ranking.
4. **Re-validate** the restricted variant on all 37 cases (target: keep `nds-status-03` rank 1 while restoring `nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06` and holding the drawing subgroup at 0.9091).

## Risks

- Global enablement regresses 4/33 evaluable cases (12.1%), including 2 that lose HIT@10 entirely (`nds-status-05`, `nds-adv-06`) and one whose gold is pushed 95 ranks down.
- Token-overlap false positives can flood the user-facing top-10 with near-duplicate copies of one wrong document (`nds-qa-06`), degrading answer quality beyond the raw metric.
- The metadata bonus is applied per chunk, so the risk scales with chunk counts of a single document; worst observed was 121 bonus rows in one case (`nds-status-01`, non-evaluable but scored by the mechanism).
- Even where hits are preserved, top-10 composition changes materially (15/37 cases), which can change downstream answer grounding even when HIT@10 is unchanged.
- The discriminator did not help the drawing/document-lookup subgroup overall (0.9091 both arms), so there is no demonstrated subgroup win to justify the global risk.

---

## files changed
- `benchmark/runs/lhh_metadata_rerank_acceptance_ab_report.md` (this report, created)
- `benchmark/runs/lhh_metadata_rerank_acceptance_ab.json` (round_002 run artifact; pre-existing, gitignored — not created by this round)

## files not changed
- `ai_search.py`
- `ai_search_config.py`
- `metadata_rerank.py`
- UI code
- production index (fingerprint `665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96` unchanged before/after run)

## tests/run commands
- No tests or benchmark runs executed in this report round (report-only).
- Round_002 A/B benchmark was executed read-only via runtime monkeypatch with the harness pattern `run_pipeline_trace(query, env, result_count=10, include_answer=False, candidate_strategy="legacy")` over `benchmark/dataset/acceptance_nds_smichov.jsonl`; verified source md5s, index fingerprint, restored flags, single-threaded, no commit (per round_002 audit).
- Report-round verification commands: `git rev-parse HEAD`, `git status --porcelain --untracked-files=all`, `md5 -q ai_search.py ai_search_config.py metadata_rerank.py`, `git check-ignore benchmark/runs/lhh_metadata_rerank_acceptance_ab.json`.

## git status
- HEAD at `d6b5ef8ee1691d1c51ba7053f2209cf2dcbaf5b8`; all tracked files clean (`git status --porcelain --untracked-files=all` lists only the untracked report `benchmark/runs/lhh_metadata_rerank_acceptance_ab_report.md`, which is this deliverable and is intentionally not committed per the no-commit constraint); `ai_search.py`/`ai_search_config.py`/`metadata_rerank.py` md5s unchanged; production index fingerprint unchanged; runtime flags restored; no commit.
