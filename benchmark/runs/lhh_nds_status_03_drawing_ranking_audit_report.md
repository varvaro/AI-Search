# LHH task: nds-status-03 drawing ranking audit

**Case:** `nds-status-03` · `benchmark/dataset/acceptance_nds_smichov.jsonl:58`
**Query (verbatim):** `existuje výkres výztuže 3.PP?`
**Expected document:** `D.1.2.07 - schéma vyztužení 3.PP` (`expected_source=["D.1.2.07"]`, `expected_outcome="found"`, `domain="statika"`)
**Gold:** `documents#941` — `D.1.2.07 - schéma vyztužení 3.PP.pdf` (16 chunks), path `03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/Komplet PD_NDS_Garaze_DPS/D12_Statika/OLD/D.1.2.07 - schéma vyztužení 3.PP.pdf`
**Environment:** production (`doc_count=6380`, `chunk_count=161066`, fingerprint `665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96`, sha256-v1, `index_max_indexed_at=2026-08-16 21:08:20`)
**Method:** read-only runtime reproduction via `benchmark.pipeline_trace.run_pipeline_trace` on the real production index; in-process config monkeypatching only (no config file edits, no code edits, no index writes, single-threaded).

> Rank convention: FTS / vector / RRF ranks are **0-based** trace rank fields; Phase-3 rerank / `search_output` ranks are **1-based** positions, matching the acceptance `acceptance_metrics.document_hit` convention (`benchmark/acceptance_metrics.py:58-72`). BM25/RRF tie-break ordering is **±1 reproducible**, not a determinism failure.

---

## Executive summary

The document **is** retrieved. With the production `expand_query="fts"` Query Understanding layer on, the gold drawing `D.1.2.07` reaches:

- **FTS/BM25 rank 47** (0-based; pool 600),
- **vector: MISS** (absent from the vector top-600),
- **RRF rank 105** (0-based; merged pool 1139 → Phase-3 pool 300, BM25-only contribution),
- **admitted to Phase-3** at pool position 105,

but Phase-3 re-scoring then buries it at **final rank 27** with score **0.014019** — **HIT@10 / HIT@20 = False**.

The root cause is in the Phase-3 rerank, not in candidate admission. Gold's final score is composed of **only two terms**: its single-channel RRF share `1/(60+47) = 0.00934579` plus the `question_fts_strength_bonus` `0.5/(60+47) = 0.00467290` (`0.00934579 + 0.00467290 = 0.01401869 ≈ 0.014019`). Every drawing-specific additive signal that could lift it contributes **0.0** or is disabled:

- `document_class_affinity` — DRAWING↔DRAWING match is deliberately **neutralized** (`drawing_match_neutral`, PR9.6.0);
- `drawing_intent_ranking` — the DRAWING_LOOKUP gate excludes the verb **"existuje"** (`not_drawing_lookup`), so no bonus;
- `drawing_metadata_admission` — shares the same lookup-intent gate, channel **not activated** (`no_drawing_lookup_intent`), adds zero candidates;
- `metadata_rerank` — the **one** signal whose floor discriminator matches the query floor `3.PP` → `floor:3.pp` is **switched off** (`METADATA_RERANK_ENABLED=False`);
- filename/code matching — impossible because the query contains no drawing code (`D.1.2.07` never appears in the query), so no `FILENAME_MATCH_BONUS`.

Two runtime experiments each independently rescue the case **without touching code or config files**:

- `METADATA_RERANK_ENABLED=True` → gold **rank 1**, HIT@10 **True** (+0.03 `floor:3.pp` discriminator),
- forcing drawing-lookup intent → gold **rank 6**, HIT@10 **True** (+0.04 drawing-class bonus).

## Current pipeline behavior

Per-stage trace on the production index (`run_pipeline_trace`, question mode, `expand_query="fts"`, `result_count=10`):

| Stage | Gold behavior | Detail |
|---|---|---|
| Query classification | `is_question=True`, `deep=False` | trailing `?` → mode `otazka` (`ui_services.py:694-701`); QA pools apply |
| Query class | `QueryClass.DRAWING` | `"vykres"` matches `_Q_DRAWING` (`document_class_affinity.py:127-143`) |
| Drawing lookup intent | `False` | `is_drawing_lookup_intent("existuje výkres výztuže 3.PP?")=False` — lookup-verb regex `_LOOKUP_WORD` = `najdi|najit|najdete|vyhled\w*|ukaz\w*|zobraz\w*` does not include `existuje` (`drawing_intent_ranking.py:27-47`) |
| Facets | LOCATION `3.PP` (floor, conf 1.0), ACTION `výkres výztuže`, OTHER `existuje` | `query_facets.extract_facets` |
| Expansion (`expand_query="fts"`) | 8 terms: `3PP, armatura, protokol o převzetí výztuže, armování, zápis o kontrole výztuže, vyztužení, hutní atest, betonářská ocel` | this lifts gold's BM25 from **253 → 47** |
| Retrieval params | `retrieval_k=600`, `rerank_k=300`, `fetch_limit=300` | `ai_search.py:1491`; `ui_services.py:177-178` |
| FTS / BM25 | **rank 47** (0-based), pool 600 | chunk `a7afd5f820f8b7043b904ba4ca854a1680bc622c0c5706a5aa95f657be497ce1:9` |
| Vector | **MISS** (absent from vector top-600) | single-channel RRF only |
| RRF | **rank 105** (0-based), `rrf_score=0.00934579` | `1/(60+47)`, `RRF_RANK_CONSTANT=60` (`ai_search.py:1081,1569-1579`) |
| Candidate admission | **admitted** at pool position 105 | pool after truncation = 300, gold inside |
| Phase-3 rerank | **rank 27** (1-based), score **0.014019** | score formula `ai_search.py:1821` |
| Final `search_output` | **rank 27** (1-based) | HIT@10 / HIT@20 **False** |
| Dedup / diversify | 145 → 145 → `final_results=10` | gold not in the user-facing top-10 |

Gold's Phase-3 score decomposition (baseline, `search_output` gold row):

```
chunk_quality                    = 1.0      (FTS hit → exempt)
rrf_scores[cid] · quality        = 0.00934579   = 1/(60+47)
question_fts_strength_bonus      = 0.00467290   = 0.5/(60+47)   (ai_search.py:1125,1830)
filename_match                   = False    (no FILENAME_MATCH_BONUS)
document_class_affinity          = 0.0      (reason drawing_match_neutral)
drawing_intent_ranking           = 0.0      (reason not_drawing_lookup)
metadata_rerank                  = n/a      (flag OFF)
metadata_admission               = None     (observability only)
family_revision                  = not fired for this query
--------------------------------------------------------------
score                            = 0.01401869  ≈ 0.014019
```

Top-10 in the baseline is filled by high-frequency lexical hits that dominate RRF + chunk-quality, all `fts_hit=True`, `vector_hit=False`:

1. `B_souhrnna zprava_Garaze_.pdf` 0.025000
2. `02_HMG.pdf` 0.024590
3. `02_HMG.pdf` 0.022727
4. `B_souhrnna zprava_Garaze.pdf` 0.022388
5. `HMG_HAUS365.xlsx` 0.020833
6. `HMG_HAUS365.xlsx` 0.020548
7. `02_HMG.pdf` 0.020270
8. `B_souhrnna zprava_NDS_ZSPD2.doc` 0.019481
9. `B_souhrnna zprava_NDS_ZSPD2.pdf` 0.019231
10. `NDS_NOT251110_LOI_monolit_Feri_signed.pdf` 0.018987

## Root cause

Why `D.1.2.07 - schéma vyztužení 3.PP.pdf` exists in the index yet does not dominate — analysed across the four investigation areas.

### 1. Query classification

- `is_question=True` (trailing `?` → mode `otazka`, `ui_services.py:698-701`), `deep=False`. Question mode widens pools (`retrieval_k=600`, `rerank_k=300`), which is a precondition for the gold being admitted at all.
- Query intent is a **drawing existence lookup** (`DOCUMENT_STATUS`, `type=lookup`); the facet layer recognizes `3.PP` as a floor (LOCATION, confidence 1.0) and `výkres výztuže` as the drawing action (`query_facets.py`).
- **Drawing-intent detection fails to fire.** Two signals depend on `is_drawing_lookup_intent` (`drawing_intent_ranking.py:42-47`), which requires a *lookup verb* (`najdi / najit / najdete / vyhled* / ukaz* / zobraz*`) **and** a sheet noun (`vykres / pudorys / tvar / detail / schem`). The query's verb is **"existuje"** — an existence/status verb — so the gate returns `False` even though the sheet noun `výkres` is present and the query *is* a pure single-drawing lookup. The same gate silently disables the drawing-metadata-admission channel (`drawing_metadata_admission.py`, `activated=False, reason='no_drawing_lookup_intent'`).
- `document_class_affinity.classify_query` correctly returns `QueryClass.DRAWING` (`document_class_affinity.py:127-143`), but this only feeds the class-affinity bonus, which is neutral for DRAWING↔DRAWING (below).

### 2. Retrieval

- **FTS:** gold at BM25 rank 47 — but **only because of query expansion**. With `expand_query=False` gold sits at BM25 rank 253 and RRF 479, i.e. outside the 300-candidate Phase-3 pool and outside the user's view entirely (reproduces the pre-expansion legacy figures 254/480, ±1). The expansion terms (`3PP`, `vyztužení`, `armatura`, …) are what pull the sheet into reach.
- **Vector:** gold **misses** the vector top-600 entirely (`vector_hit=False`, `semantic_similarity≈0.449` for the top gold chunk). bge-m3 does not associate `existuje výkres výztuže 3.PP` with this sheet strongly enough to reach the pool, so gold's RRF score is **single-channel** (BM25 only): `1/(60+47)`.
- **RRF:** gold rank 105, admitted to Phase-3 (pool truncation to 300 happens after rank 105). **Candidate admission is NOT the failure.**
- **Candidate admission via the metadata channel does not happen:** `collect_metadata_candidates(db, query)` returns `activated=False, reason='no_drawing_lookup_intent'`, `candidates=[]`, `added_count=0` — same lookup-verb gate.

### 3. Ranking signals — active vs inactive

| Signal | Flag | State for gold | Code reference |
|---|---|---|---|
| `document_class_affinity` | `DOCUMENT_CLASS_AFFINITY_ENABLED=True` (`ai_search_config.py:198`) | **Active flag, 0.0 bonus.** DRAWING query ↔ DRAWING document match is deliberately **neutral** (PR9.6.0, `drawing_match_neutral`) so a drawing query cannot boost every drawing sheet (`document_class_affinity.py:307-320`). Mismatch classes get −0.015 but that does not help gold. | `ai_search.py:1875-1884`, `document_class_affinity.py:289-320` |
| `drawing_intent_ranking` | `DRAWING_INTENT_RANKING_ENABLED=True` (`ai_search_config.py:204`) | **Active flag, 0.0 bonus.** Gate excludes `existuje` → `reason=not_drawing_lookup`. Even if it fired, gold would earn only `DRAWING_CLASS_BONUS=0.04` (filename tokens empty — `tvar/pudorys/rez/detail` absent from `schéma vyztužení`). | `ai_search.py:1885-1893`, `drawing_intent_ranking.py:23-24,42-47,77-105` |
| `drawing_metadata_admission` | `DRAWING_METADATA_ADMISSION_ENABLED=True` (`ai_search_config.py:229`) | **Active flag, zero effect for this query.** Channel not activated (`no_drawing_lookup_intent`), no candidates, gold `metadata_admission=None`. Observability-only, never read back into the score. | `ai_search.py:1896-1900`, `drawing_metadata_admission.py` (`collect_metadata_candidates`) |
| `metadata_rerank` | `METADATA_RERANK_ENABLED=False` (`ai_search_config.py:191`) | **Inactive (flag OFF).** Would extract `floor:3.pp` from the query (`_FLOOR_RE`, `metadata_rerank.py:96`), match it to gold's filename and apply `DISCRIMINATOR_HIT_BONUS=0.030` (`metadata_rerank.py:59,382`). This is the single signal that uniquely identifies the correct 3.PP rebar sheet. | `ai_search.py:1862-1874`, `metadata_rerank.py` |
| `filename` / code matching | `FILENAME_MATCH_BONUS=0.03` (`ai_search.py:1095`) | **Inactive.** Query never contains the code `D.1.2.07`; `FILENAME_MATCH_BONUS` requires the query string in the document name; abbreviation needles not applicable. | `ai_search.py:1810-1821` |
| `question_fts_strength_bonus` | `QUESTION_FTS_STRENGTH_BONUS=0.5` | **Active, small.** `0.5/(60+47)=0.00467` — keeps a top-N BM25 hit above the pure-RRF floor, far too small to reach the top-10. | `ai_search.py:1824-1830` |
| `family_revision_rerank` | `FAMILY_REVISION_RERANK_ENABLED=True` (`ai_search_config.py:262`) | **Not fired** for this query (no revision-family intent), no bonus on gold. | `ai_search.py:1915-1919` |
| entity / revision / aux / CE / multi-query | flags OFF | **Inactive** (not evaluated). | `ai_search_config.py` |

### 4. Why `D.1.2.07` does not dominate

The query does not name the code, so no filename/code signal can fire. The only identifying signal in the query is the **floor `3.PP`**, and the single signal that knows how to use a floor discriminator — `metadata_rerank` — is disabled. The two drawing-lookup boosters that *are* enabled are both nullified for this phrasing: `drawing_intent_ranking` by the lookup-verb gate, and `document_class_affinity` by the deliberate DRAWING↔DRAWING neutrality. Meanwhile the generic Phase-3 score (`rrf × chunk_quality` + tiny question bonus) is dominated by high-frequency lexical hits (summary reports, HMG schedules, LOI), which reach 0.019–0.025 vs gold's 0.014019. Net effect: gold, though correctly retrieved and admitted at RRF 105, ends at final rank **27** — outside HIT@10 and HIT@20.

## Evidence

All figures reproduced this run (round_002) on the production index; read-only.

- **Index identity:** `doc_count=6380`, `chunk_count=161066`, `index_fingerprint=665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96` (sha256-v1), `index_max_indexed_at=2026-08-16 21:08:20`.
- **Gold:** `documents#941` name `D.1.2.07 - schéma vyztužení 3.PP.pdf`, path `.../03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/Komplet PD_NDS_Garaze_DPS/D12_Statika/OLD/D.1.2.07 - schéma vyztužení 3.PP.pdf`, **16 chunks**, and exactly **1** document matches `D.1.2.07` in the index.
- **Baseline** (`expand_query="fts"`, question mode): gold FTS/BM25 rank **47** (0-based), vector **miss**, RRF **105** (merged pool 1139 → truncated to 300, BM25-only), **admitted** to Phase-3, Phase-3 rerank / `search_output` rank **27** (1-based), score **0.014019**, **HIT@10=False, HIT@20=False**.
  - gold score = `0.00934579` (RRF) + `0.00467290` (question_fts_strength) = `0.01401869`.
- **`expand_query=False`:** gold FTS **253** (0-based), RRF **479**, **not admitted** (479 > 300 pool), HIT False — reproduces the legacy 254/480 figures (±1 jitter).
- **Experiment E1 — `METADATA_RERANK_ENABLED=True`** (in-process patch): gold Phase-3 / `search_output` rank **1**, score **0.044019** (`metadata_rerank_bonus=0.03`, `discriminator_hits=['floor:3.pp']`, `overlap_name=[]`, `overlap_path=[]`), **HIT@10=True, HIT@20=True**. Top-10 dominated by gold chunks (8/10 slots) plus `D.1.4.j.3_03_3.PP.pdf`.
- **Experiment E2 — drawing-intent variant: lookup intent forced `True`** (in-process patch of `drawing_intent_ranking.is_drawing_lookup_intent`): gold bonus `+0.04` (`drawing_class`; `filename_tokens=[]`), Phase-3 / `search_output` rank **6**, score **0.056667**, **HIT@10=True, HIT@20=True**. Sibling sheets `D.1.2.11 - schéma vyztužení 1.PP` and `D.1.2.09 - schéma vyztužení 2.PP` also surface.
- **Experiment E3 — drawing-intent variant: `DRAWING_INTENT_RANKING_ENABLED=False`**: identical to baseline (gold rank 27, score 0.014019, HIT False) — confirms the signal is a no-op for this query even when flipped off.
- **Intent gate values:** `is_drawing_lookup_intent("existuje výkres výztuže 3.PP?")=False`; `compute_drawing_intent_bonus(...)` → `{lookup:False, document_class:'DRAWING', filename_tokens:[], bonus:0.0, reason:'not_drawing_lookup'}`.
- **Metadata admission channel:** `collect_metadata_candidates(db, query)` → `{activated:False, reason:'no_drawing_lookup_intent', terms:[], floors:[], documents_matched:0, added_count:0}`.
- **Facets:** `extract_facets` → `LOCATION '3.PP'` (floor_pattern, conf 1.0), `ACTION 'výkres výztuže'`, `OTHER 'existuje'`.
- **Determinism:** gold FTS/RRF reproduced across round_001 and round_002 runs within ±1 (0-based/1-based convention differences; BM25/RRF tie-break jitter). Not a determinism failure.
- **Working tree:** `git status --short` empty, `git diff --stat` empty before and after all experiments; no commit; no config/code/index change. Index fingerprint unchanged.

## Tested hypotheses

1. **Gold is never retrieved** → **REFUTED.** Retrieved at BM25 47, RRF 105, admitted to Phase-3.
2. **Gold is admitted but Phase-3 re-scoring buries it** → **CONFIRMED.** Final rank 27, score 0.014019, top-10 dominated by non-drawing FTS hits.
3. **`drawing_intent_ranking` would fix it if the lookup gate fired** → **CONFIRMED (conditionally).** Forcing lookup intent lifts gold to rank 6 (HIT@10 True) via `+0.04` drawing-class bonus; production query does not pass the gate (`not_drawing_lookup`).
4. **`METADATA_RERANK_ENABLED=True` would rescue the case** → **CONFIRMED.** `floor:3.pp` discriminator `+0.03` → gold rank 1, HIT@10 True.
5. **Without expansion the gold is lost entirely** → **CONFIRMED.** `expand_query=False` → FTS 253 / RRF 479, not admitted (matches legacy 254/480, ±1).
6. **The drawing-metadata-admission channel adds the gold** → **REFUTED for this query.** Channel not activated (`no_drawing_lookup_intent`), zero candidates.
7. **Class affinity would lift the gold** → **REFUTED.** DRAWING↔DRAWING match deliberately neutral (`drawing_match_neutral`, bonus 0.0).

## Recommended minimal change

Two runtime-proven options (not applied; read-only analysis). Either one makes the case pass; Option A is a one-flag change, Option B is the semantically targeted code change.

- **Option A (config-only, measured):** set `METADATA_RERANK_ENABLED=True` (`ai_search_config.py:191`). Measured effect: gold **rank 1**, HIT@10 **True**; the `floor:3.pp` discriminator (+0.03) is the only production signal that matches the query's only identifying feature. Caveat: this changes Phase-3 scoring globally (token-overlap cap 0.036, discriminator cap 0.06, mismatch penalty −0.025) and needs a full regression/acceptance sweep before enabling.
- **Option B (targeted, measured):** widen the drawing-lookup gate in `drawing_intent_ranking.is_drawing_lookup_intent` (`drawing_intent_ranking.py:27-29`) to include existence/status verbs such as **`existuje`** (alongside `najdi/vyhled/ukaz/zobraz`), and apply the same gate to `drawing_metadata_admission`. Measured effect (gate forced): gold **rank 6**, HIT@10 **True**. This matches the case's own semantics — `acceptance_nds_smichov.jsonl:58` notes the query is deliberately `existuje`, not `byl schválen`, i.e. a pure single-drawing lookup, and the facet layer already classifies it as an ACTION drawing lookup. Because `drawing_intent_ranking`'s docstring explicitly guards against approval/process questions (`ai_search.py:1885-1887`), the change must stay narrowly scoped to existence verbs + sheet noun and be regression-tested against approval/process queries (`byl výkres schválen?` must not fire).
- (Not recommended as a fix on its own) widening retrieval/rerank pools or the vector channel: gold is already admitted; the loss happens in Phase-3 scoring, and the vector channel misses gold entirely.

## Risks

- **±1 rank jitter:** BM25/RRF tie-break ordering is ±1 reproducible (round_001 vs round_002). Gold's final rank 27 sits close to the HIT@20 boundary, so HIT@10/HIT@20 are robustly False now, but any future change must tolerate ±1.
- **Global blast radius of Option A:** `METADATA_RERANK_ENABLED` is global; token-overlap bonuses (cap 0.036) and discriminator bonuses/penalties (cap 0.06, −0.025) shift every query's Phase-3 order. Requires the full acceptance/regression run before production enablement.
- **Intent-gate widening (Option B) could fire on approval/process questions** that merely mention `výkres` (e.g. `byl výkres schválen?`), which the module docstring explicitly intends to exclude; must be scoped to existence verbs and validated on KD/approval queries.
- **Vector channel still misses gold.** Any Phase-3 bonus is a ranking patch, not a retrieval fix; the sheet remains absent from the vector channel.
- **Metadata-admission nondeterminism:** `pool_after_truncation` observed 300 vs 301 across otherwise identical runs (an observability-only channel; does not affect scores, but shows set-ordering sensitivity).
- **OLD-revision location:** the gold lives under `.../D12_Statika/OLD/...`; family-revision/OLD-guard features are inactive for this query today and any future change must keep the OLD/final distinction correct for this safety-critical case.

---

## files changed

- `benchmark/runs/lhh_nds_status_03_drawing_ranking_audit_report.md` — this report (the only file written).

## files not changed

- `ai_search.py`, `ai_search_config.py`, `query_facets.py`, `query_expansion.py`, `drawing_intent_ranking.py`, `drawing_metadata_admission.py`, `metadata_rerank.py`, `document_class_affinity.py`, `construction_metadata_signals.py`, `ui_services.py` — untouched.
- Production index (SQLite `project.sqlite3`) and LanceDB table — read-only, untouched.
- No config file edited. All flag experiments used in-process monkeypatching of the imported module variables, restored afterwards.

## tests/run commands

Read-only reproduction and experiments, all against the real production environment:

```
.venv/bin/python <tmp>/nds03_audit_experiments.py   # baseline (expand_query="fts"), expand_query=False,
                                                    # METADATA_RERANK_ENABLED=True,
                                                    # drawing-intent forced-lookup, DRAWING_INTENT_RANKING_ENABLED=False
```

- Gold identity and signal extraction via `benchmark.environment.get_environment("production")` and `benchmark.pipeline_trace.run_pipeline_trace` (module-level, inline python).
- No test suite executed — this is a read-only root-cause audit; no production code changed, so no regression tests required. The scratch experiment script lives in the OS temp dir (`/var/folders/.../opencode/`), not in the workspace.

## git status

Captured after all experiments (read-only state, prior to writing this file): working tree had **no modified tracked files**, `git diff --stat` empty, no commit made, index fingerprint `665de31d...f22a96` unchanged, single-threaded run.

Final `git status` (after this report file was written) — the only change is the new untracked deliverable itself:

```
On branch lh/czech-query-hardening
Your branch is ahead of 'origin/lh/czech-query-hardening' by 8 commits.
  (use "git push" to publish your local commits)

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	benchmark/runs/lhh_nds_status_03_drawing_ranking_audit_report.md

nothing added to commit but untracked files present (use "git add" to track)
```

`git diff --stat` empty — no production code, index, or config file was modified · no commit · index fingerprint `665de31d...f22a96` unchanged · single-threaded run.
