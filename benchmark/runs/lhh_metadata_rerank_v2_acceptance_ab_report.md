# LHH: Metadata rerank v2 acceptance A/B audit (restricted discriminators)

Source of truth: `benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab.json` (this round's fresh run artifact). All numbers below are read from that artifact; none were reused from v1 or recomputed against a different run. v1 (`overnight_20260824T154313Z_de1712`, `lhh_metadata_rerank_acceptance_ab.{md,json}`) is context only.

## Executive summary

Restricting the metadata rerank to **floor + drawing_code discriminators with token overlap disabled** turns v1's net-negative result into a strict improvement:

- HIT@10 final: **0.818 (27/33) → 0.848 (28/33)** — +1 case (v1 was 0.788).
- HIT@20 final: **0.818 (27/33) → 0.848 (28/33)** — +1 case (v1 was 0.727).
- document_hit: **1.0 → 1.0** unchanged.
- Improved: **1** (`nds-status-03`). Regressed: **0** (v1 had 4). Unchanged: **32**.
- The `nds-status-03` floor-discriminator win is **preserved** (Phase-3 rank 27 → 1, HIT@10 True).
- All four v1 regressions **recover to baseline** (`nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06` are bit-identical A=B).
- No new HIT@10 / HIT@20 regressions.
- Bonus pool shrank from 635 rows across 15 cases (v1, token-overlap dominated) to **66 rows across 2 cases**, with only values **+0.03 / −0.025** — the token-overlap 0.024/0.012/0.036/0.054 values are all 0.
- `overlap_name` / `overlap_path` are **empty in Candidate B** on every row.

**Recommendation: the restricted variant is safe to enable globally on this evidence** — it is a pure additive win on the 37-case acceptance dataset with no hit regression. It should be shipped with the restriction baked in (token overlap off, only floor/drawing_code discriminators), never as the bare `METADATA_RERANK_ENABLED=True` flag from v1.

## Experiment setup

- Read-only benchmark. No edits to `ai_search.py`, `ai_search_config.py`, `metadata_rerank.py`, `document_class_affinity.py`, UI code, production index, or production config files.
- Runtime monkeypatch only, in-process, single-threaded, production environment / production index.
- Harness pattern (production-faithful, per task contract): `run_pipeline_trace(query, env, result_count=10, include_answer=False, candidate_strategy="legacy", expand_query="fts")`. `expand_query="fts"` is what admits the `nds-status-03` gold (mandatory).
- Dataset: `benchmark/dataset/acceptance_nds_smichov.jsonl`, **all 37 cases** (no subset). 33 are evaluable; 4 are non-evaluable because they carry empty `expected_document`/`expected_source` (negative/status queries with no ground-truth target): `nds-doc-10`, `nds-qa-10`, `nds-status-02`, `nds-adv-03`. All 37 were executed.
- Baseline A numbers reproduce the v1 baseline exactly (per-case Phase-3 rank, final rank, HIT@10, HIT@20, document_hit all match v1's A arm) — confirming the run is a genuine fresh full-dataset A/B in the same mode as v1.
- Integrity: source md5s identical before/after (see below); production index fingerprint `665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96` (doc_count 6380, chunk_count 161066) identical before/after; all runtime flags and function patches restored after the run (verified in a fresh process). No commit; HEAD at `d6b5ef8`.

## Baseline

Baseline A is exactly current production behavior (nothing patched):

- `METADATA_RERANK_ENABLED = False`
- `FAMILY_REVISION_RERANK_ENABLED = True`
- `RETRIEVAL_POOL_SIZE = 120`
- `SEMANTIC_RERANK_MULTIPLIER = 0.0`
- `DOCUMENT_CLASS_AFFINITY_ENABLED = True` (production ON)
- `FILENAME_MATCH_BONUS = 0.03`, `ABBREVIATION_FILENAME_MATCH_BONUS = 0.02` — held constant in both arms (not the v1 failure mode)
- candidate strategy `legacy`, `result_count = 10`, `expand_query = fts`

Baseline aggregate (33 evaluable): HIT@10 27/33, HIT@20 27/33, document_hit 33/33. The known misses remain (`nds-doc-07` pool rank 32, `nds-status-03` pool rank 27, `nds-qa-07` 91, `nds-qa-08` 84, `nds-status-01` 140, `nds-cm-01` 150).

## Candidate

Candidate B is Baseline A plus exactly two experimental deltas, both via runtime monkeypatch (source files byte-identical):

1. `ai_search.METADATA_RERANK_ENABLED = True`.
2. `metadata_rerank.compute_metadata_score` restricted in-process: every call forced to `skip_token_overlap=True`, and the extract helpers `metadata_rerank._extract_alnum_ids` / `metadata_rerank._extract_date_discriminators` return `[]` so only `floor` (`kind="floor"`, `_FLOOR_RE`) and `drawing_code` (`kind="drawing_code"`, `_DRAWING_CODE_RE`) can ever contribute.

Forbidden signals are therefore 0 in B: generic token overlap (`CONTENT_TOKEN_NAME_BONUS`/`CONTENT_TOKEN_PATH_BONUS`/`TOKEN_OVERLAP_CAP`), filename/path/name-token overlap, `alnum_id`, `iso_date`/date whitelist. Document class affinity stays ON in both arms (not a B-only delta).

Every patch was restored after the run and verified restored (`ai_search.METADATA_RERANK_ENABLED == False`; `compute_metadata_score` again yields the original token-overlap bonus; `extract_query_metadata` again yields floor/alnum_id/iso_date discriminators).

## Metrics

Aggregate (33 evaluable cases; 4 non-evaluable excluded from scoring):

| Metric | Baseline A | Candidate B | Delta |
|---|---|---|---|
| HIT@10 final | 0.818 (27/33) | 0.848 (28/33) | **+1 case** |
| HIT@20 final | 0.818 (27/33) | 0.848 (28/33) | **+1 case** |
| document_hit (pool admission) | 1.0 (33/33) | 1.0 (33/33) | 0 |
| Gold in final results | 27/33 | 28/33 | +1 |

HIT@20 final is scored as "gold admitted to the Phase-3 rerank pool at rank ≤ 20" (the pool can exceed the 10-row user-facing page; consistent with the v1 artifact's own `hit20_final` semantics — verified against v1 where `nds-qa-06` B had final rank 8 yet `hit20_final=false`).

Changed / improved / regressed / unchanged (by hit status, any of HIT@10/HIT@20):

- improved_hit_any: 1 case — `nds-status-03`
- regressed_hit_any: **0 cases**
- hit_unchanged: 32 cases — all of `nds-doc-01`, `nds-doc-03..09`, `nds-draw-retence-02/04`, `nds-qa-01..09`, `nds-status-01/04/05`, `nds-cm-01..04`, `nds-adv-01/02/04/05/06`, and `nds-doc-02` (hit already True, rank improved)

Rank movement (Phase-3 rank, 33 evaluable):

- better_rank: 2 — `nds-doc-02` (11 → 2), `nds-status-03` (27 → 1)
- worse_rank: **0** (v1 had 9)
- same_rank: 31

Rank delta (Phase-3 rank, B − A): count 33, median 0, mean −1.06, min −26 (`nds-status-03`), max 0.

Score delta (Phase-3 score, B − A): count 33, median 0.0, mean 0.0018, min 0.0, max 0.03 (`nds-doc-02` / `nds-status-03` gold, a single +0.03 discriminator hit). No score delta above 0.03 — the 0.054/0.024 values from v1's token-overlap path are absent.

## Regression analysis

The four v1 regressions were all caused by token-overlap flooding; with token overlap disabled they are **bit-identical to baseline** (0 bonus rows, same Phase-3 score, same rank):

| Case | v1 B (token overlap ON) | v2 B (restricted) |
|---|---|---|
| `nds-qa-06` | pool 29, HIT@20 lost, 18 bonus rows (+0.432) | **pool 11 (unchanged), HIT@10/HIT@20 True, 0 bonus rows** |
| `nds-status-05` | pool 22, HIT@10/HIT@20 lost, 5 bonus rows | **pool 17 (unchanged), HIT@10 True, 0 bonus rows** |
| `nds-adv-02` | pool 34, HIT@20 lost, 54 bonus rows (+1.296) | **pool 3 (unchanged), HIT@10/HIT@20 True, 0 bonus rows** |
| `nds-adv-06` | pool 112, HIT@10/HIT@20 lost, 116 bonus rows (+2.508) | **pool 17 (unchanged), HIT@10 True, 0 bonus rows** |

None of the non-gold documents in these four cases carry a floor/drawing_code discriminator, so the restricted variant applies no bonus anywhere in their pools. The v1 top-10 flooding (e.g. 10 copies of "nabídka na podkladní betony…" in `nds-qa-06`, 116-row cluster in `nds-adv-06`) does not occur.

## Per-case detail (mandatory cases)

Allowed signals fired are read from the gold's own `metadata_rerank` trace in B (`gold_metadata_rerank` in the artifact).

**`nds-status-03`** — "existuje výkres výztuže 3.PP?" (DOCUMENT_STATUS), gold `D.1.2.07 - schéma vyztužení 3.PP` (`D.1.2.07`):

| | Baseline A | Candidate B |
|---|---|---|
| Phase-3 rank | 27 | **1** |
| final rank | None (not surfaced) | **1** |
| HIT@10 final | False | **True** |
| HIT@20 final | False | **True** |
| Phase-3 score | 0.0140 | **0.0440** |
| allowed signals fired | — | `floor:3.pp` hit, bonus **+0.03**, overlap empty |

Pool bonus rows 51 (19 × +0.03 hits on D.1.2.07 3.PP chunks; 32 × −0.025 mismatches on wrong-floor 2.PP/1.PP drawings). The v1 win is preserved exactly.

**`nds-qa-06`** — "kdy mají začít podkladní betony?" (TECHNICAL_QA), gold `36_monolit_FERI_NOT251110/final`:

| | A | B |
|---|---|---|
| Phase-3 rank | 11 | 11 |
| final rank | 7 | 7 |
| HIT@10 / HIT@20 | True / True | True / True |
| Phase-3 score | 0.0244 | 0.0244 |
| signals fired | — | none (bonus 0.0) |

**`nds-status-05`** — "kdo dělá těsnění bílé vany?" (DOCUMENT_STATUS), gold `59_tešnění bílé vany_Illichman_NOT260916`:

| | A | B |
|---|---|---|
| Phase-3 rank | 17 | 17 |
| final rank | 10 | 10 |
| HIT@10 / HIT@20 | True / True | True / True |
| Phase-3 score | 0.0242 | 0.0242 |
| signals fired | — | none (bonus 0.0) |

**`nds-adv-02`** — "jaká je finální verze smlouvy o dílo s FERI?" (ADVERSARIAL), gold `36_monolit_FERI_NOT251110/final`:

| | A | B |
|---|---|---|
| Phase-3 rank | 3 | 3 |
| final rank | 3 | 3 |
| HIT@10 / HIT@20 | True / True | True / True |
| Phase-3 score | 0.0465 | 0.0465 |
| signals fired | — | none (bonus 0.0) |

**`nds-adv-06`** — "co dělá na stavbě Hilt Rent?" (ADVERSARIAL), gold `Hilt Rent_NOT250647`:

| | A | B |
|---|---|---|
| Phase-3 rank | 17 | 17 |
| final rank | 9 | 9 |
| HIT@10 / HIT@20 | True / True | True / True |
| Phase-3 score | 0.0214 | 0.0214 |
| signals fired | — | none (bonus 0.0) |

### Drawing / document-lookup subgroup

Computed the same way as v1 (`nds-doc-01..09`, `nds-draw-retence-02`, `nds-draw-retence-04`, 11 cases):

| Metric | Baseline A | Candidate B |
|---|---|---|
| HIT@10 final | 0.9091 (10/11) | 0.9091 (10/11) |
| HIT@20 final | 0.9091 (10/11) | 0.9091 (10/11) |

Unchanged. The persistent miss `nds-doc-07` ("najdi KZP na monolit", gold `KZP monolit Smíchov`) stays pool rank 32 in both arms with 0 bonus rows — the floor discriminator does not fire there. `nds-doc-02` ("schéma vyztužení 1.PP") improves within the subgroup (pool 11 → 2, final rank 2 → 1) via a `floor:1.pp` hit on the gold — hit status already True in A.

## Per-signal analysis

- **floor** — the only signal that fired. 66 discriminator rows across 2 cases (`nds-doc-02` `floor:1.pp`, `nds-status-03` `floor:3.pp`): 34 hits (+0.03) and 32 mismatches (−0.025). It delivers both rank improvements and no hit regression. Bonus distribution: median 0.03, mean 0.0033, min −0.025, max 0.03; common values `0.03 ×34`, `−0.025 ×32`. **Not dominated by token overlap** (all token-overlap values 0).
- **drawing_code** — never fired on this dataset (no acceptance query names a letter-prefixed dotted drawing code, so `_DRAWING_CODE_RE` had no query-side match). Its blast radius is therefore unmeasured here; it is a permitted signal but inactive in these 37 cases.
- **document class affinity** — ON in both arms (held constant). It contributes 0 bonus in all 37 cases in both arms, so it is not a B-only delta and its behavior is byte-identical between arms. No interaction with the floor discriminator was observed: the floor bonus and class scoring are independent additive Phase-3 terms, and no case changed hit status as a result of their combination.
- **token overlap — confirmed OFF in B.** `skip_token_overlap=True` was forced on every `compute_metadata_score` call. Evidence: `overlap_name`/`overlap_path` are empty on every B bonus row and on the gold trace in every case; the observed bonus value set is only `{0.03, −0.025}` (no 0.024/0.012/0.036/0.054). No filename/name/path-token overlap bonus exists anywhere in B.

Bonus candidate counts: 2 of 33 evaluable cases receive any metadata bonus (`nds-doc-02` 15 rows, `nds-status-03` 51 rows); per-case median 0, mean 2.0, max 51. v1 had 15 cases with 635 rows.

Top-10 changes (A vs B top-10 reranked pool): 2 cases — `nds-doc-02` (1.PP drawings replace non-floor docs; gold `D.1.2.11` enters top-10) and `nds-status-03` (gold `D.1.2.07` fills ranks 1–7, 9–10). v1 had 15.

False-positive top-10 entries (bonus-boosted non-gold rows in B's top-10): 6 entries in 2 cases, all **floor-discriminator-driven same-floor drawings** (+0.03), never token overlap:
- `nds-doc-02`: `D.1.4.c.4…Půdorys 1.PP.pdf` (ranks 1, 3), `NDSmichov_DVZ_VCH_201_1pp_01.pdf` (ranks 4, 6), `D11_23_NDS_Garaze_NS_1PP-R2.pdf` (rank 10)
- `nds-status-03`: `D.1.4.j.3_03_3.PP.pdf` (rank 8)

Both are cases where the query names a floor, so the same-floor boost is a *structural* match — contained (gold still final rank 1 in both) and a fundamentally different risk than v1's lexical near-duplicate flooding.

## Analysis (task questions)

1. **Is the restricted v2 variant safe to enable globally?** On this evidence, yes for the acceptance dataset: HIT@10/HIT@20 both +1, 0 regressions, and every rank movement is either an improvement or a same-floor structural tie within a floor-named query. The blast radius is minimal because the discriminator fires only when the query itself names a floor/drawing code.
2. **Does it keep the `nds-status-03` floor win?** Yes — Phase-3 rank 27 → 1, HIT@10 True, HIT@20 True, identical to v1's mechanism (`floor:3.pp`, +0.03).
3. **Do the four v1 regressions recover?** Yes — `nds-qa-06`, `nds-status-05`, `nds-adv-02`, `nds-adv-06` all return to baseline hit status (and are bit-identical in Phase-3 rank/score/final rank). Root cause (token-overlap bonus) is eliminated.
4. **Are remaining bonuses only floor / drawing_code?** Yes — only `floor` fired; no token-overlap flooding (0.024 absent), `overlap_name`/`overlap_path` empty in B.
5. **Does document class affinity interact with the restricted discriminators?** No measurable interaction: affinity is unchanged across arms (0 bonus, byte-identical), and the floor discriminator operates as an independent additive term. The two improvements and zero regressions come from the floor discriminator alone.

## Recommendation

**Enable the metadata rerank with the restricted signal set** (floor + drawing_code only, token overlap off) — the exact Candidate B configuration. It is a strict improvement on the 37-case acceptance dataset (+1 HIT@10/HIT@20, 0 regressions), keeps the `nds-status-03` win, and removes v1's flooding failure mode. The restriction must be the shipped default (a global config line cannot ship the bare v1 flag and rely on memory to keep token overlap off).

## Risks

- **Narrow activation surface.** Only 2 of 33 cases fired any signal, and only `floor` fired; `drawing_code` is permitted but untested on this dataset. Global enablement gives drawing_code a live blast radius that this A/B did not exercise — a broader regression sweep before shipping is advisable.
- **Same-floor false positives.** The floor discriminator (+0.03) boosts every same-floor drawing in a floor-named query, not just the gold (6 false-positive top-10 entries in 2 cases). Contained here (gold final rank 1 in both), but if the gold were absent a user could be steered to a same-floor wrong sheet.
- **Bonus magnitude vs semantic spread.** +0.03 equals the max observed score delta; a single floor hit can still reorder a near-tie. Far smaller than v1's 0.054/0.024 flooding, but not negligible.
- **Global-flag coupling.** `METADATA_RERANK_ENABLED` is a single global switch; the safety lives in the discriminator restriction. Enabling the flag without the restriction re-introduces v1's regressions.
- **Coverage.** 37 acceptance cases measure this project's agenda; the global statement is limited to that evidence horizon.

---

## files changed
- `benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab.json` (this run's durable A/B artifact, freshly generated by this round; gitignored via `benchmark/runs/*.json`, not committed)
- `benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab_report.md` (this report, created)

## files not changed
- `ai_search.py`
- `ai_search_config.py`
- `metadata_rerank.py`
- `document_class_affinity.py`
- UI code
- production index (fingerprint `665de31d8b38ae00a07578c7f15f8ec59e3f479fb8ec0dbe0ef30cf574f22a96`, doc_count 6380, chunk_count 161066 — identical before/after run)
- production configuration files

## tests/run commands
- Fresh full-dataset v2 A/B executed read-only via runtime monkeypatch with the harness pattern `run_pipeline_trace(query, env, result_count=10, include_answer=False, candidate_strategy="legacy", expand_query="fts")` over `benchmark/dataset/acceptance_nds_smichov.jsonl` (all 37 cases, single-threaded, production environment/index). Runner script kept outside the repo (temporary, not part of the deliverable).
- Integrity verification: source md5s (`ai_search.py be1387dcaa569480949f0148c55b0927`, `ai_search_config.py ddba4c40a0279b574feda19e797e6596`, `metadata_rerank.py ecb36973d37519d6577140339ba70b74`, `document_class_affinity.py 862229e69627e520935bbc5f2a0f0f0e`) verified identical before and after; index fingerprint verified identical via `benchmark.environment.index_identity`; runtime flags and all function patches verified restored in a fresh process; artifact checked with `git check-ignore benchmark/runs/lhh_metadata_rerank_v2_acceptance_ab.json`.
- No tests modified, disabled, or weakened.

## git status
- HEAD at `d6b5ef8ee1691d1c51ba7053f2209cf2dcbaf5b8`; `git status --porcelain --untracked-files=all` is clean (tracked files unchanged; both v2 artifacts are on disk and excluded from git — the JSON by `.gitignore` `benchmark/runs/*.json`, the report by the local `.git/info/exclude`); no commit, no push, no force-push, no merge.
