# LHH num_predict — measurement path recommendation (round_002 CLI)

Status: recommendation for the experiment rounds (ROUND 2 baseline 768, ROUND 3
512, ROUND 4 384). No inference was run in this round.

## 1. Environment facts (verified this round)

### Interpreter and venv
- Homebrew Python 3.12.12 at `/opt/homebrew/opt/python@3.12/libexec/bin/python3`
  (also `/opt/homebrew/bin/python3.12`). System `/usr/bin/python3` exists but has
  no site-packages.
- No `.venv` existed in the workspace. Created workspace-local `.venv`:
  `./.venv` (Python 3.12.12).
- Installed into `.venv`: `numpy 2.5.2`, `sentence-transformers 5.6.1`,
  `lancedb 0.25.3` (matches `requirements.txt` pins: st==5.6.1, lancedb>=0.24,<0.26,
  numpy>=1.26,<3). Nothing else was required.
- Verified: the real `ai_search.py` imports cleanly with only `numpy` at module
  level. `sentence_transformers`/`lancedb`/`torch`/`streamlit` are lazy imports
  inside functions (ai_search.py:187, 730, 810, 843) — so the LLM-measurement
  harness needs no Streamlit, no full app stack.
- Verified end-to-end read-only pipeline (no LLM): `get_environment('production')`
  loads the real index (doc_count=6380, chunk_count=161066) and
  `run_pipeline_trace(include_answer=False)` completes one NDS query in ~13 s
  with 10 final results. `ui_services`, `ai_search_config`, `pipeline_trace`,
  `benchmark.dataset.schema` all import and run in `.venv`.

### Ollama service
- Reachable at `http://127.0.0.1:11434` (config `ai_search_config.py:12`
  OLLAMA_ENDPOINT). `GET /api/tags` OK.
- Models present: `qwen3:8b` (DEFAULT_MODEL), `qwen3:14b` (COMPLEX_MODEL), plus
  `qwen3-embedding:latest`, `mistral:latest`, `gemma4:latest`.
- `qwen3:8b` and `qwen3:14b` — the only two models the experiment will call —
  are installed. No new LLM or embedding model will be downloaded.

### Embedding model (no download needed)
- `BAAI/bge-m3` is already cached in `~/.cache/huggingface/hub`
  (`models--BAAI--bge-m3`, complete snapshot, ~4.3 GB) and loads offline
  (`HF_HUB_OFFLINE=1` verified; encode produced a (1,1024) vector in ~12 s).
- `BAAI/bge-reranker-v2-m3` also cached (~2.1 GB). Neither will be downloaded.

### Dataset sizes (corrected from round_001)
- `benchmark/dataset/acceptance_nds_smichov.jsonl`: **37** cases
  (lookup 12, negative 3, factual 15, checklist 2, comparison 5).
- `benchmark/dataset/acceptance_v1.jsonl`: **24** cases (lookup 23, checklist 1).
- `fixture_queries.jsonl`: 33; `production_queries.jsonl`: 5;
  `pr74_answer_quality.jsonl`: 50.
- Round_001 recorded "NDS 72, v1 65" — the actual loader returns 37/24. The
  recommended measurement runs on the 37-case NDS set (the acceptance corpus).

## 2. Recommended measurement path

**Direct-Ollama API measurement that faithfully reuses the real production
prompt/schema/model selection from `ai_search.py`, over real retrieved context
from the production index.** Recommended over "install the full app + run
Streamlit" because the LLM call is fully isolated (constraint: no production
logic changes) and the response contains token/timing fields the app discards.

### Why direct-Ollama (not `answer()`)
- `answer()` calls `_call_ollama` (ai_search.py:3067-3072) with
  `format=CONCISE_ANSWER_SCHEMA`, `num_predict=CONCISE_JSON_NUM_PREDICT` on the
  concise path and `num_predict=None` (→2048) on the checklist path
  (ai_search.py:3052, 3071). `_call_ollama` returns only `response["response"]`
  — it discards `eval_count`, `eval_duration`, `total_duration`, `prompt_eval_count`.
- A direct `/api/generate` call with the *same* payload
  `{model, stream:false, think:false, prompt, num_predict, format=<schema>}`
  returns those fields, so the experiment can measure generation time and tokens
  exactly, while the prompt is built by the real `ai_search` constants.

### How the prompt is built (exactly as production)
For each dataset case (`question`, with real retrieved `llm_results` from
`run_pipeline_trace`):
1. `context = "\n\n".join(f"[{i}] {r['document']}... | projekt {r['project']}\n{r['quote']}" for i, r in enumerate(llm_results, 1))`
   (ai_search.py:3053).
2. `model = COMPLEX_MODEL if len(query) > 180 or len(results) > 6 else DEFAULT_MODEL`
   (ai_search.py:3053).
3. `guidance = CONCISE_JSON_GUIDANCE`; `schema = CONCISE_ANSWER_SCHEMA`
   (ai_search.py:3054-3055).
4. `prompt = f"{guidance}\n\nDOTAZ: {query}\n\nZDROJE:\n{context}"`
   (ai_search.py:3069). Checklist cases are excluded from the num_predict
   experiment (they use 2048), matching the production split.
5. Payload exactly as `_call_ollama` (ai_search.py:2518-2523):
   `{"model": model, "stream": False, "think": False, "prompt": prompt,
   "num_predict": <variant>, "format": CONCISE_ANSWER_SCHEMA}`.
   Variants: A=768 (baseline), B=512, C=384.

### Metrics per variant
- Wall-clock answer time (from before request to full response).
- `total_duration`, `eval_duration`, `prompt_eval_count`, `eval_count`
  (tokens), `done_reason` from the Ollama response.
- JSON validity: `json.loads` success; structural check against
  `CONCISE_ANSWER_SCHEMA` (has `body`, `nenalezeno`).
- Fallback usage: for the concise path, `answer()` falls back to free text
  (ai_search.py:3075-3079) on JSON parse failure — measured as "JSON error ⇒
  would fall back" per variant.
- Quality: run the real renderers `_render_concise_answer` /
  `_render_answer_item` (ai_search.py:2092, 2159) on each parsed payload and
  score against each case's `expected_answer_keywords` / `expected_fact` /
  `forbidden_answer_keywords` using `benchmark.acceptance_metrics`
  (`evaluate_acceptance_answer`), the same metric the acceptance suite uses.

### Concurrency / hardware constraint
- Sequential loop, one inference at a time (Mac M3 Pro 18 GB). No parallelism.
- Time budget: baseline 768 has `CONCISE_JSON_NUM_PREDICT` capped at 768, but
  the concise answers are 1-3 short items; measured generation is expected
  seconds-scale. 37 cases × 3 variants × 1 call ≈ 111 generations plus the same
  number of fallback re-checks; a single run should fit well within an overnight
  budget. If a variant shows pathological over-generation, the run logs
  `done_reason=length` and continues.

### Files to create (experimental harness only)
- `benchmark/runs/` report `lhh_num_predict_validation_report.md` is the final
  deliverable (written in ROUND 5).
- A scratch harness script may be placed under the workspace (e.g.
  `benchmark/lhh_num_predict_probe.py`) — read-only against `ai_search.py`, no
  production-logic edits. It will be reviewed by the auditor before inference.

## 3. Acceptance / boundaries for the experiment rounds
- No retrieval, index, embedding model, routing, or production-logic changes
  (read-only pipeline only).
- No benchmark deletion, no `git reset`, no new model downloads.
- One inference at a time.
- All three variants measured on the same 37-case NDS dataset with identical
  retrieved context per case (retrieval runs once per case; only num_predict
  varies), so the comparison isolates the num_predict effect.

## 4. No new model downloads — explicit statement
`qwen3:8b` and `qwen3:14b` are already installed and listed by
`/api/tags`; `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` are already in the HF
cache and load offline. **No new LLM or embedding model will be downloaded.**
