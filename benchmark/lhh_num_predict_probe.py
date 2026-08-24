#!/usr/bin/env python3
"""LHH num_predict validation — measurement harness (ROUND 2 baseline + variants).

Fidelity design (validated against ai_search.py on this workspace):
- Retrieval: real `benchmark.pipeline_trace.run_pipeline_trace(include_answer=False)`
  -> `final_results`, the exact input production `answer()` receives (same as
  benchmark/acceptance_run_nds.py::_ask). Result count = production
  settings.result_count; is_question from real classify_query; expand_query
  default (matches current app path).
- Retrieval A/B (semantic Phase-3): same dataset/index/query/pipeline; only
  `ai_search.SEMANTIC_RERANK_MULTIPLIER` is monkeypatched (A=2.0, B=0.0).
  ai_search.py is never edited. Each case records `retrieval_variants` with
  top_rrf / top_rerank / final_results / HIT@5 / HIT@20 vs expected_source.
- Inference: runs the REAL production `ai_search.answer()` with the module global
  `_call_ollama` monkeypatched at runtime ONLY to (a) replicate the exact
  payload/transport of `_call_ollama` (ai_search.py:2518-2523) and (b) record
  the full Ollama response (total/eval duration, eval_count, prompt_eval_count,
  done_reason) that production discards. The returned `response` string flows
  back through answer() unchanged (JSON parse, renderers, fallback, confidence,
  fact injection all run exactly as production).
- Only ONE value is varied for answer variants: the `num_predict` of the CONCISE
  structured call (format_schema is CONCISE_ANSWER_SCHEMA). Checklist (2048) and
  free-text fallback (2048) keep production values.
- One inference at a time (sequential loop). No new model downloads. No edits
  to production source/config/index/dataset. No git operations.

Output: a single raw JSON artifact with per-case per-variant measurements plus
run metadata. The final report is NOT written by this harness.

Usage:
  python benchmark/lhh_num_predict_probe.py --out benchmark/runs/lhh_num_predict_raw_measurements.json
  python benchmark/lhh_num_predict_probe.py --dry-run --limit 3   # zero inference
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_search  # noqa: E402
import ai_search_config  # noqa: E402
import benchmark.acceptance_metrics as metrics  # noqa: E402
from benchmark.dataset.schema import load_dataset  # noqa: E402
from benchmark.environment import get_environment  # noqa: E402
from benchmark.pipeline_trace import run_pipeline_trace  # noqa: E402

VARIANTS = [768, 512, 384]
OLLAMA_ENDPOINT = ai_search_config.OLLAMA_ENDPOINT
# Diagnostic-only: top-k RRF/rerank rows attached to each variant. Does not
# change retrieval, ranking, or answer().
RETRIEVAL_DEBUG_TOP_K = 20

# A/B semantic Phase-3 rerank (monkeypatch only — ai_search.py untouched).
# A = production default; B = semantic contribution nulled.
RETRIEVAL_AB_VARIANTS = (
    ("A", 2.0),
    ("B", 0.0),
)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _build_retrieval_debug(trace, *, top_k: int = RETRIEVAL_DEBUG_TOP_K) -> dict | None:
    """Snapshot top RRF + rerank rows from an existing PipelineTrace.

    Read-only reshape of SearchTrace / PipelineTrace fields already populated
    by run_pipeline_trace(). Never calls search() and never changes ranking.
    """
    if trace is None:
        return None
    search_trace = getattr(trace, "search_trace", None)
    rrf_raw = list(getattr(search_trace, "rrf_candidates", None) or [])
    fusion_meta = {
        row.get("chunk_id"): row
        for row in (getattr(trace, "fusion_candidates", None) or [])
        if row.get("chunk_id")
    }
    top_rrf = []
    for row in rrf_raw[:top_k]:
        cid = row.get("chunk_id")
        meta = fusion_meta.get(cid) or {}
        top_rrf.append({
            "chunk_id": cid,
            "document_id": row.get("document_id"),
            "document": meta.get("document"),
            "path": meta.get("path"),
            "score": row.get("score"),
            "bm25_rank": row.get("bm25_rank"),
            "vector_rank": row.get("vector_rank"),
        })
    top_rerank = [
        {
            "chunk_id": row.get("chunk_id"),
            "document": row.get("document"),
            "path": row.get("path"),
            "score": row.get("score"),
        }
        for row in (getattr(trace, "reranked", None) or [])[:top_k]
    ]
    return {"top_rrf": top_rrf, "top_rerank": top_rerank}


def _expected_source_needles(case) -> list[str]:
    """Needles for retrieval HIT@k — prefer expected_source, else expected docs."""
    sources = list(getattr(case, "expected_source_contains", None) or [])
    if sources:
        return sources
    return list(getattr(case, "expected_documents", None) or [])


def _snapshot_final_results(rows, *, top_k: int = RETRIEVAL_DEBUG_TOP_K) -> list[dict]:
    out = []
    for i, row in enumerate(list(rows or [])[:top_k], start=1):
        out.append({
            "rank": i,
            "document": row.get("document"),
            "path": row.get("path"),
            "score": row.get("score"),
            "chunk_id": row.get("chunk_id"),
        })
    return out


def _hit_at_expected_source(case, ranked_rows) -> dict:
    """HIT@5 / HIT@20 against expected_source (fallback: expected_documents)."""
    needles = _expected_source_needles(case)
    if not needles:
        return {
            "hit_at_5": None,
            "hit_at_20": None,
            "rank": None,
            "needles": [],
        }
    found, rank = metrics.document_hit(needles, list(ranked_rows or []))
    return {
        "hit_at_5": bool(found and rank is not None and rank <= 5),
        "hit_at_20": bool(found and rank is not None and rank <= 20),
        "rank": rank,
        "needles": needles,
    }


def build_retrieval_ab_record(
    *,
    variant_name: str,
    multiplier: float,
    trace,
    case,
    retrieval_ms: float,
) -> dict:
    """JSON shape for one semantic-rerank A/B retrieval variant."""
    debug = _build_retrieval_debug(trace) or {"top_rrf": [], "top_rerank": []}
    final_results = list(getattr(trace, "final_results", None) or [])
    # HIT@k uses Phase-3 order (what SEMANTIC_RERANK_MULTIPLIER changes), then
    # falls back to final_results when reranked is empty.
    ranked = list(getattr(trace, "reranked", None) or [])
    if not ranked:
        ranked = final_results
    hits = _hit_at_expected_source(case, ranked)
    return {
        "variant_name": variant_name,
        "semantic_rerank_multiplier": multiplier,
        "top_rrf": debug["top_rrf"],
        "top_rerank": debug["top_rerank"],
        "final_results": _snapshot_final_results(final_results),
        "hit_at_5": hits["hit_at_5"],
        "hit_at_20": hits["hit_at_20"],
        "expected_source_rank": hits["rank"],
        "expected_source_needles": hits["needles"],
        "retrieval_ms": retrieval_ms,
        "final_results_count": len(final_results),
        "reranked_count": len(getattr(trace, "reranked", None) or []),
    }


def run_retrieval_ab(case, env) -> dict[str, dict]:
    """Run the same query twice: semantic rerank ON (A) vs OFF (B).

    Monkeypatches ai_search.SEMANTIC_RERANK_MULTIPLIER only; restores afterward.
    Does not edit ai_search.py.
    """
    previous = ai_search.SEMANTIC_RERANK_MULTIPLIER
    out: dict[str, dict] = {}
    try:
        for variant_name, multiplier in RETRIEVAL_AB_VARIANTS:
            ai_search.SEMANTIC_RERANK_MULTIPLIER = multiplier
            t0 = time.perf_counter()
            # result_count>=20 so HIT@20 on final_results is meaningful when
            # settings.result_count would otherwise truncate earlier.
            trace = run_pipeline_trace(
                case.question, env, result_count=20, include_answer=False,
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 3)
            out[variant_name] = build_retrieval_ab_record(
                variant_name=variant_name,
                multiplier=multiplier,
                trace=trace,
                case=case,
                retrieval_ms=retrieval_ms,
            )
    finally:
        ai_search.SEMANTIC_RERANK_MULTIPLIER = previous
    return out


class Recorder:
    """Collects every intercepted `_call_ollama` invocation for one answer()."""

    def __init__(self) -> None:
        self.num_predict_override: int | None = None
        self._current: list[dict] = []

    def reset(self) -> None:
        self._current = []

    def drain(self) -> list[dict]:
        out = list(self._current)
        self._current = []
        return out


recorder = Recorder()


def _build_payload(model, prompt, format_schema, num_predict):
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "prompt": prompt,
        "num_predict": (
            ai_search_config.OLLAMA_NUM_PREDICT if num_predict is None else num_predict
        ),
    }
    if format_schema is not None:
        payload["format"] = format_schema
    return payload


def _call_ollama_recorder(model, prompt, format_schema=None, timeout=240, num_predict=None):
    """Runtime replacement for ai_search._call_ollama.

    Replicates the exact production payload and transport (ai_search.py:2518-2523)
    but records the full Ollama response (which production discards) and applies
    the experiment's num_predict override ONLY to the concise structured call.
    """
    if format_schema is ai_search.CONCISE_ANSWER_SCHEMA:
        role = "concise"
        num_predict = recorder.num_predict_override  # the experiment variable
    elif format_schema is ai_search.STRUCTURED_ANSWER_SCHEMA:
        role = "checklist"
    else:
        role = "fallback"
    payload = _build_payload(model, prompt, format_schema, num_predict)
    entry = {
        "role": role,
        "model": model,
        "num_predict_payload": payload["num_predict"],
        "prompt_len_chars": len(prompt),
        "prompt": prompt,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        OLLAMA_ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read())
    except Exception as exc:  # production _call_ollama propagates, so do we
        entry["wall_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        entry["error"] = f"{type(exc).__name__}: {exc}"
        recorder._current.append(entry)
        raise
    entry["wall_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    entry.update(
        {
            "response_text": data.get("response"),
            "response_len_chars": len(data.get("response") or ""),
            "total_duration_ns": data.get("total_duration"),
            "eval_duration_ns": data.get("eval_duration"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
            "eval_count": data.get("eval_count"),
            "done_reason": data.get("done_reason"),
            "load_duration_ns": data.get("load_duration"),
        }
    )
    recorder._current.append(entry)
    return data["response"]


def _call_ollama_dryrun(model, prompt, format_schema=None, timeout=240, num_predict=None):
    """Zero-inference stand-in: logs the exact call and returns a canned valid
    concise payload so answer() completes without any Ollama request."""
    if format_schema is ai_search.CONCISE_ANSWER_SCHEMA:
        role = "concise"
        num_predict = recorder.num_predict_override
    elif format_schema is ai_search.STRUCTURED_ANSWER_SCHEMA:
        role = "checklist"
    else:
        role = "fallback"
    payload = _build_payload(model, prompt, format_schema, num_predict)
    recorder._current.append(
        {
            "role": role,
            "model": model,
            "num_predict_payload": payload["num_predict"],
            "prompt_len_chars": len(prompt),
            "prompt": prompt,
            "dryrun": True,
            "response_text": json.dumps({"body": [], "nenalezeno": True}),
        }
    )
    return '{"body": [], "nenalezeno": true}'


def _json_check(entry: dict) -> dict:
    """Independent JSON-validity check of the concise raw response."""
    raw = entry.get("response_text")
    out = {"json_parse_ok": False, "schema_keys_ok": False, "body_is_list": False}
    if raw is None:
        return out
    try:
        parsed = json.loads(raw)
    except Exception:
        return out
    if not isinstance(parsed, dict):
        return out
    out["json_parse_ok"] = True
    out["schema_keys_ok"] = "body" in parsed and "nenalezeno" in parsed
    out["body_is_list"] = isinstance(parsed.get("body"), list)
    return out


def _quality(case, results, ans) -> dict:
    found, correct, missing, used_expected = metrics.evaluate_acceptance_answer(
        case, results, ans
    )
    citation_correct, forbidden_hit, unsupported = metrics.evaluate_citations(case, ans)
    return {
        "document_found": found,
        "answer_correct": correct,
        "missing_phrases": missing,
        "answer_used_expected_source": used_expected,
        "citation_correct": citation_correct,
        "forbidden_document_hit": forbidden_hit,
        "unsupported_claim": unsupported,
    }


def run_case(case, env, variants, dry_run) -> dict:
    """Retrieve A/B (semantic rerank ON/OFF), then answer() per num_predict variant.

    Retrieval A/B uses the same dataset case / index / query / pipeline; only
    SEMANTIC_RERANK_MULTIPLIER is monkeypatched (restored afterward). Answer
    variants reuse production multiplier (2.0) via a fresh production retrieval.
    """
    retrieval_variants = run_retrieval_ab(case, env)

    # Production retrieval for the existing num_predict answer experiment
    # (must not inherit B's multiplier=0).
    t0 = time.perf_counter()
    trace = run_pipeline_trace(case.question, env, result_count=10, include_answer=False)
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 3)
    results = list(trace.final_results)
    retrieval_debug = _build_retrieval_debug(trace)

    case_rec = {
        "case_id": case.id,
        "query": case.question,
        "category": case.category,
        "type": case.type,
        "expected_outcome": case.expected_outcome,
        "checklist": ai_search._is_checklist_query(case.question),
        "retrieval_ms": retrieval_ms,
        "results_count": len(results),
        "retrieval_variants": retrieval_variants,
        "variants": {},
    }
    if not results:
        case_rec["path"] = "no_results"
        return case_rec

    # Baseline pass (variant=768) always runs and reveals the real production path.
    for variant in variants:
        recorder.reset()
        recorder.num_predict_override = variant
        t1 = time.perf_counter()
        ans = ai_search.answer(case.question, results)
        wall_ms = round((time.perf_counter() - t1) * 1000, 3)
        calls = recorder.drain()

        concise = next((c for c in calls if c["role"] == "concise"), None)
        checklist_calls = [c for c in calls if c["role"] == "checklist"]
        fallback_calls = [c for c in calls if c["role"] == "fallback"]
        no_llm = not calls and ans.get("model") == "drawing-navigation"

        vrec = {
            "answer_wall_ms": wall_ms,
            "answer_model": ans.get("model"),
            "answer_confidence": ans.get("confidence"),
            "answer_text": ans.get("answer"),
            "path": (
                "drawing_no_llm"
                if no_llm
                else (
                    "checklist"
                    if checklist_calls and not concise
                    else "concise" if concise else "other"
                )
            ),
            "llm_calls": calls,
            "fallback_used": bool(fallback_calls),
            "retrieval_debug": retrieval_debug,
        }
        if concise is not None:
            vrec["concise_json"] = _json_check(concise)
        vrec["quality"] = _quality(case, results, ans)
        case_rec["variants"][str(variant)] = vrec

    return case_rec


def warmup(dry_run: bool) -> None:
    """Load candidate models so measured timings exclude Ollama load.

    DEFAULT_MODEL is warmed first, COMPLEX_MODEL LAST so it stays resident when
    the measured loop starts (the experiment routes every NDS case to
    COMPLEX_MODEL because all cases return >6 results). Non-fatal: a warmup
    failure is logged and the run continues (the first measured call of that
    model will then include its load cost, which is recorded in the artifact).
    """
    if dry_run:
        return
    probe = {"stream": False, "think": False,
             "prompt": "Odpověz jednoslovně: OK.", "num_predict": 8}
    for model in (ai_search_config.DEFAULT_MODEL, ai_search_config.COMPLEX_MODEL):
        payload = dict(probe, model=model)
        try:
            req = urllib.request.Request(
                OLLAMA_ENDPOINT, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                json.loads(resp.read())
            print(f"warmup done: {model}", flush=True)
        except Exception as exc:
            print(f"warmup warning ({model}): {type(exc).__name__}: {exc}", flush=True)
        time.sleep(2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "benchmark/dataset/acceptance_nds_smichov.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "benchmark/runs/lhh_num_predict_raw_measurements.json"))
    parser.add_argument("--variants", default="768,512,384")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N cases")
    parser.add_argument("--case", action="append", help="restrict to the given case id(s) (repeatable)")
    parser.add_argument(
        "--budget-seconds", type=int, default=0,
        help="hard global wall-clock budget; stop before the next case once exceeded",
    )
    parser.add_argument("--dry-run", action="store_true", help="zero inference: verify prompt/route only")
    args = parser.parse_args()

    variants = [int(v) for v in args.variants.split(",") if v.strip()]
    dataset_path = Path(args.dataset)
    cases = load_dataset(dataset_path)
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c.id in wanted]
        missing = wanted - {c.id for c in cases}
        if missing:
            print(f"WARNING: case ids not found in dataset: {sorted(missing)}", flush=True)
    elif args.limit:
        cases = cases[: args.limit]
    budget_start = time.time()
    print(f"dataset: {dataset_path.name} ({len(cases)} cases); variants={variants}", flush=True)

    env = get_environment("production")
    print(
        f"environment: production; db={env.db_path.name}; index identity="
        f"{json.dumps(env.describe())}", flush=True
    )
    print("models: " + json.dumps(sorted({ai_search_config.DEFAULT_MODEL, ai_search_config.COMPLEX_MODEL})), flush=True)

    source_hashes = {
        "ai_search.py": _md5(ROOT / "ai_search.py"),
        "ai_search_config.py": _md5(ROOT / "ai_search_config.py"),
    }

    if args.dry_run:
        ai_search._call_ollama = _call_ollama_dryrun
    else:
        ai_search._call_ollama = _call_ollama_recorder
        warmup(False)

    run_meta = {
        "tool": "benchmark/lhh_num_predict_probe.py",
        "mode": "dry_run" if args.dry_run else "live",
        "dataset": str(dataset_path),
        "dataset_cases_total": len(load_dataset(dataset_path)),
        "dataset_cases_run": len(cases),
        "variants": variants,
        "retrieval_ab_variants": [
            {"variant_name": name, "semantic_rerank_multiplier": mult}
            for name, mult in RETRIEVAL_AB_VARIANTS
        ],
        "endpoint": OLLAMA_ENDPOINT,
        "default_model": ai_search_config.DEFAULT_MODEL,
        "complex_model": ai_search_config.COMPLEX_MODEL,
        "ollama_num_predict": ai_search_config.OLLAMA_NUM_PREDICT,
        "concise_json_num_predict": ai_search.CONCISE_JSON_NUM_PREDICT,
        "source_sha256_md5": source_hashes,
        "flags": {
            "ENTITY_HINTS_ENABLED": ai_search.ENTITY_HINTS_ENABLED,
            "QUERY_FOCUSED_CONTEXT_PACKING_ENABLED": ai_search.QUERY_FOCUSED_CONTEXT_PACKING_ENABLED,
            "JSON_SENTINEL_FALLBACK_ENABLED": ai_search.JSON_SENTINEL_FALLBACK_ENABLED,
            "DOCUMENT_STATE_GATE_ENABLED": ai_search.DOCUMENT_STATE_GATE_ENABLED,
            "EVIDENCE_RUNTIME_VALIDATION_ENABLED": ai_search.EVIDENCE_RUNTIME_VALIDATION_ENABLED,
            "OLD_REVISION_GUARD_ENABLED": ai_search.OLD_REVISION_GUARD_ENABLED,
            "CITATION_CONTRACT_ENABLED": ai_search.CITATION_CONTRACT_ENABLED,
            "FALLBACK_CITATION_CONTRACT_ENABLED": ai_search.FALLBACK_CITATION_CONTRACT_ENABLED,
            "TECHNICAL_FACT_INJECTION_ENABLED": ai_search.TECHNICAL_FACT_INJECTION_ENABLED,
        },
        "started_epoch": time.time(),
    }

    per_case = []
    for idx, case in enumerate(cases, start=1):
        if args.budget_seconds and (time.time() - budget_start) >= args.budget_seconds:
            print(
                f"BUDGET_EXCEEDED after {args.budget_seconds}s at case #{idx} ({case.id}); "
                f"stopping with partial results",
                flush=True,
            )
            break
        rec = run_case(case, env, variants, args.dry_run)
        per_case.append(rec)
        p = rec.get("variants", {})
        pkeys = sorted(p)
        brief = (
            f"[{idx}/{len(cases)}] {case.id}: path={rec.get('path') or (p[pkeys[0]]['path'] if pkeys else '?')} "
            f"checklist={rec['checklist']} results={rec['results_count']} "
            f"retrieval={rec['retrieval_ms']:.0f}ms"
        )
        rv = rec.get("retrieval_variants") or {}
        for name in ("A", "B"):
            row = rv.get(name) or {}
            brief += (
                f" | ret-{name}: hit@5={row.get('hit_at_5')} hit@20={row.get('hit_at_20')} "
                f"rank={row.get('expected_source_rank')}"
            )
        if pkeys and not args.dry_run:
            for k in pkeys:
                v = p[k]
                concise = v.get("concise_json")
                ok = concise.get("json_parse_ok") if concise else "-"
                brief += f" | {k}: wall={v['answer_wall_ms']:.0f}ms eval={v['llm_calls'][0].get('eval_count') if v['llm_calls'] else '-'}tok json_ok={ok} correct={v['quality']['answer_correct']}"
        print(brief, flush=True)

    artifact = {
        "metadata": run_meta,
        "finished_epoch": time.time(),
        "cases": per_case,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"artifact written: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
