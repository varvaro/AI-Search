#!/usr/bin/env python3
"""Diagnostic driver for the CONCISE_JSON_NUM_PREDICT validation experiment.

Runs the EXISTING acceptance harness (`acceptance_runner.run_acceptance_benchmark`)
against the real production index, one case at a time, while instrumenting
`ai_search._call_ollama` at runtime (in-memory only - no file or config change)
to capture the full `/api/generate` response: eval_count, eval_duration,
total_duration, JSON validity and free-text fallback usage.

The target `CONCISE_JSON_NUM_PREDICT` is applied by temporarily assigning the
module attribute in memory (`ai_search.CONCISE_JSON_NUM_PREDICT = N`), which
the production answer path reads at call time (ai_search.py:3071). Nothing on
disk is mutated.

Usage (from repo root, inside .venv):
    .venv/bin/python benchmark/lh_num_predict_driver.py --num-predict 768
    .venv/bin/python benchmark/lh_num_predict_driver.py --num-predict 512
    .venv/bin/python benchmark/lh_num_predict_driver.py --num-predict 384
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT))

import ai_search  # noqa: E402
from benchmark import acceptance_runner  # noqa: E402
from benchmark.dataset.schema import load_dataset  # noqa: E402

RUNS_DIR = ROOT / "benchmark" / "runs"

_orig_call_ollama = ai_search._call_ollama
_orig_answer = ai_search.answer

CALL_LOG: list[dict] = []


def _instrumented_call_ollama(model, prompt, format_schema=None, timeout=240, num_predict=None):
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "prompt": prompt,
        "num_predict": ai_search.OLLAMA_NUM_PREDICT if num_predict is None else num_predict,
    }
    if format_schema is not None:
        payload["format"] = format_schema
    req = urllib.request.Request(
        ai_search.OLLAMA_ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            full = json.loads(response.read())
    except Exception as exc:
        CALL_LOG.append({
            "type": "llm",
            "model": model,
            "num_predict": payload["num_predict"],
            "format_schema": bool(format_schema),
            "error": f"{type(exc).__name__}: {exc}",
            "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        raise
    CALL_LOG.append({
        "type": "llm",
        "model": model,
        "num_predict": payload["num_predict"],
        "format_schema": bool(format_schema),
        "response": full.get("response", ""),
        "eval_count": full.get("eval_count"),
        "prompt_eval_count": full.get("prompt_eval_count"),
        "eval_duration": full.get("eval_duration"),
        "total_duration": full.get("total_duration"),
        "load_duration": full.get("load_duration"),
        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
    })
    return full.get("response", "")


def _marked_answer(query, results):
    CALL_LOG.append({"type": "answer_start", "query": query})
    return _orig_answer(query, results)


def segment_calls(cases) -> list[dict]:
    """Split CALL_LOG into per-case records using answer_start markers."""
    case_by_q = {}
    for c in cases:
        for q in [c.question] + list(c.follow_up_questions or []):
            case_by_q.setdefault(q, []).append(c.id)

    per_case = {c.id: {"calls": []} for c in cases}
    order = {c.id: i for i, c in enumerate(cases)}
    current = None
    for entry in CALL_LOG:
        if entry["type"] == "answer_start":
            ids = case_by_q.get(entry["query"])
            if ids:
                current = min(ids, key=lambda i: order.get(i, 10**9))
            else:
                current = None
            continue
        if current is not None:
            per_case[current]["calls"].append(entry)
    return per_case


def summarize_case(case, calls, acc_case) -> dict:
    structured = [c for c in calls if c.get("format_schema")]
    free_text = [c for c in calls if not c.get("format_schema")]
    structured_errors = [c for c in structured if "error" in c]
    structured_ok = [c for c in structured if "error" not in c]

    json_parse_fail = False
    for c in structured_ok:
        try:
            json.loads(c["response"])
        except Exception:
            json_parse_fail = True

    tokens = sum(c.get("eval_count") or 0 for c in calls if c.get("eval_count"))
    prompt_tokens = sum(c.get("prompt_eval_count") or 0 for c in calls if c.get("prompt_eval_count"))
    eval_dur = sum(c.get("eval_duration") or 0 for c in calls if c.get("eval_duration"))
    wall_ms = sum(c.get("wall_ms") or 0 for c in calls)

    fallback_used = bool(free_text)
    # JSON path succeeded only when a structured attempt completed with parseable
    # JSON and no fallback generation followed.
    json_valid = bool(structured_ok) and not json_parse_fail and not structured_errors and not fallback_used

    return {
        "case_id": case.id,
        "question": case.question,
        "n_calls": len(calls),
        "n_structured": len(structured),
        "n_free_text": len(free_text),
        "n_structured_errors": len(structured_errors),
        "json_parse_fail": json_parse_fail,
        "fallback_used": fallback_used,
        "json_valid": json_valid,
        "tokens_total": tokens,
        "prompt_tokens_total": prompt_tokens,
        "eval_duration_ms": round(eval_dur / 1_000_000, 2),
        "llm_wall_ms": round(wall_ms, 2),
        "answer_correct": acc_case.get("answer_correct"),
        "citation_correct": acc_case.get("citation_correct"),
        "critical_error": acc_case.get("critical_error"),
        "answer_ms": acc_case.get("answer_ms"),
        "total_ms": acc_case.get("total_ms"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="num_predict validation driver")
    ap.add_argument("--num-predict", type=int, default=768, help="CONCISE_JSON_NUM_PREDICT value to measure")
    ap.add_argument("--dataset", default="acceptance_nds_smichov.jsonl")
    ap.add_argument("--case", action="append", help="restrict to case ids (repeatable)")
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    args = ap.parse_args()

    if args.num_predict != ai_search.CONCISE_JSON_NUM_PREDICT:
        print(f"Applying in-memory CONCISE_JSON_NUM_PREDICT = {args.num_predict}", flush=True)
        ai_search.CONCISE_JSON_NUM_PREDICT = args.num_predict
    else:
        print(f"CONCISE_JSON_NUM_PREDICT already {args.num_predict} (default)", flush=True)
    print(f"Active CONCISE_JSON_NUM_PREDICT = {ai_search.CONCISE_JSON_NUM_PREDICT}", flush=True)
    print(f"OLLAMA_NUM_PREDICT = {ai_search.OLLAMA_NUM_PREDICT}", flush=True)

    ai_search._call_ollama = _instrumented_call_ollama
    ai_search.answer = _marked_answer

    _eval_orig = acceptance_runner.evaluate_acceptance_case

    def _eval_progress(case, *a, **k):
        print(f"[driver] case {case.id} start {datetime.now(timezone.utc).isoformat(timespec='seconds')}", flush=True)
        r = _eval_orig(case, *a, **k)
        print(f"[driver] case {case.id} done answer_ms={getattr(r, 'answer_ms', None)} "
              f"correct={getattr(r, 'answer_correct', None)} error={bool(getattr(r, 'error', None))}", flush=True)
        return r

    acceptance_runner.evaluate_acceptance_case = _eval_progress

    dataset_path = ROOT / "benchmark" / "dataset" / args.dataset
    case_filter = set(args.case) if args.case else None
    run = acceptance_runner.run_acceptance_benchmark(
        environment_name="production",
        dataset_path=dataset_path,
        result_count=10,
        state_gate=True,
        validation=True,
        case_filter=case_filter,
    )
    art_path = acceptance_runner.save_acceptance_run(run)

    cases = [c for c in load_dataset(dataset_path) if c.environment == "production"]
    if case_filter:
        cases = [c for c in cases if c.id in case_filter]

    per_case_calls = segment_calls(cases)
    acc_by_id = {c["id"]: c for c in run.cases}

    summaries = []
    for case in cases:
        calls = per_case_calls[case.id]["calls"]
        summaries.append(summarize_case(case, calls, acc_by_id.get(case.id, {})))

    llm_cases = [s for s in summaries if s["n_calls"] > 0]
    attempted = [s for s in summaries if s["n_structured"] > 0]

    agg = {
        "num_predict": args.num_predict,
        "case_count": len(summaries),
        "llm_case_count": len(llm_cases),
        "no_llm_case_count": len(summaries) - len(llm_cases),
        "mean_answer_ms": _mean([s["answer_ms"] for s in summaries if s.get("answer_ms") is not None]),
        "mean_total_ms": _mean([s["total_ms"] for s in summaries if s.get("total_ms") is not None]),
        "mean_llm_wall_ms": _mean([s["llm_wall_ms"] for s in llm_cases]),
        "mean_eval_duration_ms": _mean([s["eval_duration_ms"] for s in llm_cases]),
        "mean_tokens": _mean([s["tokens_total"] for s in llm_cases]),
        "mean_prompt_tokens": _mean([s["prompt_tokens_total"] for s in llm_cases]),
        "json_valid_rate": (len([s for s in attempted if s["json_valid"]]) / len(attempted)) if attempted else None,
        "json_parse_fail_count": len([s for s in summaries if s["json_parse_fail"]]),
        "fallback_count": len([s for s in summaries if s["fallback_used"]]),
        "fallback_rate": (len([s for s in summaries if s["fallback_used"]]) / len(summaries)) if summaries else None,
        "answer_correct_count": len([s for s in summaries if s.get("answer_correct")]),
        "answer_correct_rate": (len([s for s in summaries if s.get("answer_correct")]) / len(summaries)) if summaries else None,
        "citation_correct_rate": (len([s for s in summaries if s.get("citation_correct")]) / len(summaries)) if summaries else None,
        "critical_error_count": len([s for s in summaries if s.get("critical_error")]),
        "acceptance_verdict": run.verdict,
        "acceptance_aggregate": run.aggregate,
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = RUNS_DIR / f"{stamp}_num_predict_{args.num_predict}{suffix}.json"
    out_path.write_text(
        json.dumps({"aggregate": agg, "per_case": summaries, "acceptance_artifact": str(art_path)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n=== num_predict={args.num_predict} summary ===", flush=True)
    for k, v in agg.items():
        if k in ("acceptance_verdict", "acceptance_aggregate"):
            continue
        print(f"  {k}: {v}", flush=True)
    print(f"\nAcceptance artifact: {art_path}", flush=True)
    print(f"Measurement artifact: {out_path}", flush=True)
    return 0


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


if __name__ == "__main__":
    sys.exit(main())
