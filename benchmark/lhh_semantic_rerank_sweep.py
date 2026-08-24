#!/usr/bin/env python3
"""Retrieval-only sweep of SEMANTIC_RERANK_MULTIPLIER (diagnostic).

Compares Phase-3 semantic rerank weight without Ollama / answer generation.
Only monkeypatches ai_search.SEMANTIC_RERANK_MULTIPLIER at runtime; ai_search.py
is never edited. Uses production index + acceptance_nds_smichov.jsonl.

Usage:
  python benchmark/lhh_semantic_rerank_sweep.py
  python benchmark/lhh_semantic_rerank_sweep.py --limit 3 --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_search  # noqa: E402
import benchmark.acceptance_metrics as metrics  # noqa: E402
from benchmark.dataset.schema import load_dataset  # noqa: E402
from benchmark.environment import get_environment  # noqa: E402
from benchmark.lhh_num_predict_probe import (  # noqa: E402
    RETRIEVAL_DEBUG_TOP_K,
    _build_retrieval_debug,
    _snapshot_final_results,
)
from benchmark.pipeline_trace import run_pipeline_trace  # noqa: E402

DEFAULT_DATASET = ROOT / "benchmark/dataset/acceptance_nds_smichov.jsonl"
DEFAULT_OUT = ROOT / "benchmark/runs/lhh_semantic_rerank_sweep.json"
MULTIPLIERS = (0.0, 0.25, 0.5, 1.0, 2.0)
BASELINE_MULTIPLIER = 2.0
FINAL_TOP_K = 20
CANDIDATE_STRATEGY = "legacy"


def _coalesce_str_list(case, *field_names: str) -> list[str]:
    """Read the first non-empty list field from a case object or dict."""
    for name in field_names:
        if isinstance(case, dict):
            value = case.get(name)
        else:
            value = getattr(case, name, None)
        if value:
            return list(value)
    return []


@dataclass
class GoldSource:
    expected_source: list[str]
    expected_document: list[str]
    needles: list[str]
    evaluable: bool

    @classmethod
    def from_case(cls, case) -> "GoldSource":
        expected_source = _coalesce_str_list(
            case,
            "expected_source",
            "expected_source_contains",
        )
        expected_document = _coalesce_str_list(
            case,
            "expected_document",
            "expected_documents",
        )
        needles = expected_source or expected_document
        return cls(
            expected_source=expected_source,
            expected_document=expected_document,
            needles=needles,
            evaluable=bool(needles),
        )


def _case_rank(case_rows: list[dict], needles: list[str]) -> int | None:
    found, rank = metrics.document_hit(needles, case_rows)
    return rank if found else None


def _case_hits(rank: int | None) -> dict:
    return {
        "hit_at_1": rank is not None and rank <= 1,
        "hit_at_5": rank is not None and rank <= 5,
        "hit_at_20": rank is not None and rank <= 20,
    }


def _compare_rank(candidate: int | None, baseline: int | None) -> str:
    """Per-case verdict vs baseline 2.0: better | worse | same."""
    if candidate == baseline:
        return "same"
    if candidate is None and baseline is not None:
        return "worse"
    if candidate is not None and baseline is None:
        return "better"
    if candidate is not None and baseline is not None:
        if candidate < baseline:
            return "better"
        if candidate > baseline:
            return "worse"
    return "same"


@contextmanager
def _semantic_multiplier(value: float):
    previous = ai_search.SEMANTIC_RERANK_MULTIPLIER
    ai_search.SEMANTIC_RERANK_MULTIPLIER = value
    try:
        yield
    finally:
        ai_search.SEMANTIC_RERANK_MULTIPLIER = previous


def run_retrieval(case, env, *, multiplier: float, dry_run: bool) -> dict:
    """One retrieval-only trace for a case at the given multiplier."""
    if dry_run:
        return {
            "semantic_rerank_multiplier": multiplier,
            "retrieval_ms": 0.0,
            "expected_source_rank": None,
            "hit_at_1": False,
            "hit_at_5": False,
            "hit_at_20": False,
            "top_rrf": [],
            "top_rerank": [],
            "final_results_top20": [],
            "final_results_count": 0,
        }

    t0 = time.perf_counter()
    with _semantic_multiplier(multiplier):
        trace = run_pipeline_trace(
            case.question,
            env,
            result_count=FINAL_TOP_K,
            include_answer=False,
            candidate_strategy=CANDIDATE_STRATEGY,
        )
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 3)
    debug = _build_retrieval_debug(trace) or {"top_rrf": [], "top_rerank": []}
    final_results = list(getattr(trace, "final_results", None) or [])
    gold = GoldSource.from_case(case)
    rank = _case_rank(final_results, gold.needles) if gold.evaluable else None
    hits = _case_hits(rank)
    return {
        "semantic_rerank_multiplier": multiplier,
        "retrieval_ms": retrieval_ms,
        "expected_source_rank": rank,
        **hits,
        "top_rrf": debug["top_rrf"],
        "top_rerank": debug["top_rerank"],
        "final_results_top20": _snapshot_final_results(final_results, top_k=FINAL_TOP_K),
        "final_results_count": len(final_results),
    }


def aggregate_multiplier_results(
    per_case_rows: list[dict],
    *,
    multiplier: float,
    baseline_ranks: dict[str, int | None],
) -> dict:
    evaluable = [row for row in per_case_rows if row.get("evaluable")]
    ranks = [row["expected_source_rank"] for row in evaluable]
    found_ranks = [r for r in ranks if r is not None]
    misses = sum(1 for r in ranks if r is None)
    reciprocal_ranks = [1.0 / r for r in found_ranks]

    better = worse = same = 0
    if multiplier == BASELINE_MULTIPLIER:
        same = len(evaluable)
    else:
        for row in evaluable:
            case_id = row["case_id"]
            verdict = _compare_rank(
                row.get("expected_source_rank"),
                baseline_ranks.get(case_id),
            )
            if verdict == "better":
                better += 1
            elif verdict == "worse":
                worse += 1
            else:
                same += 1

    n = len(evaluable)
    return {
        "semantic_rerank_multiplier": multiplier,
        "evaluable_cases": n,
        "not_evaluable_cases": len(per_case_rows) - n,
        "hit_at_1": (sum(1 for row in evaluable if row.get("hit_at_1")) / n) if n else None,
        "hit_at_5": (sum(1 for row in evaluable if row.get("hit_at_5")) / n) if n else None,
        "hit_at_20": (sum(1 for row in evaluable if row.get("hit_at_20")) / n) if n else None,
        "mrr": (sum(reciprocal_ranks) / n) if n else None,
        "median_expected_source_rank": statistics.median(found_ranks) if found_ranks else None,
        "mean_expected_source_rank_found": (
            statistics.mean(found_ranks) if found_ranks else None
        ),
        "miss_count": misses,
        "better_vs_baseline_2": better,
        "worse_vs_baseline_2": worse,
        "same_vs_baseline_2": same,
    }


def pick_best_multiplier(summary_rows: list[dict]) -> float | None:
    """Best multiplier: HIT@5, HIT@20, MRR, then fewest regressions vs 2.0."""
    candidates = [
        row for row in summary_rows
        if row.get("evaluable_cases", 0) > 0
    ]
    if not candidates:
        return None

    def sort_key(row: dict):
        hit5 = row.get("hit_at_5")
        hit20 = row.get("hit_at_20")
        mrr = row.get("mrr")
        worse = row.get("worse_vs_baseline_2")
        return (
            hit5 if hit5 is not None else -1.0,
            hit20 if hit20 is not None else -1.0,
            mrr if mrr is not None else -1.0,
            -(worse if worse is not None else 10**9),
        )

    return max(candidates, key=sort_key)["semantic_rerank_multiplier"]


def format_summary_table(summary_rows: list[dict]) -> str:
    header = (
        "multiplier | evaluable | HIT@1 | HIT@5 | HIT@20 | MRR | median_rank | "
        "better_vs_2 | worse_vs_2 | miss"
    )
    lines = [header, "-" * len(header)]
    for row in summary_rows:
        def pct(v):
            return "n/a" if v is None else f"{v * 100:.1f}%"

        def num(v):
            return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

        lines.append(
            f"{row['semantic_rerank_multiplier']:>8} | "
            f"{row['evaluable_cases']:>9} | "
            f"{pct(row.get('hit_at_1')):>5} | "
            f"{pct(row.get('hit_at_5')):>5} | "
            f"{pct(row.get('hit_at_20')):>6} | "
            f"{num(row.get('mrr')):>3} | "
            f"{num(row.get('median_expected_source_rank')):>11} | "
            f"{row.get('better_vs_baseline_2', 0):>11} | "
            f"{row.get('worse_vs_baseline_2', 0):>10} | "
            f"{row.get('miss_count', 0):>4}"
        )
    return "\n".join(lines)


def run_sweep(
    *,
    dataset_path: Path,
    out_path: Path,
    case_filter: set[str] | None,
    limit: int,
    dry_run: bool,
) -> dict:
    cases = load_dataset(dataset_path)
    if case_filter:
        cases = [c for c in cases if c.id in case_filter]
    elif limit:
        cases = cases[:limit]

    env = get_environment("production") if not dry_run else None

    case_records: list[dict] = []
    by_multiplier: dict[float, list[dict]] = {m: [] for m in MULTIPLIERS}

    for case in cases:
        gold = GoldSource.from_case(case)
        case_base = {
            "case_id": case.id,
            "category": case.category,
            "query": case.question,
            "expected_source": gold.expected_source,
            "expected_document": gold.expected_document,
            "evaluable": gold.evaluable,
            "evaluation_status": "EVALUABLE" if gold.evaluable else "NOT_EVALUABLE",
        }
        variants: dict[str, dict] = {}
        for multiplier in MULTIPLIERS:
            rec = run_retrieval(case, env, multiplier=multiplier, dry_run=dry_run)
            row = {**case_base, **rec}
            variants[str(multiplier)] = {
                "expected_source_rank": rec["expected_source_rank"],
                "hit_at_1": rec["hit_at_1"],
                "hit_at_5": rec["hit_at_5"],
                "hit_at_20": rec["hit_at_20"],
                "top_rrf": rec["top_rrf"],
                "top_rerank": rec["top_rerank"],
                "final_results_top20": rec["final_results_top20"],
                "retrieval_ms": rec["retrieval_ms"],
            }
            by_multiplier[multiplier].append(row)

        case_records.append({**case_base, "variants": variants})

    baseline_ranks = {
        row["case_id"]: row.get("expected_source_rank")
        for row in by_multiplier[BASELINE_MULTIPLIER]
        if row.get("evaluable")
    }

    summary = [
        aggregate_multiplier_results(rows, multiplier=m, baseline_ranks=baseline_ranks)
        for m, rows in by_multiplier.items()
    ]
    best = pick_best_multiplier(summary)

    artifact = {
        "metadata": {
            "tool": "benchmark/lhh_semantic_rerank_sweep.py",
            "mode": "dry_run" if dry_run else "live",
            "dataset": str(dataset_path),
            "dataset_cases_run": len(cases),
            "multipliers": list(MULTIPLIERS),
            "baseline_multiplier": BASELINE_MULTIPLIER,
            "candidate_strategy": CANDIDATE_STRATEGY,
            "final_top_k": FINAL_TOP_K,
            "retrieval_debug_top_k": RETRIEVAL_DEBUG_TOP_K,
            "production_semantic_rerank_multiplier": ai_search.SEMANTIC_RERANK_MULTIPLIER,
            "source_md5": {
                "ai_search.py": hashlib.md5((ROOT / "ai_search.py").read_bytes()).hexdigest(),
            },
            "started_epoch": time.time(),
        },
        "summary": summary,
        "best_multiplier": best,
        "cases": case_records,
    }
    artifact["metadata"]["finished_epoch"] = time.time()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--case", action="append")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="shape/aggregate only; zero retrieval against production index",
    )
    args = parser.parse_args()

    case_filter = set(args.case) if args.case else None
    artifact = run_sweep(
        dataset_path=Path(args.dataset),
        out_path=Path(args.out),
        case_filter=case_filter,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    table = format_summary_table(artifact["summary"])
    print(table)
    print()
    print(f"best_multiplier (HIT@5 > HIT@20 > MRR > fewest regressions vs 2.0): {artifact['best_multiplier']}")
    print(f"artifact written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
