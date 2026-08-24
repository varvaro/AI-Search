"""Unit tests for retrieval-only semantic rerank sweep."""
from __future__ import annotations

from types import SimpleNamespace

from benchmark import lhh_semantic_rerank_sweep as sweep


def _case(**kwargs):
    defaults = {
        "id": "c1",
        "category": "DOCUMENT_SEARCH",
        "question": "q",
        "expected_source": ["SOD.pdf"],
        "expected_document": ["fallback.pdf"],
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_gold_source_real_dataset_shape_nds_doc_01():
    case = SimpleNamespace(
        id="nds-doc-01",
        expected_source=["D.1.2.06"],
        expected_document=["D.1.2.06 - schéma vyztužení základové desky"],
    )
    gold = sweep.GoldSource.from_case(case)
    assert gold.evaluable is True
    assert gold.needles == ["D.1.2.06"]
    assert "D.1.2.06" in gold.needles
    assert gold.expected_source == ["D.1.2.06"]
    assert gold.expected_document == ["D.1.2.06 - schéma vyztužení základové desky"]


def test_gold_source_prefers_expected_source():
    gold = sweep.GoldSource.from_case(_case())
    assert gold.evaluable is True
    assert gold.needles == ["SOD.pdf"]
    assert gold.expected_source == ["SOD.pdf"]
    assert gold.expected_document == ["fallback.pdf"]


def test_gold_source_falls_back_to_expected_document():
    gold = sweep.GoldSource.from_case(_case(expected_source=[]))
    assert gold.evaluable is True
    assert gold.needles == ["fallback.pdf"]


def test_gold_source_compat_aliases_still_work():
    case = SimpleNamespace(
        expected_source_contains=["SOD.pdf"],
        expected_documents=["fallback.pdf"],
    )
    gold = sweep.GoldSource.from_case(case)
    assert gold.needles == ["SOD.pdf"]
    assert gold.expected_source == ["SOD.pdf"]
    assert gold.expected_document == ["fallback.pdf"]


def test_gold_source_not_evaluable_without_needles():
    gold = sweep.GoldSource.from_case(
        _case(expected_source=[], expected_document=[]),
    )
    assert gold.evaluable is False
    assert gold.needles == []


def test_case_hits_and_compare_rank():
    assert sweep._case_hits(1) == {"hit_at_1": True, "hit_at_5": True, "hit_at_20": True}
    assert sweep._case_hits(6) == {"hit_at_1": False, "hit_at_5": False, "hit_at_20": True}
    assert sweep._compare_rank(2, 5) == "better"
    assert sweep._compare_rank(8, 3) == "worse"
    assert sweep._compare_rank(None, 4) == "worse"
    assert sweep._compare_rank(4, None) == "better"
    assert sweep._compare_rank(4, 4) == "same"


def test_aggregate_multiplier_results_and_best_pick():
    per_case = [
        {
            "case_id": "a",
            "evaluable": True,
            "expected_source_rank": 1,
            "hit_at_1": True,
            "hit_at_5": True,
            "hit_at_20": True,
        },
        {
            "case_id": "b",
            "evaluable": True,
            "expected_source_rank": 3,
            "hit_at_1": False,
            "hit_at_5": True,
            "hit_at_20": True,
        },
        {
            "case_id": "c",
            "evaluable": False,
            "expected_source_rank": None,
            "hit_at_1": False,
            "hit_at_5": False,
            "hit_at_20": False,
        },
    ]
    baseline_ranks = {"a": 2, "b": None}
    agg = sweep.aggregate_multiplier_results(
        per_case, multiplier=0.0, baseline_ranks=baseline_ranks,
    )
    assert agg["evaluable_cases"] == 2
    assert agg["not_evaluable_cases"] == 1
    assert agg["hit_at_1"] == 0.5
    assert agg["hit_at_5"] == 1.0
    assert agg["miss_count"] == 0
    assert agg["better_vs_baseline_2"] == 2
    assert agg["worse_vs_baseline_2"] == 0

    summary = [
        {"semantic_rerank_multiplier": 2.0, "evaluable_cases": 2,
         "hit_at_5": 0.5, "hit_at_20": 0.5, "mrr": 0.4, "worse_vs_baseline_2": 0},
        {"semantic_rerank_multiplier": 0.0, "evaluable_cases": 2,
         "hit_at_5": 1.0, "hit_at_20": 1.0, "mrr": 0.7, "worse_vs_baseline_2": 0},
    ]
    assert sweep.pick_best_multiplier(summary) == 0.0


def test_format_summary_table_contains_header():
    summary = [{
        "semantic_rerank_multiplier": 2.0,
        "evaluable_cases": 1,
        "hit_at_1": 1.0,
        "hit_at_5": 1.0,
        "hit_at_20": 1.0,
        "mrr": 1.0,
        "median_expected_source_rank": 1,
        "better_vs_baseline_2": 0,
        "worse_vs_baseline_2": 0,
        "miss_count": 0,
    }]
    table = sweep.format_summary_table(summary)
    assert "multiplier | evaluable | HIT@1" in table
    assert "2.0" in table
