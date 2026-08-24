"""Unit tests for LHH num_predict probe retrieval_debug + A/B shape."""
from __future__ import annotations

from types import SimpleNamespace

from benchmark import lhh_num_predict_probe as probe


class _FakeSearchTrace:
    def __init__(self, rrf):
        self.rrf_candidates = rrf


class _FakePipelineTrace:
    def __init__(self, *, rrf, fusion, reranked, final_results=None):
        self.search_trace = _FakeSearchTrace(rrf)
        self.fusion_candidates = fusion
        self.reranked = reranked
        self.final_results = final_results or []


def test_build_retrieval_debug_shapes_rrf_and_rerank():
    fake = _FakePipelineTrace(
        rrf=[{
            "chunk_id": "c1", "document_id": 42, "score": 0.033,
            "bm25_rank": 1, "vector_rank": 0, "rank": 0,
        }],
        fusion=[{
            "chunk_id": "c1", "document": "SOD.pdf", "path": "/SOD.pdf",
            "rrf_score": 0.033, "bm25_rank": 1, "vector_rank": 0, "rank": 0,
        }],
        reranked=[{
            "chunk_id": "c1", "document": "SOD.pdf", "path": "/SOD.pdf", "score": 0.07,
        }],
    )
    debug = probe._build_retrieval_debug(fake, top_k=5)
    assert debug == {
        "top_rrf": [{
            "chunk_id": "c1",
            "document_id": 42,
            "document": "SOD.pdf",
            "path": "/SOD.pdf",
            "score": 0.033,
            "bm25_rank": 1,
            "vector_rank": 0,
        }],
        "top_rerank": [{
            "chunk_id": "c1",
            "document": "SOD.pdf",
            "path": "/SOD.pdf",
            "score": 0.07,
        }],
    }


def test_build_retrieval_debug_none_without_trace():
    assert probe._build_retrieval_debug(None) is None


def test_retrieval_ab_record_shape_and_hits():
    case = SimpleNamespace(
        expected_source_contains=["SOD.pdf"],
        expected_documents=["other.pdf"],
    )
    reranked = [
        {"chunk_id": "c0", "document": "noise.pdf", "path": "/noise.pdf", "score": 0.9},
        {"chunk_id": "c1", "document": "SOD.pdf", "path": "/SOD.pdf", "score": 0.8},
    ]
    fake = _FakePipelineTrace(
        rrf=[{
            "chunk_id": "c1", "document_id": 7, "score": 0.02,
            "bm25_rank": 0, "vector_rank": 1, "rank": 0,
        }],
        fusion=[{
            "chunk_id": "c1", "document": "SOD.pdf", "path": "/SOD.pdf",
            "rrf_score": 0.02, "bm25_rank": 0, "vector_rank": 1, "rank": 0,
        }],
        reranked=reranked,
        final_results=[
            {"document": "noise.pdf", "path": "/noise.pdf", "score": 0.9, "chunk_id": "c0"},
            {"document": "SOD.pdf", "path": "/SOD.pdf", "score": 0.8, "chunk_id": "c1"},
        ],
    )
    record = probe.build_retrieval_ab_record(
        variant_name="A",
        multiplier=2.0,
        trace=fake,
        case=case,
        retrieval_ms=12.5,
    )
    assert record["variant_name"] == "A"
    assert record["semantic_rerank_multiplier"] == 2.0
    assert isinstance(record["top_rrf"], list) and record["top_rrf"]
    assert isinstance(record["top_rerank"], list) and len(record["top_rerank"]) == 2
    assert isinstance(record["final_results"], list)
    assert record["final_results"][0]["rank"] == 1
    assert set(record["final_results"][0]) >= {"rank", "document", "path", "score", "chunk_id"}
    assert record["hit_at_5"] is True
    assert record["hit_at_20"] is True
    assert record["expected_source_rank"] == 2
    assert record["expected_source_needles"] == ["SOD.pdf"]
    assert record["retrieval_ms"] == 12.5


def test_retrieval_ab_hit_false_when_source_missing():
    case = SimpleNamespace(
        expected_source_contains=["MISSING.pdf"],
        expected_documents=[],
    )
    fake = _FakePipelineTrace(
        rrf=[],
        fusion=[],
        reranked=[{"chunk_id": "c1", "document": "SOD.pdf", "path": "/SOD.pdf", "score": 0.1}],
        final_results=[{"document": "SOD.pdf", "path": "/SOD.pdf", "score": 0.1}],
    )
    record = probe.build_retrieval_ab_record(
        variant_name="B",
        multiplier=0.0,
        trace=fake,
        case=case,
        retrieval_ms=1.0,
    )
    assert record["variant_name"] == "B"
    assert record["semantic_rerank_multiplier"] == 0.0
    assert record["hit_at_5"] is False
    assert record["hit_at_20"] is False
    assert record["expected_source_rank"] is None


def test_retrieval_ab_variants_constants():
    assert probe.RETRIEVAL_AB_VARIANTS == (("A", 2.0), ("B", 0.0))
