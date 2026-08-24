"""Tests for configurable Phase-3 SEMANTIC_RERANK_MULTIPLIER."""
from __future__ import annotations

import importlib

import ai_search
import ai_search_config


def test_default_multiplier_is_zero():
    assert ai_search_config.SEMANTIC_RERANK_MULTIPLIER == 0.0
    assert ai_search.SEMANTIC_RERANK_MULTIPLIER == 0.0


def test_env_override_to_two_point_zero(monkeypatch):
    monkeypatch.setenv("AI_SEARCH_SEMANTIC_RERANK_MULTIPLIER", "2.0")
    reloaded_config = importlib.reload(ai_search_config)
    reloaded_search = importlib.reload(ai_search)
    try:
        assert reloaded_config.SEMANTIC_RERANK_MULTIPLIER == 2.0
        assert reloaded_search.SEMANTIC_RERANK_MULTIPLIER == 2.0
    finally:
        monkeypatch.delenv("AI_SEARCH_SEMANTIC_RERANK_MULTIPLIER", raising=False)
        importlib.reload(ai_search_config)
        importlib.reload(ai_search)


def test_phase3_multiplier_changes_search_order(indexed_backend, monkeypatch):
    """Non-zero multiplier must still run Phase-3 fusion and can change ranking."""
    state, embeddings = indexed_backend
    db_path = state / "index.sqlite3"
    lance_path = state / "lance"
    query = "Jaké doklady musí dodat zhotovitel po betonáži?"

    monkeypatch.setattr(ai_search, "SEMANTIC_RERANK_MULTIPLIER", 0.0)
    zero_results = ai_search.search(
        query, db_path, lance_path, embeddings, limit=10,
    )
    monkeypatch.setattr(ai_search, "SEMANTIC_RERANK_MULTIPLIER", 2.0)
    legacy_results = ai_search.search(
        query, db_path, lance_path, embeddings, limit=10,
    )

    assert zero_results
    assert legacy_results
    zero_scores = [row["score"] for row in zero_results]
    legacy_scores = [row["score"] for row in legacy_results]
    assert zero_scores != legacy_scores


def test_multiplier_monkeypatch_does_not_leak(indexed_backend):
    original = ai_search.SEMANTIC_RERANK_MULTIPLIER
    state, embeddings = indexed_backend
    try:
        ai_search.SEMANTIC_RERANK_MULTIPLIER = 2.0
        ai_search.search(
            "Pentaflex",
            state / "index.sqlite3",
            state / "lance",
            embeddings,
            limit=5,
        )
    finally:
        ai_search.SEMANTIC_RERANK_MULTIPLIER = original
    assert ai_search.SEMANTIC_RERANK_MULTIPLIER == 0.0


# Reuse the lightweight fake-index fixture from test_search_relevance.
pytest_plugins = ["tests.test_search_relevance"]
