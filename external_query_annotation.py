"""PR9.9.3 — annotation-only external concept query interpretation.

Derives bounded lexical surfaces from a query, resolves them against an
explicit PR9.9.1 sidecar via PR9.9.2, and returns serializable diagnostics.

Does NOT rewrite queries, expand QE/FTS, admit candidates, rank, navigate,
build evidence, or write any database. Hierarchy is never traversed.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from external_concept_resolver import (
    ExternalConceptMatch,
    ResolverError,
    resolve_external_concepts,
)
from external_construction_vocab import normalize_external_lookup_key

# Unicode letter/digit runs only — no stemming, no Czech morphology.
_LEXICAL_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class QueryExternalConceptAnnotation:
    query_surface: str
    lookup_key: str
    match: ExternalConceptMatch

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "query_surface": self.query_surface,
            "lookup_key": self.lookup_key,
        }
        payload.update(self.match.as_dict())
        return payload


def derive_query_surfaces(query: str) -> tuple[str, ...]:
    """Bounded lexical surfaces for exact lookup-key resolution.

    - individual unicode word tokens from the query
    - the whole stripped query when its lookup key is a single lexical surface
      (no spaces after normalization)

    Deduplicates by lookup_key. No n-gram engine, no stemming.
    """
    ordered: list[str] = []
    seen_keys: set[str] = set()

    def _add(surface: str) -> None:
        text = (surface or "").strip()
        if not text:
            return
        key = normalize_external_lookup_key(text)
        if not key or key in seen_keys:
            return
        seen_keys.add(key)
        ordered.append(text)

    raw = (query or "").strip()
    if not raw:
        return ()
    for token in _LEXICAL_TOKEN.findall(raw):
        _add(token)
    whole_key = normalize_external_lookup_key(raw)
    if whole_key and " " not in whole_key:
        _add(raw)
    return tuple(ordered)


def annotate_query_external_concepts(
    query: str,
    db_path: str | Path | None,
    *,
    limit_per_surface: int = 10,
) -> dict[str, Any]:
    """Resolve exact external concepts for diagnostic annotation only.

    Controlled path/schema/resolver errors become status=\"error\" and never
    raise to the search caller. Programming bugs are not swallowed.
    """
    if db_path is None or not str(db_path).strip():
        return {"status": "no_db", "annotations": []}

    path = Path(str(db_path).strip())
    surfaces = derive_query_surfaces(query)
    annotations: list[QueryExternalConceptAnnotation] = []
    seen_concepts: set[tuple[str, str, str]] = set()  # source, version, uri

    try:
        for surface in surfaces:
            matches = resolve_external_concepts(
                path, surface, limit=limit_per_surface
            )
            lookup_key = normalize_external_lookup_key(surface)
            for match in matches:
                concept_key = (match.source, match.version, match.uri)
                if concept_key in seen_concepts:
                    continue
                seen_concepts.add(concept_key)
                annotations.append(
                    QueryExternalConceptAnnotation(
                        query_surface=surface,
                        lookup_key=lookup_key,
                        match=match,
                    )
                )
    except ResolverError as exc:
        return {
            "status": "error",
            "error": str(exc),
            "annotations": [],
        }

    annotations.sort(
        key=lambda item: (
            0 if item.match.match_kind == "preferred_label" else 1,
            item.match.source,
            item.match.version,
            item.match.code or "",
            item.match.uri,
            item.query_surface,
        )
    )
    return {
        "status": "ok",
        "annotations": [item.as_dict() for item in annotations],
    }
