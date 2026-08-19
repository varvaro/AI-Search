"""PR9.9.5 — curated external-concept diagnostics / explainability only.

Looks up human-approved local↔external mappings for lexical surfaces in a
query and returns serializable audit metadata.

Does NOT rewrite queries, expand QE/FTS, admit candidates, rank, navigate,
build evidence, or write any database. Does NOT call the external resolver
and does NOT infer mappings from aliases/hierarchy/fuzzy match.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import construction_knowledge as ck
from external_concept_mapping import (
    LocalExternalMapping,
    get_external_mappings_for_local_normalized_text,
)
from external_construction_vocab import VocabError

# Same token boundary as PR9.9.3 annotation — unicode letter/digit runs only.
_LEXICAL_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class CuratedMappingDiagnostic:
    query_surface: str
    mapping: LocalExternalMapping

    def as_dict(self) -> dict[str, Any]:
        payload = {"query_surface": self.query_surface}
        payload.update(self.mapping.as_dict())
        return payload


def derive_local_query_surfaces(query: str) -> tuple[str, ...]:
    """Lexical surfaces for exact local-term mapping lookup.

    Deduplicates by construction_knowledge.normalize_construction_term
    (diacritics preserved). No stemming, no accent folding, no n-grams.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(surface: str) -> None:
        text = (surface or "").strip()
        if not text:
            return
        key = ck.normalize_construction_term(text)
        if not key or key in seen:
            return
        seen.add(key)
        ordered.append(text)

    raw = (query or "").strip()
    if not raw:
        return ()
    for token in _LEXICAL_TOKEN.findall(raw):
        _add(token)
    whole = ck.normalize_construction_term(raw)
    if whole and " " not in whole:
        _add(raw)
    return tuple(ordered)


def diagnose_curated_external_mappings(
    query: str,
    db_path: str | Path | None,
) -> dict[str, Any]:
    """Return curated mapping diagnostics for exact local surfaces in `query`.

    Missing DB / missing mapping table / unknown terms → empty mappings.
    Controlled vocab open failures → status=\"error\". Never raises to search.
    """
    if db_path is None or not str(db_path).strip():
        return {"status": "no_db", "mappings": []}

    path = Path(str(db_path).strip())
    if not path.is_file():
        return {
            "status": "error",
            "error": f"vocabulary database does not exist: {path}",
            "mappings": [],
        }

    diagnostics: list[CuratedMappingDiagnostic] = []
    seen: set[tuple[str, str, str, str]] = set()

    try:
        for surface in derive_local_query_surfaces(query):
            rows = get_external_mappings_for_local_normalized_text(
                path, local_text=surface
            )
            for row in rows:
                key = (
                    row.local_category,
                    row.local_normalized_text,
                    row.external_uri,
                    row.mapping_type,
                )
                if key in seen:
                    continue
                seen.add(key)
                diagnostics.append(
                    CuratedMappingDiagnostic(query_surface=surface, mapping=row)
                )
    except (VocabError, OSError) as exc:
        return {"status": "error", "error": str(exc), "mappings": []}

    diagnostics.sort(
        key=lambda item: (
            item.mapping.local_category,
            item.mapping.local_normalized_text,
            item.mapping.mapping_type,
            item.mapping.external_code or "",
            item.mapping.external_uri,
        )
    )
    return {
        "status": "ok",
        "mappings": [item.as_dict() for item in diagnostics],
    }
