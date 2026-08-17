"""PR9.7.7 — DRAWING_LOOKUP post-retrieval ranking bonus.

Additive Phase-3 score when the query is a drawing *lookup* (find the sheet),
not a process/approval question that merely mentions a výkres.

Does NOT:
  * change FTS / Lance / embeddings / query expansion / retrieval pools
  * read chunk heading, quote, or body
  * penalize MINUTES/KD (lookup only boosts drawings; questions are a no-op)
  * hardcode projects, drawing numbers, or sheet filenames

`fold()` is local, matching this repo's per-module normalization convention.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import document_class_affinity as dca

# Same order of magnitude as FILENAME_MATCH_BONUS (0.03) / dual-channel RRF.
DRAWING_CLASS_BONUS = 0.04
FILENAME_TOKEN_BONUS = 0.02

# Lookup cue + sheet noun. Declension-tolerant stems; both must fire.
_LOOKUP_WORD = re.compile(
    r"(?<![a-z0-9])(?:najdi|najit|najdete|vyhled\w*|ukaz\w*|zobraz\w*)(?![a-z0-9])"
)
_SHEET_NOUN = re.compile(r"vykres|pudorys|(?<![a-z0-9])tvar|detail|schem")

_FILENAME_TOKEN_NAMES = ("tvar", "pudorys", "rez", "detail")


def fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", (text or "").casefold())
        if not unicodedata.combining(c)
    )


def is_drawing_lookup_intent(query: str) -> bool:
    """True only for find-the-sheet queries, not 'how was the drawing approved'."""
    blob = fold(query)
    if not blob:
        return False
    return bool(_LOOKUP_WORD.search(blob) and _SHEET_NOUN.search(blob))


def _filename_token_hits(name: str) -> tuple[str, ...]:
    blob = fold(name or "")
    hits: list[str] = []
    for token in _FILENAME_TOKEN_NAMES:
        if re.search(rf"(?<![a-z0-9]){token}(?![a-z0-9])", blob):
            hits.append(token)
    return tuple(hits)


@dataclass(frozen=True)
class DrawingIntentDetail:
    lookup: bool
    document_class: str
    filename_tokens: tuple[str, ...]
    bonus: float
    reason: str

    def as_trace_dict(self) -> dict:
        return {
            "lookup": self.lookup,
            "document_class": self.document_class,
            "filename_tokens": list(self.filename_tokens),
            "bonus": self.bonus,
            "reason": self.reason,
        }


def compute_drawing_intent_bonus(
    query: str, document_name: str, document_path: str = "",
) -> DrawingIntentDetail:
    """Additive Phase-3 bonus. Pure; name/path only (class from filename/path)."""
    dclass = dca.classify_document(document_name, document_path)
    tokens = _filename_token_hits(document_name)
    if not is_drawing_lookup_intent(query):
        return DrawingIntentDetail(
            lookup=False,
            document_class=dclass.value,
            filename_tokens=tokens,
            bonus=0.0,
            reason="not_drawing_lookup",
        )
    bonus = 0.0
    reasons: list[str] = []
    if dclass is dca.DocumentClass.DRAWING:
        bonus += DRAWING_CLASS_BONUS
        reasons.append("drawing_class")
    if tokens:
        bonus += FILENAME_TOKEN_BONUS
        reasons.append("filename_tokens")
    return DrawingIntentDetail(
        lookup=True,
        document_class=dclass.value,
        filename_tokens=tokens,
        bonus=bonus,
        reason="+".join(reasons) if reasons else "lookup_no_signal",
    )
