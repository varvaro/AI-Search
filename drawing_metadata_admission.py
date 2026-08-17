"""PR9.8.6 — drawing-lookup admission from live document metadata (flag-gated).

WHY THIS EXISTS. "najdi výkres monolitu 3.PP" cannot find
D.1.2.02_-_Tvar_stropu_3.PP.pdf, and no ranking layer can fix that: measured on
the production index the sheet's best chunk sits at BM25 rank 1084 while
RETRIEVAL_POOL_SIZE admits 100, and it is absent from the vector pool too. Every
existing drawing signal - class affinity, the DRAWING_LOOKUP bonus, metadata
rerank, local evidence, family revision - runs in Phase 3, i.e. only on
documents that already got in. This is a Phase-1 admission gap.

Why the body index cannot close it: a drawing PDF's text layer is OCR noise
(the target's chunks read "<", "Ma", "= U pts Y ="), while the KD minutes that
discuss the drawing contain "monolit" 60x and "tvar" 24x. Any broader body OR
term therefore ranks the *discussion* above the *sheet*. So this channel never
looks at chunk text: it matches documents.name and documents.relative_path,
which is the only place a drawing states what it is.

WHAT IT IS. A third retrieval channel, parallel to BM25 and vector and fused by
the same rank-based RRF, that is allowed to put a document into the candidate
pool. It is append-only: it adds ids and never removes, reorders or re-scores an
existing candidate directly. One indirect effect is unavoidable and shared with
every existing append-only channel (auxiliary term coverage, revision recall,
the family BM25 floor): the cosine rerank fuses by RANK, so a new candidate that
outranks an existing one by similarity shifts that one's semantic contribution.
Measured, this moves surviving scores by <= 0.0012, i.e. it can reorder near-ties
but decides nothing on its own.

Filename metadata may ADMIT, never PROVE. The candidate points at a real
indexed chunk and carries no synthetic text, and because it is not an FTS hit it
earns no lexical exemption in Phase 3 - the final evidence and quote still come
from indexed chunk content.

BOUNDED ON PURPOSE:
  * drawing-lookup intent only, via drawing_intent_ranking.is_drawing_lookup_intent
    (the same helper that gates the DRAWING_LOOKUP bonus), so "jak probíhalo
    schválení výkresu" - a process question about a drawing - admits nothing,
  * DRAWING class only (see _CLASS_GUARD_NOTE),
  * one candidate per document, at most MAX_ADMITTED_DOCUMENTS documents,
  * no new vocabulary: the match terms are the query's own words plus whatever
    the EXISTING bounded query_expansion already emits for it.

It reads no knowledge table. Identity knowledge is not maintained by an ordinary
sync (CONSTRUCTION_KNOWLEDGE_ENABLED is False), so a search path reading it
would go stale on newly indexed documents; documents.name / relative_path are
kept current by every sync.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import construction_metadata_signals
import document_class_affinity
import drawing_intent_ranking
import metadata_rerank
import query_expansion

# How many documents one query may admit. The corpus measurement behind it:
# "najdi výkres monolitu 3.PP" matches 27 documents (every 3.PP shape and
# reinforcement sheet - all legitimately monolithic-structure drawings for that
# floor), and the acceptance target ranks 7th of them. 20 keeps the whole
# closely-matching front of that list, including near-duplicate revisions of the
# same sheet code, while still bounding how much one channel may append to a
# pool that RERANK_POOL_SIZE caps at 80.
MAX_ADMITTED_DOCUMENTS = 20

# Same floor as metadata_rerank's content tokens: shorter runs are prepositions
# and single-letter discipline prefixes, not subjects.
MIN_TERM_LENGTH = metadata_rerank.MIN_CONTENT_TOKEN_LEN

# Letter runs, NOT \w+. Measured reason: metadata_rerank tokenizes with \w+, in
# which "_" is a word character, so "D.1.2.02_-_Tvar_stropu_3.PP.pdf" yields the
# single token "_tvar_stropu_3" and the words "tvar" and "stropu" are invisible.
# Underscore-joined filenames are common enough in this corpus that a channel
# built on \w+ would miss precisely the documents this PR exists to admit.
_LETTER_RUN = re.compile(r"[a-z]+")

# The noun "výkres" is the lookup cue itself (see is_drawing_lookup_intent), so
# inside a drawing lookup it separates nothing: measured, matching it alone
# admits situational site plans and a contract annex whose title happens to say
# "vč. výkres přílohy". Every other sheet word (půdorys, řez, detail, tvar,
# schéma) names which sheet and is kept.
_LOOKUP_CUE_WORDS = frozenset({
    "vykres", "vykresu", "vykresy", "vykresem", "vykresech", "vykresu",
})

# Why DRAWING-only. Measured on the production index, the non-DRAWING documents
# these rules match are not drawings: "najdi výkres retenční nádrže" matches two
# water-permit decisions and "Odkalovací nádrže.pdf"; "najdi výkres výztuže
# pilot" matches 58 UNKNOWN and 35 CONTRACT documents (a technical procedure, a
# rebar quantity spreadsheet, change-order budgets) because the expansion for
# "výztuž" legitimately emits handover vocabulary. Admitting those on filename
# alone is the false positive this guard exists to prevent. PR9.8.4 already
# reclassified the 93 genuine sheets the metadata classifier used to leave
# UNKNOWN, so the recall this costs was measured and is not the drawings.
_CLASS_GUARD_NOTE = "DRAWING only"

# ONE statement for all admitted documents, not a correlated per-document
# subquery. Measured on the production index: chunks has no index on
# document_id (only the id primary key), so any document_id filter is a full
# scan of 161066 rows - 40 ms once, but 1076 ms when the planner repeats it per
# document. Selecting the length rather than the text keeps the result set small.
_REPRESENTATIVE_CHUNK_SQL = """
SELECT document_id, id, ordinal, length(text)
FROM chunks
WHERE document_id IN ({placeholders})
"""


@dataclass(frozen=True)
class MetadataCandidate:
    """One admitted document, already reduced to a single real chunk."""

    rank: int
    chunk_id: str
    document_id: int
    document_name: str
    document_class: str
    matched_terms: tuple[str, ...]
    leading_term: str
    floor_in_name: bool

    def as_trace_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document": self.document_name,
            "document_class": self.document_class,
            "matched_terms": list(self.matched_terms),
            "leading_term": self.leading_term,
            "floor_in_name": self.floor_in_name,
        }


@dataclass(frozen=True)
class MetadataAdmissionResult:
    activated: bool
    reason: str
    candidates: tuple[MetadataCandidate, ...] = ()
    terms: tuple[str, ...] = ()
    floors: tuple[str, ...] = ()
    documents_matched: int = 0

    @property
    def added_ids(self) -> tuple[str, ...]:
        return tuple(c.chunk_id for c in self.candidates)

    def as_trace_dict(self) -> dict:
        return {
            "activated": self.activated,
            "reason": self.reason,
            "terms": list(self.terms),
            "floors": list(self.floors),
            "documents_matched": self.documents_matched,
            "added_ids": list(self.added_ids),
            "added_count": len(self.candidates),
            "candidates": [c.as_trace_dict() for c in self.candidates],
        }


def _fold(text: str) -> str:
    return metadata_rerank.fold(text)


def _letter_words(text: str) -> list[str]:
    return [w for w in _LETTER_RUN.findall(_fold(text)) if len(w) >= MIN_TERM_LENGTH]


def _without_extension(name: str) -> str:
    stem, _, extension = (name or "").rpartition(".")
    # Only treat the tail as an extension when it looks like one; a filename
    # ending in "..pdf" or a dotted sheet code must not lose a real word.
    return stem if stem and len(extension) <= 5 else (name or "")


def _is_sheet_type_word(word: str) -> bool:
    """Does this word name a KIND of drawing (půdorys, řez, detail, tvar, …)?

    Prefix test against construction_metadata_signals' attested filename
    surfaces, so Czech declension ("tvaru", "řezu", "půdorysu") is covered
    without a second vocabulary.
    """
    return any(word.startswith(surface)
               for surface in construction_metadata_signals.DRAWING_TYPE_SURFACES)


@dataclass(frozen=True)
class AdmissionTerms:
    """What to match on, and what a match must include to count."""

    ordered: tuple[str, ...]
    subject: frozenset[str]


def admission_terms(query: str) -> AdmissionTerms:
    """Match terms in ranking order, plus which of them carry the subject.

    `ordered` is the query's own words followed by the EXISTING bounded
    expansion. Order is the ranking signal, not a score: a document matching a
    word the user actually typed outranks one matching only an expansion alias,
    and among aliases the vocabulary's own order decides (query_expansion lists
    "tvar" before "výztuž" for "monolit" precisely because that is what
    shape-drawing filenames say).

    `subject` is what a document must match to be admitted at all, and it is
    the fix for a measured false positive: "najdi výkres půdorys retenční
    nádrže" matched 54 documents and "najdi půdorys zajištění stavební jámy" 56
    - every sheet whose title merely says "Půdorys", from ventilation to
    electrical - and they displaced the genuinely relevant sheets from the top
    ten. A sheet type says which KIND of drawing; only the subject says OF
    WHAT. So a sheet-type word the user typed alongside a subject does not by
    itself admit anything.

    Expansion terms always count as subject, including sheet-type ones: they
    exist precisely because the subject the user typed is spelled differently on
    drawings. That asymmetry is what lets "monolitu" reach a filename that says
    "Tvar" while "půdorys" next to "retenční nádrže" does not reach every
    půdorys in the corpus.

    A query naming only a sheet type ("najdi půdorys 3.PP") has no subject to
    require, so there the sheet type is all there is and does admit.
    """
    ordered: list[str] = []
    subject: list[str] = []
    for word in _letter_words(query):
        if word in _LOOKUP_CUE_WORDS or word in ordered:
            continue
        ordered.append(word)
        if not _is_sheet_type_word(word):
            subject.append(word)
    for term in query_expansion.expand_query(query).terms:
        for word in _letter_words(term):
            if word in _LOOKUP_CUE_WORDS or word in ordered:
                continue
            ordered.append(word)
            subject.append(word)
    return AdmissionTerms(
        ordered=tuple(ordered),
        subject=frozenset(subject) if subject else frozenset(ordered),
    )


def query_floor_values(query: str) -> tuple[str, ...]:
    """Floor discriminators the query names, e.g. ("3.pp",). Reuses metadata_rerank."""
    return tuple(
        d.canonical
        for d in metadata_rerank.extract_query_metadata(query).discriminators
        if d.kind == "floor"
    )


def _floor_values(text: str) -> frozenset[str]:
    """Floor discriminators in one string, via metadata_rerank's own extractor.

    Deliberately not extract_document_metadata(): that also derives drawing
    codes, alphanumeric ids and dates, none of which this channel uses, and it
    costs 264 ms across 6380 documents against 20 ms for the floor pattern
    alone. Same pattern, same canonical form, same results.
    """
    return frozenset(
        d.canonical for d in metadata_rerank._extract_floor(_fold(text))
    )


def _connect_ro(db_path: Path | str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)


def collect_metadata_candidates(
    db_path: Path | str,
    query: str,
    *,
    exclude_ids: Iterable[str] = (),
    max_documents: int = MAX_ADMITTED_DOCUMENTS,
) -> MetadataAdmissionResult:
    """Documents whose NAME says they are the sheet the query asks for.

    Match rule, all of which must hold:
      * the query is a drawing lookup,
      * when the query names a floor, the document names the same floor
        (filename or path),
      * at least one SUBJECT term appears as a whole word in the FILENAME - a
        path-only match is a folder theme, not a sheet title, and a bare
        sheet-type match is a discipline set, not a document (see
        admission_terms),
      * the document classifies as DRAWING,
      * the document has at least one indexed chunk to point at.

    Ranking, then truncation to `max_documents`: leading matched term, floor
    named in the filename rather than only in the path, more distinct matched
    terms, then filename for a stable order.
    """
    if not drawing_intent_ranking.is_drawing_lookup_intent(query):
        return MetadataAdmissionResult(activated=False, reason="no_drawing_lookup_intent")

    selection = admission_terms(query)
    terms = selection.ordered
    if not terms:
        return MetadataAdmissionResult(activated=False, reason="no_match_terms")

    floors = query_floor_values(query)
    priority = {term: index for index, term in enumerate(terms)}

    try:
        connection = _connect_ro(db_path)
    except Exception as exc:
        return MetadataAdmissionResult(activated=False, reason=f"db_error:{type(exc).__name__}")
    try:
        rows = connection.execute(
            "SELECT id,name,relative_path FROM documents ORDER BY id"
        ).fetchall()
        matched = _match_documents(rows, selection, floors, priority)
        selected = matched[: max(0, max_documents)]
        chunk_by_document = _representative_chunks(
            connection, [entry["document_id"] for entry in selected]
        )
    except Exception as exc:
        return MetadataAdmissionResult(activated=False, reason=f"query_error:{type(exc).__name__}")
    finally:
        try:
            connection.close()
        except Exception:
            pass

    exclude = set(exclude_ids or ())
    candidates: list[MetadataCandidate] = []
    for entry in selected:
        chunk_id = chunk_by_document.get(entry["document_id"])
        if chunk_id is None or chunk_id in exclude:
            continue
        candidates.append(MetadataCandidate(
            rank=len(candidates),
            chunk_id=chunk_id,
            document_id=entry["document_id"],
            document_name=entry["name"],
            document_class=entry["document_class"],
            matched_terms=entry["matched_terms"],
            leading_term=entry["leading_term"],
            floor_in_name=entry["floor_in_name"],
        ))

    if not candidates:
        return MetadataAdmissionResult(
            activated=True, reason="no_new_documents", terms=terms, floors=floors,
            documents_matched=len(matched),
        )
    return MetadataAdmissionResult(
        activated=True, reason="ok", candidates=tuple(candidates), terms=terms,
        floors=floors, documents_matched=len(matched),
    )


def _match_documents(rows, selection, floors, priority) -> list[dict]:
    """Filter and rank documents. Pure; `rows` are (id, name, relative_path).

    Order of the filters is deliberate: the cheap string tests run over the
    whole table, and classify_document() - the only non-trivial cost per row -
    only ever sees documents that already matched.
    """
    floor_set = frozenset(floors)
    matched: list[dict] = []
    for document_id, name, relative_path in rows:
        name, relative_path = name or "", relative_path or ""
        name_words = set(_letter_words(_without_extension(name)))
        hits = tuple(sorted(term for term in selection.ordered if term in name_words))
        if not hits or not (selection.subject & set(hits)):
            continue
        name_floors = _floor_values(name) if floor_set else frozenset()
        if floor_set and not (floor_set & (name_floors | _floor_values(relative_path))):
            continue
        document_class = document_class_affinity.classify_document(name, relative_path)
        if document_class is not document_class_affinity.DocumentClass.DRAWING:
            continue
        floor_in_name = bool(floor_set & name_floors)
        matched.append({
            "document_id": document_id,
            "name": name,
            "document_class": document_class.value,
            "matched_terms": hits,
            "leading_term": min(hits, key=lambda term: priority[term]),
            "leading_priority": min(priority[term] for term in hits),
            "floor_in_name": floor_in_name,
        })
    matched.sort(key=lambda entry: (
        entry["leading_priority"],
        not entry["floor_in_name"],
        -len(entry["matched_terms"]),
        entry["name"].casefold(),
        entry["document_id"],
    ))
    return matched


def _representative_chunks(connection, document_ids) -> dict[int, str]:
    """The longest indexed chunk of each document, ties by lowest ordinal.

    Not chunk ordinal 0: measured on this corpus, a drawing sheet's first chunk
    is routinely a one-character OCR fragment, which both hides the document
    behind ai_search's short-chunk quality penalty and would offer a useless
    quote. The longest chunk is the document's most substantive indexed passage
    - for the acceptance target it is also the chunk BM25 itself scores highest.
    """
    if not document_ids:
        return {}
    placeholders = ",".join("?" * len(document_ids))
    sql = _REPRESENTATIVE_CHUNK_SQL.format(placeholders=placeholders)
    best: dict[int, tuple[int, int, str]] = {}
    for document_id, chunk_id, ordinal, length in connection.execute(sql, list(document_ids)):
        key = (-(length or 0), ordinal)
        if document_id not in best or key < best[document_id][:2]:
            best[document_id] = (key[0], key[1], chunk_id)
    return {document_id: entry[2] for document_id, entry in best.items()}
