"""SQLite schema and evidence writer for the construction knowledge layer.

PR9.8.1 added the schema and its primitives. PR9.8.2 added
`refresh_document_knowledge`, which `ai_search.sync()` calls behind
CONSTRUCTION_KNOWLEDGE_ENABLED (default OFF) when a document is created, changed,
or renamed. The layer is still WRITE-ONLY: nothing in the search, query
expansion, ranking, or retrieval path reads these tables.

Architectural invariants (derived from the read-only probes of 2026-08-17 against
the production index: 6380 documents, 161k chunks):

1. Search ranking is NOT a knowledge evidence source. Nothing that a reranker,
   RRF, or a score bonus produced may ever be written back as evidence; that is a
   feedback loop that launders its own output into ground truth.

2. Concept evidence represents ACTIVE, ATTRIBUTABLE facts. Every row names the
   document it came from and the source that produced it, so it can be deleted,
   recomputed, and explained.

3. `document_concepts` is DERIVED from `concept_evidence`. A future writer must
   never "learn" it independently - it is a materialized projection, and any row
   that cannot be recomputed from evidence is a bug.

4. Document updates must use DELETE + recompute + INSERT, never append-only
   evidence accumulation. Measured reason: an upsert keyed on
   (document_id, term_id, source_type, source_ref) does NOT remove the row of a
   term that stopped occurring in the document, so stale evidence would keep
   supporting a concept forever. `sync()` already does exactly the right thing for
   chunks (DELETE chunks_fts + DELETE chunks, then INSERT, inside BEGIN IMMEDIATE);
   evidence follows that same shape in `refresh_document_knowledge`.

5. Body-text co-occurrence must not be treated as document identity. Measured on
   the production index: the KD minutes that outrank the correct drawing contain
   "monolit" 60x, "vykres" 36x, "tvar" 24x, "strop" 16x and "statika" 8x in body
   text, while the correct drawing (D.1.2.02_-_Tvar_stropu_3.PP.pdf, id 3266)
   contains each of them 0x because its OCR yielded 1312 usable characters.
   Corpus-wide, body text mentions "tvar" in 487 documents (7.6%) against 35
   documents (0.6%) that actually are drawings by filename. `source_type` therefore
   admits neither 'body' nor 'heading'.

6. No automatic synonym inference from string-prefix similarity. Measured: a
   >=4-character prefix merge builds one node "stav" out of 22 tokens spanning four
   lemmas plus company names, and simultaneously fails to merge statika / staticka /
   staticke / staticky / statickeho at all. `term_variants` therefore records only
   explicitly attested variants and has no automatic populator.

Preconditions for `ensure_knowledge_schema`:

  * The `documents` table must already exist. Every foreign key here resolves
    lazily in SQLite, so the DDL succeeds without it but the first INSERT fails.
  * `PRAGMA foreign_keys = ON` must be set on the connection for the ON DELETE
    CASCADE behaviour to apply. This module never sets or reads pragmas, so it
    cannot change the connection semantics of the existing application;
    `ai_search.connect()` already enables foreign keys.
  * Statements are executed one at a time rather than via `executescript`, because
    `executescript` issues an implicit COMMIT and would silently end an open
    `BEGIN IMMEDIATE` transaction.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata

import construction_concept_extractor as extractor

UNCLASSIFIED_CATEGORY_ID = 1
UNCLASSIFIED_CATEGORY_CODE = "UNCLASSIFIED"

# Lifecycle of a term. Only 'active' is ever intended to be readable by a future
# query-side consumer; everything else is quarantine or history.
TERM_STATUSES = ("observed", "candidate", "active", "rejected", "deprecated")

# How a row came to exist. Shared vocabulary for construction_terms.origin and
# term_variants.source so provenance means the same thing in both tables.
ORIGINS = ("seed", "index", "feedback", "generated", "manual")

# Deliberately minimal: the four sources a deterministic PR9.8.2 extractor can
# attribute. 'body' and 'heading' are absent by measurement (invariant 5), not by
# omission. Widening this CHECK later needs a table rebuild, which is cheap here
# because every table below is a derived artifact that may be dropped and refilled.
EVIDENCE_SOURCE_TYPES = ("filename", "path", "document_class", "feedback")

VARIANT_TYPES = ("alias", "abbreviation", "inflection", "project_usage")


def _in_list(values: tuple[str, ...]) -> str:
    return ",".join("'" + value + "'" for value in values)


# One statement per element: see the executescript note in the module docstring.
_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS concept_categories(
        id          INTEGER PRIMARY KEY,
        code        TEXT NOT NULL UNIQUE,
        name        TEXT NOT NULL,
        parent_id   INTEGER NULL REFERENCES concept_categories(id),
        description TEXT NULL,
        created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS construction_terms(
        id              INTEGER PRIMARY KEY,
        canonical_text  TEXT NOT NULL,
        normalized_text TEXT NOT NULL CHECK(normalized_text <> ''),
        category_id     INTEGER NOT NULL DEFAULT {UNCLASSIFIED_CATEGORY_ID}
                        REFERENCES concept_categories(id),
        status          TEXT NOT NULL DEFAULT 'observed'
                        CHECK(status IN ({_in_list(TERM_STATUSES)})),
        origin          TEXT NOT NULL CHECK(origin IN ({_in_list(ORIGINS)})),
        first_seen_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        last_seen_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(normalized_text, category_id)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS term_variants(
        id              INTEGER PRIMARY KEY,
        term_id         INTEGER NOT NULL REFERENCES construction_terms(id)
                        ON DELETE CASCADE,
        surface_text    TEXT NOT NULL,
        normalized_text TEXT NOT NULL CHECK(normalized_text <> ''),
        variant_type    TEXT NOT NULL CHECK(variant_type IN ({_in_list(VARIANT_TYPES)})),
        source          TEXT NOT NULL CHECK(source IN ({_in_list(ORIGINS)})),
        confidence      REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
        created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(term_id, normalized_text)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS concept_evidence(
        id          INTEGER PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        term_id     INTEGER NOT NULL REFERENCES construction_terms(id)
                    ON DELETE CASCADE,
        source_type TEXT NOT NULL
                    CHECK(source_type IN ({_in_list(EVIDENCE_SOURCE_TYPES)})),
        -- NOT NULL DEFAULT '' on purpose: SQLite treats NULLs as distinct in a
        -- UNIQUE index, so a nullable source_ref would silently allow duplicate
        -- evidence for the same (document, term, source_type).
        source_ref  TEXT NOT NULL DEFAULT '',
        raw_value   TEXT NULL,
        confidence  REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
        occurrences INTEGER NOT NULL DEFAULT 1 CHECK(occurrences >= 1),
        created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(document_id, term_id, source_type, source_ref)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS document_concepts(
        document_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        term_id        INTEGER NOT NULL REFERENCES construction_terms(id)
                       ON DELETE CASCADE,
        confidence     REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
        evidence_count INTEGER NOT NULL DEFAULT 1 CHECK(evidence_count >= 1),
        created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(document_id, term_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_construction_terms_normalized"
    " ON construction_terms(normalized_text)",
    "CREATE INDEX IF NOT EXISTS idx_construction_terms_category"
    " ON construction_terms(category_id)",
    "CREATE INDEX IF NOT EXISTS idx_term_variants_normalized"
    " ON term_variants(normalized_text)",
    "CREATE INDEX IF NOT EXISTS idx_concept_evidence_document"
    " ON concept_evidence(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_concept_evidence_term"
    " ON concept_evidence(term_id)",
    "CREATE INDEX IF NOT EXISTS idx_concept_evidence_source_type"
    " ON concept_evidence(source_type)",
    "CREATE INDEX IF NOT EXISTS idx_document_concepts_document"
    " ON document_concepts(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_document_concepts_term"
    " ON document_concepts(term_id)",
)

_SEED_STATEMENT = (
    "INSERT OR IGNORE INTO concept_categories(id,code,name) VALUES(?,?,?)"
)
_SEED_ROW = (UNCLASSIFIED_CATEGORY_ID, UNCLASSIFIED_CATEGORY_CODE, "Unclassified")

KNOWLEDGE_TABLES = (
    "concept_categories",
    "construction_terms",
    "term_variants",
    "concept_evidence",
    "document_concepts",
)

_WHITESPACE = re.compile(r"\s+")


def ensure_knowledge_schema(connection: sqlite3.Connection) -> None:
    """Create the knowledge tables and indexes, then seed UNCLASSIFIED.

    Idempotent: safe to call on a fresh database and on one that already has the
    schema. Does not commit, does not set pragmas, and does not touch any existing
    table. See the module docstring for preconditions.
    """
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)
    connection.execute(_SEED_STATEMENT, _SEED_ROW)


def normalize_construction_term(text: str) -> str:
    """Conservative, deterministic term normalization.

    Unicode canonical composition, case folding, whitespace collapse, trim.
    Diacritics are deliberately PRESERVED - "vyztuz" and "výztuž" stay distinct
    terms. Note that this is narrower than the FTS5 tokenizer of `chunks_fts`
    ('unicode61 remove_diacritics 2'), so joining a knowledge term against an FTS
    token will need a second folding step; choosing that fold is PR9.8.2 work and
    must not be guessed here.

    NFC is applied a second time after case folding because case folding can emit
    unnormalized sequences (e.g. Turkish dotted capital I becomes i + combining
    dot above).
    """
    composed = unicodedata.normalize("NFC", text or "")
    folded = unicodedata.normalize("NFC", composed.casefold())
    return _WHITESPACE.sub(" ", folded).strip()


def get_or_create_category(
    connection: sqlite3.Connection,
    code: str,
    name: str | None = None,
    parent_id: int | None = None,
    description: str | None = None,
) -> int:
    """Return the id of the category with `code`, creating it if absent."""
    row = connection.execute(
        "SELECT id FROM concept_categories WHERE code=?", (code,)
    ).fetchone()
    if row is not None:
        return int(row[0])
    cursor = connection.execute(
        "INSERT INTO concept_categories(code,name,parent_id,description)"
        " VALUES(?,?,?,?) RETURNING id",
        (code, name if name is not None else code, parent_id, description),
    )
    return int(cursor.fetchone()[0])


def upsert_construction_term(
    connection: sqlite3.Connection,
    canonical_text: str,
    origin: str,
    category_id: int = UNCLASSIFIED_CATEGORY_ID,
    status: str = "observed",
) -> int:
    """Return the id of the term, inserting it on first sight.

    On an existing (normalized_text, category_id) only `last_seen_at` moves.
    `status` is lifecycle state and is never overwritten by an observation, and
    `origin` records how the row was first created, so neither is updated here.
    """
    normalized = normalize_construction_term(canonical_text)
    cursor = connection.execute(
        "INSERT INTO construction_terms"
        "(canonical_text,normalized_text,category_id,status,origin)"
        " VALUES(?,?,?,?,?)"
        " ON CONFLICT(normalized_text,category_id) DO UPDATE"
        " SET last_seen_at=CURRENT_TIMESTAMP"
        " RETURNING id",
        (canonical_text, normalized, category_id, status, origin),
    )
    return int(cursor.fetchone()[0])


def add_term_variant(
    connection: sqlite3.Connection,
    term_id: int,
    surface_text: str,
    variant_type: str,
    source: str,
    confidence: float,
) -> int:
    """Record an explicitly attested variant of a term.

    There is no automatic populator for this table (invariant 6): a variant is
    written only when something attested it, never because two strings look alike.
    """
    cursor = connection.execute(
        "INSERT INTO term_variants"
        "(term_id,surface_text,normalized_text,variant_type,source,confidence)"
        " VALUES(?,?,?,?,?,?) RETURNING id",
        (
            term_id,
            surface_text,
            normalize_construction_term(surface_text),
            variant_type,
            source,
            confidence,
        ),
    )
    return int(cursor.fetchone()[0])


def add_concept_evidence(
    connection: sqlite3.Connection,
    document_id: int,
    term_id: int,
    source_type: str,
    confidence: float,
    source_ref: str = "",
    raw_value: str | None = None,
    occurrences: int = 1,
) -> int:
    """Insert one active evidence fact.

    A plain INSERT on purpose. Evidence is not upserted - a document whose
    filename or path changed must have its old evidence deleted and recomputed
    (invariant 4), so a duplicate here is a caller bug and raises IntegrityError
    rather than silently merging.
    """
    cursor = connection.execute(
        "INSERT INTO concept_evidence"
        "(document_id,term_id,source_type,source_ref,raw_value,confidence,occurrences)"
        " VALUES(?,?,?,?,?,?,?) RETURNING id",
        (
            document_id,
            term_id,
            source_type,
            source_ref,
            raw_value,
            confidence,
            occurrences,
        ),
    )
    return int(cursor.fetchone()[0])


def delete_document_evidence(connection: sqlite3.Connection, document_id: int) -> int:
    """Drop every evidence row of one document; returns the number deleted.

    This is the primitive that makes invariant 4 executable: it gives
    `refresh_document_knowledge` a delete-then-insert path so evidence never grows
    into an append-only pile.
    """
    cursor = connection.execute(
        "DELETE FROM concept_evidence WHERE document_id=?", (document_id,)
    )
    return int(cursor.rowcount)


def delete_document_concepts(connection: sqlite3.Connection, document_id: int) -> int:
    """Drop the materialized projection of one document; returns rows deleted."""
    cursor = connection.execute(
        "DELETE FROM document_concepts WHERE document_id=?", (document_id,)
    )
    return int(cursor.rowcount)


def upsert_document_concept(
    connection: sqlite3.Connection,
    document_id: int,
    term_id: int,
    confidence: float,
    evidence_count: int = 1,
) -> None:
    """Write the derived (document, term) projection.

    Upsert is correct here precisely because this table is materialized: a
    recompute overwrites the previous projection rather than adding to it.
    """
    connection.execute(
        "INSERT INTO document_concepts"
        "(document_id,term_id,confidence,evidence_count) VALUES(?,?,?,?)"
        " ON CONFLICT(document_id,term_id) DO UPDATE"
        " SET confidence=excluded.confidence,"
        " evidence_count=excluded.evidence_count,"
        " updated_at=CURRENT_TIMESTAMP",
        (document_id, term_id, confidence, evidence_count),
    )


def find_term(
    connection: sqlite3.Connection,
    text: str,
    category_id: int = UNCLASSIFIED_CATEGORY_ID,
) -> int | None:
    """Look up a term id by surface text within one category."""
    row = connection.execute(
        "SELECT id FROM construction_terms WHERE normalized_text=? AND category_id=?",
        (normalize_construction_term(text), category_id),
    ).fetchone()
    return None if row is None else int(row[0])


def count_rows(connection: sqlite3.Connection, table: str) -> int:
    """Row count of one knowledge table. Rejects unknown names (no SQL building)."""
    if table not in KNOWLEDGE_TABLES:
        raise ValueError(f"unknown knowledge table: {table!r}")
    return int(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def rebuild_document_concepts(
    connection: sqlite3.Connection, document_id: int
) -> None:
    """Recompute `document_concepts` for one document from its active evidence.

    Aggregation is MAX(confidence) with COUNT(*) as evidence_count. MAX is chosen
    because it is the only transparent option here: it is order-independent,
    idempotent under re-running a refresh, and cannot manufacture certainty out of
    repetition. A probabilistic combiner such as 1 - prod(1 - p) would turn two
    uncalibrated 0.7 constants into 0.91, which no measurement supports.

    Assumes the previous projection was already deleted, so a plain INSERT is
    enough and cannot conflict.
    """
    connection.execute(
        "INSERT INTO document_concepts(document_id,term_id,confidence,evidence_count)"
        " SELECT document_id,term_id,max(confidence),count(*)"
        " FROM concept_evidence WHERE document_id=?"
        " GROUP BY document_id,term_id",
        (document_id,),
    )


def refresh_document_knowledge(
    connection: sqlite3.Connection,
    document_id: int,
    filename: str,
    relative_path: str = "",
    document_class: str | None = None,
) -> int:
    """Replace one document's identity knowledge; returns the evidence row count.

    DELETE old evidence and projection, re-extract from filename / relative path /
    document class, then INSERT (invariant 4). Body text is not a parameter.

    Transaction contract: this runs inside the CALLER's transaction. It never
    commits, never rolls back, and never issues BEGIN, so `sync()` keeps the
    documents row, the chunks, and the knowledge in one atomic unit and a failure
    here rolls the whole document back rather than leaving half-written evidence.
    """
    delete_document_evidence(connection, document_id)
    delete_document_concepts(connection, document_id)
    concepts = extractor.extract_document_identity_concepts(
        filename=filename,
        relative_path=relative_path,
        document_class=document_class,
    )
    if not concepts:
        return 0
    for concept in concepts:
        # Only categories an actual concept needs are created (no speculative
        # catalogue); UNCLASSIFIED already exists from the schema seed.
        category_id = get_or_create_category(
            connection,
            concept.category_code,
            extractor.CATEGORY_NAMES.get(concept.category_code, concept.category_code),
        )
        term_id = upsert_construction_term(
            connection, concept.canonical_text, "index", category_id
        )
        add_concept_evidence(
            connection,
            document_id,
            term_id,
            concept.source_type,
            concept.confidence,
            concept.source_ref,
            concept.raw_value,
            concept.occurrences,
        )
    rebuild_document_concepts(connection, document_id)
    return len(concepts)
