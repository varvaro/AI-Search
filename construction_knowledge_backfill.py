"""PR9.8.3 — resumable maintenance backfill of the construction knowledge layer.

WHY THIS EXISTS. PR9.8.2 writes identity evidence from `sync()`, but only for
documents that are NEW, UPDATED or RENAMED. On a settled corpus that is ~0
documents per run, so switching CONSTRUCTION_KNOWLEDGE_ENABLED on would leave the
knowledge tables essentially empty. The corpus audit measured the gap: 6380
documents, of which 1702 produce at least one concept and 4678 produce none, for
about 2251 evidence rows that a first backfill has to create.

WHAT IT IS NOT. This is an explicitly invoked maintenance tool, not a pipeline
stage. Nothing imports it - not `ai_search`, not `app`, not any search or ranking
module - and it never runs from `sync()`. It reads only columns that already
exist in `documents` (id, name, relative_path): no reparse, no chunk or body
text, no OCR, no embeddings, no LanceDB, no Ollama, no FTS.

SAFETY MODEL. Two independent gates, both explicit:
  * the caller must name the database - there is deliberately no default path, so
    no invocation can hit the production index by accident, and
  * writing requires write=True / --write. Without it the connection is opened
    with mode=ro and never falls back to a writable one, so a dry-run cannot
    create the knowledge schema, the state table, or any row.
CONSTRUCTION_KNOWLEDGE_ENABLED is NOT the gate here and stays False: that flag
governs `sync()`, while this tool is a one-off operator action.

EXTRACTION IS NOT REIMPLEMENTED. The document class comes from
`document_class_affinity.classify_document` and the concepts from
`construction_concept_extractor.extract_document_identity_concepts`, i.e. exactly
what `sync()` uses. Evidence is written through
`construction_knowledge.refresh_document_knowledge`, so the DELETE + RECOMPUTE +
INSERT contract - and therefore idempotence - is inherited rather than copied.

CORPUS HORIZON. The first write run records max(documents.id) and count(*) as a
fixed high-water mark, and a resume reuses that same mark instead of minting a
new one. A run therefore has a stable definition of "done" even while indexing
adds higher ids afterwards; those documents are `sync()`'s job, not this run's.

PRECONDITION (see `_INDEX_LOCK_NAME`): a write backfill must not run while
indexing is running. It takes the same `.index.lock` file that `ai_search.sync()`
takes, so the two cannot overlap, and it does so without importing `ai_search`
(that would pull the whole search and embedding stack into a maintenance CLI).
BEGIN IMMEDIATE additionally serialises each batch against any other SQLite
writer. Neither mechanism detects a document whose metadata changed BETWEEN
batches - see `BackfillReport.drift_warnings` for what is and is not checked.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import json
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import construction_concept_extractor as extractor
import construction_knowledge as knowledge
import document_class_affinity

# Identifies the identity-generation semantics a completed backfill was written
# under. Bump it when a change to the extractor OR to the document classifier
# makes previously written evidence stale, because that is the moment a completed
# backfill stops meaning "this corpus is current".
#
# PR9.8.5 bumped v1 -> v2: activating DOCUMENT_CLASSIFIER_V2_ENABLED moved 93
# documents from UNKNOWN to DRAWING, and document_class is an identity source
# (source_type=document_class, category=DOCUMENT_TYPE), so those 93 documents
# gain a DOCUMENT_TYPE concept they do not have under v1. The v1 state row is
# deliberately left in place as the historical audit baseline - keys are
# independent primary keys, so a v2 run never reads, updates or resets it.
BACKFILL_KEY = "construction_identity_v2"

BACKFILL_STATE_TABLE = "construction_knowledge_backfill_state"

DEFAULT_BATCH_SIZE = 200

# Same file as ai_search.sync()'s index_guard, resolved relative to the database.
_INDEX_LOCK_NAME = ".index.lock"

_STATE_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {BACKFILL_STATE_TABLE}(
    backfill_key            TEXT PRIMARY KEY,
    last_document_id        INTEGER NOT NULL DEFAULT 0,
    max_document_id         INTEGER NOT NULL,
    document_count_snapshot INTEGER NOT NULL,
    status                  TEXT NOT NULL CHECK(status IN ('running','complete')),
    started_at              TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at              TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at            TEXT NULL
)
"""


class BackfillError(RuntimeError):
    """Refuse to proceed: bad arguments, missing database, or unsafe pragma state."""


class BackfillLocked(BackfillError):
    """The index lock is held, i.e. indexing is running. Never force this."""


@dataclass
class BackfillState:
    """One row of the maintenance state table."""

    backfill_key: str
    last_document_id: int
    max_document_id: int
    document_count_snapshot: int
    status: str
    completed_at: str | None = None

    @property
    def complete(self) -> bool:
        return self.status == "complete"


@dataclass
class BackfillReport:
    """Everything an operator needs to compare a run against the corpus audit.

    Counters are derived from the extractor in BOTH modes and by the same code, so
    a dry-run number and a write number are directly comparable; that is the whole
    point of measuring here rather than querying the knowledge tables afterwards.
    """

    mode: str
    database: str
    backfill_key: str = BACKFILL_KEY
    total_documents_snapshot: int = 0
    max_document_id: int = 0
    start_cursor: int = 0
    end_cursor: int = 0
    documents_scanned: int = 0
    documents_with_concepts: int = 0
    documents_without_concepts: int = 0
    evidence_rows: int = 0
    document_concept_rows: int = 0
    batches_committed: int = 0
    complete: bool = False
    stopped: bool = False
    interrupted: bool = False
    restarted: bool = False
    errors: list[str] = field(default_factory=list)
    drift_warnings: list[str] = field(default_factory=list)
    concepts_per_document: dict[str, int] = field(default_factory=dict)
    source_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    top_concepts: list[tuple[str, int]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "database": self.database,
            "backfill_key": self.backfill_key,
            "total_documents_snapshot": self.total_documents_snapshot,
            "max_document_id": self.max_document_id,
            "start_cursor": self.start_cursor,
            "end_cursor": self.end_cursor,
            "documents_scanned": self.documents_scanned,
            "documents_with_concepts": self.documents_with_concepts,
            "documents_without_concepts": self.documents_without_concepts,
            "evidence_rows": self.evidence_rows,
            "document_concept_rows": self.document_concept_rows,
            "batches_committed": self.batches_committed,
            "complete": self.complete,
            "stopped": self.stopped,
            "interrupted": self.interrupted,
            "restarted": self.restarted,
            "errors": list(self.errors),
            "drift_warnings": list(self.drift_warnings),
            "concepts_per_document": dict(self.concepts_per_document),
            "source_counts": dict(self.source_counts),
            "category_counts": dict(self.category_counts),
            "top_concepts": [list(item) for item in self.top_concepts],
        }


class _Tally:
    """Accumulates the audit counters over a run. Extractor output only."""

    _BUCKETS = ("0", "1", "2", "3-4", "5-9", "10+")

    def __init__(self) -> None:
        self.buckets: collections.Counter[str] = collections.Counter()
        self.sources: collections.Counter[str] = collections.Counter()
        self.categories: collections.Counter[str] = collections.Counter()
        self.document_frequency: collections.Counter[str] = collections.Counter()
        self.evidence_rows = 0
        self.document_concept_rows = 0
        self.documents_with_concepts = 0
        self.documents_without_concepts = 0

    def add(self, concepts: list[extractor.ExtractedConcept]) -> None:
        self.buckets[self._bucket(len({c.canonical_text for c in concepts}))] += 1
        self.evidence_rows += len(concepts)
        if concepts:
            self.documents_with_concepts += 1
        else:
            self.documents_without_concepts += 1
        # Mirrors construction_terms' UNIQUE(normalized_text, category_id), so this
        # is the exact number of document_concepts rows the projection will hold.
        self.document_concept_rows += len({
            (knowledge.normalize_construction_term(c.canonical_text), c.category_code)
            for c in concepts
        })
        for concept in concepts:
            self.sources[concept.source_type] += 1
            self.categories[concept.category_code] += 1
        for text in {c.canonical_text for c in concepts}:
            self.document_frequency[text] += 1

    @classmethod
    def _bucket(cls, count: int) -> str:
        if count <= 2:
            return str(count)
        if count < 5:
            return "3-4"
        if count < 10:
            return "5-9"
        return "10+"

    def apply(self, report: BackfillReport, top: int = 40) -> None:
        report.evidence_rows = self.evidence_rows
        report.document_concept_rows = self.document_concept_rows
        report.documents_with_concepts = self.documents_with_concepts
        report.documents_without_concepts = self.documents_without_concepts
        report.concepts_per_document = {b: self.buckets[b] for b in self._BUCKETS}
        report.source_counts = {
            source: self.sources[source]
            for source in (extractor.SOURCE_FILENAME, extractor.SOURCE_PATH,
                           extractor.SOURCE_DOCUMENT_CLASS)
        }
        report.category_counts = {
            code: self.categories[code]
            for code in sorted(extractor.CATEGORY_NAMES)
            if self.categories[code]
        }
        report.top_concepts = self.document_frequency.most_common(top)


@dataclass(frozen=True)
class DocumentIdentity:
    """One document's classified metadata plus the concepts derived from it."""

    name: str
    relative_path: str
    document_class: str
    concepts: list[extractor.ExtractedConcept]


def identify_document(name: str, relative_path: str) -> DocumentIdentity:
    """Classify and extract one document exactly as `sync()` would.

    NFC-composes first because macOS stores 2785 of the 6380 production names
    NFD-decomposed and the extractor tokenizes on composed text. Returns the
    class alongside the concepts so the write path classifies once instead of
    once for counting and again for writing.
    """
    composed_name = unicodedata.normalize("NFC", name or "")
    composed_path = unicodedata.normalize("NFC", relative_path or "")
    document_class = document_class_affinity.classify_document(
        composed_name, composed_path
    ).value
    return DocumentIdentity(
        composed_name,
        composed_path,
        document_class,
        extractor.extract_document_identity_concepts(
            filename=composed_name,
            relative_path=composed_path,
            document_class=document_class,
        ),
    )


def concepts_for_document(name: str, relative_path: str) -> list[extractor.ExtractedConcept]:
    """Identity concepts of one document. Thin wrapper over `identify_document`."""
    return identify_document(name, relative_path).concepts


def ensure_backfill_state_schema(connection: sqlite3.Connection) -> None:
    """Create the maintenance state table. Idempotent; does not commit.

    This table is maintenance metadata, not part of the knowledge graph: it is
    absent from knowledge.KNOWLEDGE_TABLES and no search path may read it.
    """
    connection.execute(_STATE_SCHEMA)


def read_backfill_state(
    connection: sqlite3.Connection, backfill_key: str = BACKFILL_KEY
) -> BackfillState | None:
    """Current state row, or None when this key has never run."""
    if not _table_exists(connection, BACKFILL_STATE_TABLE):
        return None
    row = connection.execute(
        f"SELECT backfill_key,last_document_id,max_document_id,"
        f"document_count_snapshot,status,completed_at"
        f" FROM {BACKFILL_STATE_TABLE} WHERE backfill_key=?",
        (backfill_key,),
    ).fetchone()
    return BackfillState(*row) if row else None


def is_knowledge_backfill_complete(
    connection: sqlite3.Connection, backfill_key: str = BACKFILL_KEY
) -> bool:
    """True only when a full corpus pass finished under this extractor semantics.

    Provided for a FUTURE relation layer, which must not treat the corpus as
    usable while a backfill is partial: mid-run the knowledge tables legitimately
    mix refreshed and not-yet-refreshed documents, and only this status can tell
    them apart. Nothing in the search path calls it today, and nothing should
    until relations exist.
    """
    state = read_backfill_state(connection, backfill_key)
    return bool(state and state.complete)


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open strictly read-only. No creation, no writable fallback.

    The existence check is not redundant: a mode=ro URI on a missing file raises
    OperationalError, but the message ("unable to open database file") does not
    say the path is simply wrong, which is the likeliest operator mistake.
    """
    if not db_path.exists():
        raise BackfillError(f"database does not exist: {db_path}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _open_writable(db_path: Path) -> sqlite3.Connection:
    """Open for writing with foreign keys proven ON and explicit transactions.

    isolation_level=None puts this connection in autocommit mode so that every
    BEGIN IMMEDIATE / COMMIT / ROLLBACK below is the one this module issued.
    Under the default isolation_level, sqlite3 opens transactions on its own
    schedule, and "which batch am I rolling back" would stop being answerable.

    Foreign keys are verified rather than assumed: without them
    concept_evidence.document_id could keep pointing at a deleted document and
    the knowledge layer's cascade guarantees would be silently void.
    """
    if not db_path.exists():
        raise BackfillError(f"database does not exist: {db_path}")
    connection = sqlite3.connect(db_path, timeout=60, isolation_level=None)
    connection.execute("PRAGMA busy_timeout=60000")
    connection.execute("PRAGMA foreign_keys=ON")
    if int(connection.execute("PRAGMA foreign_keys").fetchone()[0]) != 1:
        connection.close()
        raise BackfillError(
            "cannot guarantee PRAGMA foreign_keys=ON; refusing to write knowledge"
        )
    if not _table_exists(connection, "documents"):
        connection.close()
        raise BackfillError(f"no documents table in {db_path}; not an index database")
    return connection


@contextlib.contextmanager
def _index_lock(db_path: Path):
    """Hold ai_search.sync()'s lock file so a write backfill cannot race indexing.

    flock is advisory but per-file, so taking the same path is genuine mutual
    exclusion with `ai_search.index_guard` without importing that module.
    """
    lock_path = db_path.parent / _INDEX_LOCK_NAME
    handle = lock_path.open("a+")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BackfillLocked(
                "indexing appears to be running (index lock held); "
                "stop indexing before a write backfill"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


def _fetch_batch(
    connection: sqlite3.Connection, cursor: int, horizon: int, batch_size: int
) -> list[tuple[int, str, str]]:
    return connection.execute(
        "SELECT id,name,relative_path FROM documents"
        " WHERE id>? AND id<=? ORDER BY id LIMIT ?",
        (cursor, horizon, batch_size),
    ).fetchall()


def _stop_requested(stop_event) -> bool:
    return bool(stop_event is not None and stop_event.is_set())


def run_knowledge_backfill(
    db_path,
    *,
    write: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    restart: bool = False,
    stop_event=None,
    backfill_key: str = BACKFILL_KEY,
) -> BackfillReport:
    """Backfill identity knowledge for existing documents; dry-run by default.

    `write=False` (the default) opens the database read-only, simulates every
    document in memory and creates nothing at all. `write=True` takes the index
    lock, ensures the schemas, and refreshes documents in committed batches that
    can be resumed. `restart=True` is write-only and mints a fresh horizon.
    """
    if batch_size < 1:
        raise BackfillError(f"batch_size must be >= 1, got {batch_size}")
    if restart and not write:
        raise BackfillError("restart is a write-mode operation; pass write=True")
    db_path = Path(db_path)
    if write:
        return _run_write(db_path, batch_size, restart, stop_event, backfill_key)
    return _run_dry(db_path, batch_size, stop_event, backfill_key)


def _run_dry(
    db_path: Path, batch_size: int, stop_event, backfill_key: str
) -> BackfillReport:
    report = BackfillReport(mode="dry-run", database=str(db_path),
                            backfill_key=backfill_key)
    tally = _Tally()
    connection = _open_readonly(db_path)
    try:
        if not _table_exists(connection, "documents"):
            raise BackfillError(
                f"no documents table in {db_path}; not an index database"
            )
        horizon, snapshot = connection.execute(
            "SELECT coalesce(max(id),0),count(*) FROM documents"
        ).fetchone()
        # A dry-run intentionally ignores any stored cursor: its job is to answer
        # "what would a full pass produce", which must not depend on how far an
        # earlier write run happened to get.
        report.max_document_id = horizon
        report.total_documents_snapshot = snapshot
        cursor = 0
        while True:
            if _stop_requested(stop_event):
                report.stopped = True
                break
            rows = _fetch_batch(connection, cursor, horizon, batch_size)
            if not rows:
                report.complete = True
                cursor = horizon
                break
            for document_id, name, relative_path in rows:
                tally.add(concepts_for_document(name, relative_path))
                report.documents_scanned += 1
            cursor = rows[-1][0]
            report.batches_committed += 1
    finally:
        connection.close()
    report.end_cursor = cursor
    tally.apply(report)
    return report


def _begin_horizon(
    connection: sqlite3.Connection, backfill_key: str
) -> BackfillState:
    """Record a fresh corpus horizon and return the new state row."""
    horizon, snapshot = connection.execute(
        "SELECT coalesce(max(id),0),count(*) FROM documents"
    ).fetchone()
    connection.execute(
        f"INSERT INTO {BACKFILL_STATE_TABLE}"
        "(backfill_key,last_document_id,max_document_id,document_count_snapshot,status)"
        " VALUES(?,0,?,?,'running')"
        " ON CONFLICT(backfill_key) DO UPDATE SET last_document_id=0,"
        " max_document_id=excluded.max_document_id,"
        " document_count_snapshot=excluded.document_count_snapshot,"
        " status='running',started_at=CURRENT_TIMESTAMP,"
        " updated_at=CURRENT_TIMESTAMP,completed_at=NULL",
        (backfill_key, horizon, snapshot),
    )
    return BackfillState(backfill_key, 0, horizon, snapshot, "running")


def _advance_cursor(
    connection: sqlite3.Connection, backfill_key: str, last_document_id: int
) -> None:
    connection.execute(
        f"UPDATE {BACKFILL_STATE_TABLE} SET last_document_id=?,"
        " updated_at=CURRENT_TIMESTAMP WHERE backfill_key=?",
        (last_document_id, backfill_key),
    )


def _mark_complete(
    connection: sqlite3.Connection, backfill_key: str, horizon: int
) -> None:
    connection.execute(
        f"UPDATE {BACKFILL_STATE_TABLE} SET last_document_id=?,status='complete',"
        " updated_at=CURRENT_TIMESTAMP,completed_at=CURRENT_TIMESTAMP"
        " WHERE backfill_key=?",
        (horizon, backfill_key),
    )


def _check_drift(
    connection: sqlite3.Connection, state: BackfillState, report: BackfillReport
) -> None:
    """Cheap, honest drift check: corpus size inside the horizon.

    What this catches: documents removed from the horizon since it was minted.
    What it cannot catch: a document whose name or path changed while keeping its
    id. `documents.indexed_at` looks like the marker for that, but `sync()`'s
    RENAME branch updates path/relative_path/name WITHOUT touching indexed_at -
    and a rename is precisely the change that invalidates identity. Rather than
    hash every batch, the precondition stays operational: do not index during a
    write backfill. See the module docstring.
    """
    live = int(connection.execute(
        "SELECT count(*) FROM documents WHERE id<=?", (state.max_document_id,)
    ).fetchone()[0])
    if live != state.document_count_snapshot:
        report.drift_warnings.append(
            f"documents within the horizon changed from "
            f"{state.document_count_snapshot} to {live} since the run started; "
            f"removed documents are skipped and their knowledge is cascade-deleted"
        )


def _run_write(
    db_path: Path, batch_size: int, restart: bool, stop_event, backfill_key: str
) -> BackfillReport:
    report = BackfillReport(mode="write", database=str(db_path),
                            backfill_key=backfill_key, restarted=restart)
    tally = _Tally()
    connection = _open_writable(db_path)
    try:
        with _index_lock(db_path):
            # Setup is its own transaction: the schemas must exist before the first
            # batch, and a later batch failure must not undo them.
            connection.execute("BEGIN IMMEDIATE")
            try:
                knowledge.ensure_knowledge_schema(connection)
                ensure_backfill_state_schema(connection)
                state = read_backfill_state(connection, backfill_key)
                if restart or state is None:
                    state = _begin_horizon(connection, backfill_key)
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

            report.max_document_id = state.max_document_id
            report.total_documents_snapshot = state.document_count_snapshot
            report.start_cursor = state.last_document_id
            cursor = state.last_document_id
            _check_drift(connection, state, report)

            if state.complete and not restart:
                # Already done under this key. Reporting it beats silently
                # rewriting 6380 documents that are already current.
                report.complete = True
                report.end_cursor = cursor
                tally.apply(report)
                return report

            while True:
                if _stop_requested(stop_event):
                    report.stopped = True
                    break
                connection.execute("BEGIN IMMEDIATE")
                try:
                    rows = _fetch_batch(connection, cursor, state.max_document_id,
                                        batch_size)
                    if not rows:
                        _mark_complete(connection, backfill_key,
                                       state.max_document_id)
                        connection.execute("COMMIT")
                        report.complete = True
                        cursor = state.max_document_id
                        break
                    batch_tally = _Tally()
                    for document_id, name, relative_path in rows:
                        identity = identify_document(name, relative_path)
                        knowledge.refresh_document_knowledge(
                            connection,
                            document_id,
                            identity.name,
                            identity.relative_path,
                            identity.document_class,
                        )
                        batch_tally.add(identity.concepts)
                    # Cursor moves inside the same transaction as the evidence, so
                    # a rolled-back batch can never leave the cursor ahead of the
                    # data it claims to have written.
                    _advance_cursor(connection, backfill_key, rows[-1][0])
                    connection.execute("COMMIT")
                except KeyboardInterrupt:
                    # Converted into a clean stop rather than propagated: the
                    # operator needs the last committed cursor printed, and the
                    # run must stay resumable. Earlier batches are already
                    # committed and are not touched.
                    connection.execute("ROLLBACK")
                    report.interrupted = True
                    report.stopped = True
                    break
                except Exception as exc:
                    # Rolls back only this batch. The run then stops instead of
                    # retrying: the cursor did not advance, so continuing would
                    # re-attempt the identical batch forever.
                    connection.execute("ROLLBACK")
                    report.errors.append(f"batch after id {cursor}: {exc}")
                    break
                _merge_tally(tally, batch_tally)
                report.documents_scanned += len(rows)
                report.batches_committed += 1
                cursor = rows[-1][0]
                if _stop_requested(stop_event):
                    report.stopped = True
                    break
    finally:
        connection.close()
    report.end_cursor = cursor
    tally.apply(report)
    return report


def _merge_tally(target: _Tally, source: _Tally) -> None:
    """Fold a committed batch's counters into the run total.

    Per-batch tallies exist so that a rolled-back batch contributes nothing to
    the report; only this call, after COMMIT, makes its numbers real.
    """
    target.buckets.update(source.buckets)
    target.sources.update(source.sources)
    target.categories.update(source.categories)
    target.document_frequency.update(source.document_frequency)
    target.evidence_rows += source.evidence_rows
    target.document_concept_rows += source.document_concept_rows
    target.documents_with_concepts += source.documents_with_concepts
    target.documents_without_concepts += source.documents_without_concepts


def format_report(report: BackfillReport) -> str:
    """Human-readable summary, comparable line-for-line with the corpus audit."""
    lines = [
        f"mode                     : {report.mode}",
        f"database                 : {report.database}",
        f"backfill_key             : {report.backfill_key}",
        f"total_documents_snapshot : {report.total_documents_snapshot}",
        f"max_document_id          : {report.max_document_id}",
        f"start_cursor             : {report.start_cursor}",
        f"end_cursor               : {report.end_cursor}",
        f"documents_scanned        : {report.documents_scanned}",
        f"documents_with_concepts  : {report.documents_with_concepts}",
        f"documents_without_concepts: {report.documents_without_concepts}",
        f"evidence_rows            : {report.evidence_rows}",
        f"document_concept_rows    : {report.document_concept_rows}",
        f"batches_committed        : {report.batches_committed}",
        f"complete                 : {report.complete}",
        f"stopped                  : {report.stopped}",
        f"interrupted              : {report.interrupted}",
        f"restarted                : {report.restarted}",
        f"errors                   : {report.errors or 'none'}",
        f"drift_warnings           : {report.drift_warnings or 'none'}",
        "",
        "concepts per document:",
    ]
    for bucket, count in report.concepts_per_document.items():
        lines.append(f"  {bucket:>5} : {count}")
    lines.append("")
    lines.append("evidence rows by source_type:")
    for source, count in report.source_counts.items():
        lines.append(f"  {source:<16} {count}")
    lines.append("")
    lines.append("evidence rows by category:")
    for category, count in report.category_counts.items():
        lines.append(f"  {category:<20} {count}")
    lines.append("")
    lines.append("top concepts by document frequency:")
    for text, count in report.top_concepts:
        lines.append(f"  {text:<18} {count}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="construction_knowledge_backfill",
        description=(
            "Backfill construction identity knowledge for already-indexed "
            "documents. Dry-run unless --write is given."
        ),
    )
    # Required and with no default on purpose: an operator must name the database
    # they are about to modify.
    parser.add_argument("--db", required=True, metavar="PATH",
                        help="path to an existing project.sqlite3 (never created)")
    parser.add_argument("--write", action="store_true",
                        help="actually write knowledge (default: read-only dry-run)")
    parser.add_argument("--restart", action="store_true",
                        help="write mode only: reset the cursor and take a new horizon")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        metavar="N", help=f"documents per transaction (default {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--report-json", metavar="PATH",
                        help="also write the report as JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_knowledge_backfill(
            Path(args.db),
            write=args.write,
            batch_size=args.batch_size,
            restart=args.restart,
        )
    except BackfillError as exc:
        print(f"backfill refused: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if report.errors:
        return 1
    if report.interrupted:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
