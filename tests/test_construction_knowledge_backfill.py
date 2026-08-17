"""PR9.8.3 — tests for the construction knowledge backfill maintenance tool.

Everything runs against a temporary SQLite database built by `index_database`
below. No production path is ever named, which is also the point of the tool's
own design: there is no default database.
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import construction_concept_extractor as extractor
import construction_knowledge as knowledge
import construction_knowledge_backfill as backfill

BACKFILL_SOURCE = (
    Path(__file__).resolve().parent.parent / "construction_knowledge_backfill.py"
).read_text(encoding="utf-8")

DOCUMENTS_DDL = """
CREATE TABLE documents(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    relative_path TEXT NOT NULL,
    name TEXT NOT NULL,
    project TEXT NOT NULL,
    content_hash TEXT UNIQUE NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    inode INTEGER NOT NULL,
    extraction TEXT NOT NULL,
    indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

# A drawing that yields many concepts, a KD minutes file that yields exactly one,
# and a file that yields none - the three shapes the corpus audit measured.
TARGET_DRAWING = ("D.1.2.02_-_Tvar_stropu_3.PP.pdf",
                  "PD/D1_2_Statika/Statika/D.1.2.02_-_Tvar_stropu_3.PP.pdf")
KD_MINUTES = ("260728_NDS_KD c.80.xlsx", "KD/80.KD/260728_NDS_KD c.80.xlsx")
NEUTRAL = ("Predavaci protokol vezoveho jerabu.pdf",
           "BOZP/Predavaci protokol vezoveho jerabu.pdf")


def _insert(connection: sqlite3.Connection, document_id: int, name: str, rel: str) -> None:
    connection.execute(
        "INSERT INTO documents(id,path,relative_path,name,project,content_hash,"
        "size,mtime_ns,inode,extraction) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (document_id, f"/root/{rel}#{document_id}", rel, name, "root",
         f"hash-{document_id}", 1, 1, document_id, "text"),
    )


def index_database(tmp_path: Path, documents=None, name: str = "project.sqlite3") -> Path:
    """A minimal but faithful index database: documents only, no knowledge tables."""
    db_path = tmp_path / name
    connection = sqlite3.connect(db_path)
    connection.execute(DOCUMENTS_DDL)
    rows = documents if documents is not None else [
        (1, *TARGET_DRAWING), (2, *KD_MINUTES), (3, *NEUTRAL)
    ]
    for document_id, doc_name, rel in rows:
        _insert(connection, document_id, doc_name, rel)
    connection.commit()
    connection.close()
    return db_path


def corpus(count: int, start: int = 1):
    """`count` drawing-shaped documents with predictable ids."""
    return [
        (i, f"D.1.2.{i:02d} - tvar {i % 3 + 1}.PP.pdf",
         f"PD/01_Statika/D.1.2.{i:02d} - tvar {i % 3 + 1}.PP.pdf")
        for i in range(start, start + count)
    ]


def tables(db_path: Path) -> set[str]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        connection.close()


def state_of(db_path: Path):
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return backfill.read_backfill_state(connection)
    finally:
        connection.close()


def evidence_count(db_path: Path) -> int:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return int(connection.execute(
            "SELECT count(*) FROM concept_evidence").fetchone()[0])
    finally:
        connection.close()


class Stop:
    """Minimal stop_event: matches the `is_set()` shape `sync()` already uses."""

    def __init__(self, after: int = 0) -> None:
        self.after = after
        self.calls = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.calls > self.after


# --- dry-run: the default mode must be inert ------------------------------


def test_default_mode_is_dry_run(tmp_path):
    report = backfill.run_knowledge_backfill(index_database(tmp_path))
    assert report.mode == "dry-run"


def test_dry_run_creates_no_knowledge_tables(tmp_path):
    db_path = index_database(tmp_path)
    before = tables(db_path)
    backfill.run_knowledge_backfill(db_path)
    assert tables(db_path) == before
    assert not tables(db_path) & set(knowledge.KNOWLEDGE_TABLES)


def test_dry_run_creates_no_backfill_state(tmp_path):
    db_path = index_database(tmp_path)
    backfill.run_knowledge_backfill(db_path)
    assert backfill.BACKFILL_STATE_TABLE not in tables(db_path)
    assert state_of(db_path) is None


def test_dry_run_connection_is_read_only(tmp_path, monkeypatch):
    db_path = index_database(tmp_path)
    opened = []
    real = sqlite3.connect

    def spy(target, *args, **kwargs):
        opened.append((str(target), kwargs.get("uri", False)))
        return real(target, *args, **kwargs)

    monkeypatch.setattr(backfill.sqlite3, "connect", spy)
    backfill.run_knowledge_backfill(db_path)
    assert opened, "dry-run must open the database"
    assert all("mode=ro" in target and uri for target, uri in opened), opened


def test_dry_run_cannot_write_even_if_it_tried(tmp_path):
    db_path = index_database(tmp_path)
    connection = backfill._open_readonly(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE nope(x)")
    finally:
        connection.close()


def test_dry_run_leaves_documents_untouched(tmp_path):
    db_path = index_database(tmp_path)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    before = connection.execute(
        "SELECT id,name,relative_path FROM documents ORDER BY id").fetchall()
    connection.close()
    backfill.run_knowledge_backfill(db_path)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    after = connection.execute(
        "SELECT id,name,relative_path FROM documents ORDER BY id").fetchall()
    connection.close()
    assert after == before


def test_dry_run_counts_match_the_extractor(tmp_path):
    db_path = index_database(tmp_path)
    report = backfill.run_knowledge_backfill(db_path)
    expected = sum(
        len(backfill.concepts_for_document(name, rel))
        for _i, name, rel in [(1, *TARGET_DRAWING), (2, *KD_MINUTES), (3, *NEUTRAL)]
    )
    assert report.documents_scanned == 3
    assert report.evidence_rows == expected
    assert report.documents_with_concepts == 2
    assert report.documents_without_concepts == 1
    assert report.complete is True
    assert report.max_document_id == 3
    assert report.total_documents_snapshot == 3


def test_dry_run_distribution_and_counters(tmp_path):
    db_path = index_database(tmp_path)
    report = backfill.run_knowledge_backfill(db_path)
    assert sum(report.concepts_per_document.values()) == 3
    assert report.concepts_per_document["0"] == 1          # the neutral protocol
    assert report.concepts_per_document["1"] == 1          # MINUTES class only
    assert report.source_counts[extractor.SOURCE_FILENAME] > 0
    assert report.source_counts[extractor.SOURCE_PATH] > 0
    assert report.source_counts[extractor.SOURCE_DOCUMENT_CLASS] > 0
    assert report.category_counts[extractor.CATEGORY_DRAWING_CODE] == 1
    assert dict(report.top_concepts)["tvar"] == 1


def test_dry_run_reuses_the_shared_classifier_and_extractor(tmp_path, monkeypatch):
    db_path = index_database(tmp_path)
    calls = {"classify": 0, "extract": 0}
    real_classify = backfill.document_class_affinity.classify_document
    real_extract = extractor.extract_document_identity_concepts

    def classify(*args, **kwargs):
        calls["classify"] += 1
        return real_classify(*args, **kwargs)

    def extract(*args, **kwargs):
        calls["extract"] += 1
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(backfill.document_class_affinity, "classify_document", classify)
    monkeypatch.setattr(backfill.extractor, "extract_document_identity_concepts", extract)
    backfill.run_knowledge_backfill(db_path)
    assert calls == {"classify": 3, "extract": 3}


def test_dry_run_report_json_is_written_only_when_asked(tmp_path):
    db_path = index_database(tmp_path)
    target = tmp_path / "report.json"
    assert backfill.main(["--db", str(db_path)]) == 0
    assert not target.exists()
    assert backfill.main(["--db", str(db_path), "--report-json", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry-run"
    assert payload["documents_scanned"] == 3


# --- CLI safety -----------------------------------------------------------


def test_db_argument_is_required():
    with pytest.raises(SystemExit):
        backfill.build_parser().parse_args([])


def test_parser_has_no_default_database():
    args = backfill.build_parser().parse_args(["--db", "/tmp/x.sqlite3"])
    assert args.db == "/tmp/x.sqlite3"
    assert args.write is False
    assert args.restart is False
    assert args.batch_size == backfill.DEFAULT_BATCH_SIZE


def test_missing_database_fails_without_creating_it(tmp_path):
    missing = tmp_path / "absent.sqlite3"
    with pytest.raises(backfill.BackfillError):
        backfill.run_knowledge_backfill(missing)
    assert not missing.exists()


def test_missing_database_in_write_mode_also_refuses(tmp_path):
    missing = tmp_path / "absent.sqlite3"
    with pytest.raises(backfill.BackfillError):
        backfill.run_knowledge_backfill(missing, write=True)
    assert not missing.exists()


def test_cli_missing_database_returns_error_code(tmp_path, capsys):
    assert backfill.main(["--db", str(tmp_path / "absent.sqlite3")]) == 2
    assert "refused" in capsys.readouterr().err


def test_database_without_documents_table_is_refused(tmp_path):
    db_path = tmp_path / "empty.sqlite3"
    sqlite3.connect(db_path).close()
    with pytest.raises(backfill.BackfillError):
        backfill.run_knowledge_backfill(db_path)


def test_batch_size_must_be_positive(tmp_path):
    db_path = index_database(tmp_path)
    for bad in (0, -1):
        with pytest.raises(backfill.BackfillError):
            backfill.run_knowledge_backfill(db_path, batch_size=bad)


def test_restart_requires_write_mode(tmp_path):
    db_path = index_database(tmp_path)
    with pytest.raises(backfill.BackfillError):
        backfill.run_knowledge_backfill(db_path, restart=True)


# --- write mode -----------------------------------------------------------


def test_write_creates_knowledge_schema_and_state(tmp_path):
    db_path = index_database(tmp_path)
    report = backfill.run_knowledge_backfill(db_path, write=True)
    assert report.mode == "write"
    assert set(knowledge.KNOWLEDGE_TABLES) <= tables(db_path)
    assert backfill.BACKFILL_STATE_TABLE in tables(db_path)
    assert evidence_count(db_path) == report.evidence_rows


def test_write_requires_foreign_keys(tmp_path, monkeypatch):
    """A database that will not enable foreign keys must abort before any write."""
    db_path = index_database(tmp_path)

    class NoForeignKeys:
        """Proxies a real connection but reports foreign keys as unavailable."""

        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args):
            if isinstance(sql, str) and sql.strip() == "PRAGMA foreign_keys":
                return self._inner.execute("SELECT 0")
            return self._inner.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    real_connect = sqlite3.connect
    monkeypatch.setattr(
        backfill.sqlite3, "connect",
        lambda *a, **kw: NoForeignKeys(real_connect(*a, **kw)),
    )
    with pytest.raises(backfill.BackfillError, match="foreign_keys"):
        backfill.run_knowledge_backfill(db_path, write=True)
    assert set(knowledge.KNOWLEDGE_TABLES).isdisjoint(tables(db_path))


def test_write_matches_the_dry_run_counts(tmp_path):
    db_path = index_database(tmp_path, corpus(25))
    dry = backfill.run_knowledge_backfill(db_path)
    written = backfill.run_knowledge_backfill(db_path, write=True)
    assert written.documents_scanned == dry.documents_scanned
    assert written.evidence_rows == dry.evidence_rows
    assert written.document_concept_rows == dry.document_concept_rows
    assert written.concepts_per_document == dry.concepts_per_document


def test_document_concept_rows_match_the_projection(tmp_path):
    db_path = index_database(tmp_path, corpus(12))
    report = backfill.run_knowledge_backfill(db_path, write=True)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        actual = int(connection.execute(
            "SELECT count(*) FROM document_concepts").fetchone()[0])
    finally:
        connection.close()
    assert actual == report.document_concept_rows


def test_single_batch_commits_once(tmp_path):
    db_path = index_database(tmp_path, corpus(5))
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=200)
    assert report.batches_committed == 1
    assert report.complete is True


def test_multiple_batches_commit_separately(tmp_path):
    db_path = index_database(tmp_path, corpus(10))
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    # 3+3+3+1. The final empty query commits the 'complete' status but moves no
    # document, so it is deliberately not counted as a batch.
    assert report.batches_committed == 4
    assert report.documents_scanned == 10
    assert report.complete is True
    assert state_of(db_path).status == "complete"


def test_write_is_idempotent(tmp_path):
    db_path = index_database(tmp_path, corpus(8))
    first = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    rows_after_first = evidence_count(db_path)
    second = backfill.run_knowledge_backfill(db_path, write=True, restart=True,
                                             batch_size=3)
    assert evidence_count(db_path) == rows_after_first
    assert second.evidence_rows == first.evidence_rows


def test_completed_run_is_reported_not_repeated(tmp_path):
    db_path = index_database(tmp_path, corpus(6))
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    again = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    assert again.complete is True
    assert again.documents_scanned == 0
    assert again.batches_committed == 0


def test_is_knowledge_backfill_complete_helper(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    connection = sqlite3.connect(db_path)
    try:
        assert backfill.is_knowledge_backfill_complete(connection) is False
    finally:
        connection.close()
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    connection = sqlite3.connect(db_path)
    try:
        assert backfill.is_knowledge_backfill_complete(connection) is True
    finally:
        connection.close()


def test_completion_records_cursor_and_timestamp(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    state = state_of(db_path)
    assert state.status == "complete"
    assert state.last_document_id == state.max_document_id == 4
    assert state.completed_at is not None
    assert report.end_cursor == 4


# --- failure, cursor discipline, resume ----------------------------------


def _fail_on_document(monkeypatch, failing_id: int):
    """Make refresh_document_knowledge blow up on exactly one document id."""
    real = knowledge.refresh_document_knowledge

    def flaky(connection, document_id, *args, **kwargs):
        if document_id == failing_id:
            raise RuntimeError(f"synthetic failure on document {failing_id}")
        return real(connection, document_id, *args, **kwargs)

    monkeypatch.setattr(backfill.knowledge, "refresh_document_knowledge", flaky)


def test_failing_batch_rolls_back_and_stops(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(9))
    _fail_on_document(monkeypatch, 5)
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    assert report.errors, "a failing batch must be reported"
    assert report.complete is False
    assert state_of(db_path).status == "running"


def test_previous_batches_survive_a_later_failure(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(9))
    _fail_on_document(monkeypatch, 5)
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    # Documents 1-3 committed; the batch containing 5 rolled back entirely.
    assert report.documents_scanned == 3
    assert state_of(db_path).last_document_id == 3
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        touched = {r[0] for r in connection.execute(
            "SELECT DISTINCT document_id FROM concept_evidence")}
    finally:
        connection.close()
    assert touched == {1, 2, 3}


def test_cursor_never_advances_past_a_rolled_back_batch(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(9))
    _fail_on_document(monkeypatch, 4)
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    assert state_of(db_path).last_document_id == 3


def test_resume_starts_from_the_last_committed_cursor(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(9))
    _fail_on_document(monkeypatch, 5)
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    monkeypatch.undo()
    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    assert resumed.start_cursor == 3
    assert resumed.documents_scanned == 6
    assert resumed.complete is True
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        touched = {r[0] for r in connection.execute(
            "SELECT DISTINCT document_id FROM concept_evidence")}
    finally:
        connection.close()
    assert touched == set(range(1, 10))


def test_resume_reuses_the_original_high_water_mark(tmp_path):
    db_path = index_database(tmp_path, corpus(6))
    stop = Stop(after=1)
    first = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2,
                                            stop_event=stop)
    assert first.stopped is True
    horizon = state_of(db_path).max_document_id
    assert horizon == 6
    # Indexing adds documents after the horizon was minted.
    connection = sqlite3.connect(db_path)
    for document_id, name, rel in corpus(4, start=7):
        _insert(connection, document_id, name, rel)
    connection.commit()
    connection.close()
    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    assert resumed.max_document_id == horizon, "resume must not mint a new horizon"
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        touched = {r[0] for r in connection.execute(
            "SELECT DISTINCT document_id FROM concept_evidence")}
    finally:
        connection.close()
    assert touched == set(range(1, 7)), "documents above the horizon stay untouched"


def test_documents_above_the_horizon_are_not_processed(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    connection = sqlite3.connect(db_path)
    for document_id, name, rel in corpus(3, start=5):
        _insert(connection, document_id, name, rel)
    connection.commit()
    connection.close()
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    assert report.complete is True
    assert report.documents_scanned == 0
    assert report.max_document_id == 4


def test_drift_inside_the_horizon_is_warned_about(tmp_path):
    db_path = index_database(tmp_path, corpus(6))
    stop = Stop(after=1)
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2, stop_event=stop)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("DELETE FROM documents WHERE id=6")
    connection.commit()
    connection.close()
    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    assert resumed.drift_warnings, "a shrinking corpus must be reported"


# --- restart -------------------------------------------------------------


def test_restart_resets_cursor_and_takes_a_new_horizon(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    connection = sqlite3.connect(db_path)
    for document_id, name, rel in corpus(2, start=5):
        _insert(connection, document_id, name, rel)
    connection.commit()
    connection.close()
    report = backfill.run_knowledge_backfill(db_path, write=True, restart=True,
                                             batch_size=2)
    assert report.restarted is True
    assert report.start_cursor == 0
    assert report.max_document_id == 6
    assert report.total_documents_snapshot == 6
    assert report.documents_scanned == 6
    assert state_of(db_path).status == "complete"


def test_restart_does_not_duplicate_evidence(tmp_path):
    db_path = index_database(tmp_path, corpus(7))
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    before = evidence_count(db_path)
    backfill.run_knowledge_backfill(db_path, write=True, restart=True, batch_size=3)
    assert evidence_count(db_path) == before
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        duplicates = connection.execute(
            "SELECT count(*) FROM (SELECT document_id,term_id,source_type,source_ref"
            " FROM concept_evidence GROUP BY 1,2,3,4 HAVING count(*)>1)"
        ).fetchone()[0]
    finally:
        connection.close()
    assert duplicates == 0


def test_restart_keeps_knowledge_tables_rather_than_dropping_them(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    backfill.run_knowledge_backfill(db_path, write=True, restart=True, batch_size=2)
    assert set(knowledge.KNOWLEDGE_TABLES) <= tables(db_path)


# --- stop / interrupt ----------------------------------------------------


def test_stop_between_batches_leaves_a_consistent_cursor(tmp_path):
    db_path = index_database(tmp_path, corpus(10))
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2,
                                             stop_event=Stop(after=2))
    assert report.stopped is True
    assert report.complete is False
    state = state_of(db_path)
    assert state.status == "running"
    assert state.last_document_id == report.end_cursor
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        touched = {r[0] for r in connection.execute(
            "SELECT DISTINCT document_id FROM concept_evidence")}
    finally:
        connection.close()
    assert touched == set(range(1, state.last_document_id + 1)), "no half-written batch"


def test_stop_then_resume_finishes_the_corpus(tmp_path):
    db_path = index_database(tmp_path, corpus(10))
    stopped = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2,
                                              stop_event=Stop(after=2))
    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2)
    assert resumed.start_cursor == stopped.end_cursor
    assert resumed.complete is True
    assert stopped.documents_scanned + resumed.documents_scanned == 10
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        touched = {r[0] for r in connection.execute(
            "SELECT DISTINCT document_id FROM concept_evidence")}
    finally:
        connection.close()
    assert touched == set(range(1, 11))


def test_stop_before_the_first_batch_writes_nothing(tmp_path):
    db_path = index_database(tmp_path, corpus(5))
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=2,
                                             stop_event=Stop(after=0))
    assert report.stopped is True
    assert report.documents_scanned == 0
    assert evidence_count(db_path) == 0
    assert state_of(db_path).last_document_id == 0


def test_dry_run_honours_stop(tmp_path):
    db_path = index_database(tmp_path, corpus(10))
    report = backfill.run_knowledge_backfill(db_path, stop_event=Stop(after=1),
                                             batch_size=2)
    assert report.stopped is True
    assert report.complete is False
    assert report.documents_scanned < 10


def test_threading_event_is_an_accepted_stop_event(tmp_path):
    db_path = index_database(tmp_path, corpus(4))
    event = threading.Event()
    event.set()
    report = backfill.run_knowledge_backfill(db_path, write=True, stop_event=event)
    assert report.stopped is True
    assert report.documents_scanned == 0


def test_keyboard_interrupt_keeps_earlier_batches_and_stays_resumable(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(9))
    real = knowledge.refresh_document_knowledge

    def interrupting(connection, document_id, *args, **kwargs):
        if document_id == 5:
            raise KeyboardInterrupt
        return real(connection, document_id, *args, **kwargs)

    monkeypatch.setattr(backfill.knowledge, "refresh_document_knowledge", interrupting)
    report = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    assert report.interrupted is True
    assert report.stopped is True
    assert report.end_cursor == 3
    assert state_of(db_path).last_document_id == 3
    monkeypatch.undo()
    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=3)
    assert resumed.complete is True
    assert resumed.start_cursor == 3


def test_cli_reports_interrupt_exit_code(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(4))

    def interrupted(*args, **kwargs):
        return backfill.BackfillReport(mode="write", database=str(db_path),
                                       interrupted=True, stopped=True)

    monkeypatch.setattr(backfill, "run_knowledge_backfill", interrupted)
    assert backfill.main(["--db", str(db_path), "--write"]) == 130


def test_cli_reports_batch_error_exit_code(tmp_path, monkeypatch):
    db_path = index_database(tmp_path, corpus(4))

    def failed(*args, **kwargs):
        return backfill.BackfillReport(mode="write", database=str(db_path),
                                       errors=["boom"])

    monkeypatch.setattr(backfill, "run_knowledge_backfill", failed)
    assert backfill.main(["--db", str(db_path), "--write"]) == 1


# --- index lock ----------------------------------------------------------


def test_write_refuses_while_the_index_lock_is_held(tmp_path):
    db_path = index_database(tmp_path, corpus(3))
    lock_path = db_path.parent / backfill._INDEX_LOCK_NAME
    handle = lock_path.open("a+")
    try:
        backfill.fcntl.flock(handle, backfill.fcntl.LOCK_EX | backfill.fcntl.LOCK_NB)
        with pytest.raises(backfill.BackfillLocked):
            backfill.run_knowledge_backfill(db_path, write=True)
    finally:
        backfill.fcntl.flock(handle, backfill.fcntl.LOCK_UN)
        handle.close()
    assert evidence_count(db_path) if backfill.BACKFILL_STATE_TABLE in tables(db_path) else True


def test_lock_name_matches_the_indexer(tmp_path):
    source = (Path(__file__).resolve().parent.parent / "ai_search.py").read_text(
        encoding="utf-8")
    assert f'"{backfill._INDEX_LOCK_NAME}"' in source, (
        "the backfill lock file must be the same one ai_search.sync() takes"
    )


def test_dry_run_does_not_need_the_index_lock(tmp_path):
    db_path = index_database(tmp_path, corpus(3))
    lock_path = db_path.parent / backfill._INDEX_LOCK_NAME
    handle = lock_path.open("a+")
    try:
        backfill.fcntl.flock(handle, backfill.fcntl.LOCK_EX | backfill.fcntl.LOCK_NB)
        report = backfill.run_knowledge_backfill(db_path)
    finally:
        backfill.fcntl.flock(handle, backfill.fcntl.LOCK_UN)
        handle.close()
    assert report.documents_scanned == 3


# --- isolation: a maintenance tool must stay out of the runtime ----------


RUNTIME_MODULES = (
    "ai_search.py", "app.py", "query_expansion.py", "drawing_intent_ranking.py",
    "document_class_affinity.py", "ai_search_config.py", "diagnostics.py",
    "construction_knowledge.py", "construction_concept_extractor.py",
)


def test_no_runtime_module_imports_the_backfill_tool():
    root = Path(__file__).resolve().parent.parent
    offenders = [
        module.name for module in sorted(root.glob("*.py"))
        if module.name != "construction_knowledge_backfill.py"
        and "construction_knowledge_backfill" in module.read_text(encoding="utf-8")
    ]
    assert offenders == [], (
        f"the backfill is an explicitly invoked maintenance tool: {offenders}"
    )


def test_backfill_state_table_is_not_part_of_the_knowledge_graph():
    assert backfill.BACKFILL_STATE_TABLE not in knowledge.KNOWLEDGE_TABLES


def test_feature_flag_stays_off():
    import ai_search_config
    assert ai_search_config.CONSTRUCTION_KNOWLEDGE_ENABLED is False


def test_backfill_imports_no_search_or_model_stack():
    """Asserted on the parsed import list, so prose in the docstring cannot fool it."""
    module = ast.parse(BACKFILL_SOURCE)
    imported = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "argparse", "collections", "contextlib", "fcntl", "json", "sqlite3",
        "sys", "unicodedata", "dataclasses", "pathlib", "__future__",
        "construction_concept_extractor", "construction_knowledge",
        "document_class_affinity",
    }
    assert imported <= allowed, f"unexpected imports: {sorted(imported - allowed)}"
    for forbidden in ("ai_search", "app", "query_expansion", "lancedb",
                      "sentence_transformers", "ollama", "torch", "numpy"):
        assert forbidden not in imported


SQL_START = ("SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "PRAGMA",
             "BEGIN", "COMMIT", "ROLLBACK", "ALTER", "DROP")
TABLE_REFERENCE = re.compile(
    r"\b(?:FROM|INTO|UPDATE|TABLE)\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-z_][a-z_0-9]*)",
    re.IGNORECASE,
)
# "DO UPDATE SET" would otherwise read as a table called SET.
SQL_KEYWORDS = {"set", "select", "values", "where", "if"}


def _resolve(part) -> str:
    """Literal text of one f-string part, with module constants substituted.

    Substituting rather than dropping matters: "UPDATE {BACKFILL_STATE_TABLE} SET"
    would otherwise read as "UPDATE SET" and the table name would vanish from the
    statement this test exists to inspect.
    """
    if isinstance(part, ast.Constant) and isinstance(part.value, str):
        return part.value
    if isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name):
        return str(getattr(backfill, part.value.id, "UNRESOLVED_PLACEHOLDER"))
    return "UNRESOLVED_PLACEHOLDER"


def sql_literals(source: str) -> list[str]:
    """Every string literal in `source` that is actually a SQL statement.

    Keyword matching is case SENSITIVE because this module writes SQL keywords in
    upper case; that alone separates a query from a docstring beginning "Create
    the maintenance state table". f-strings are assembled as a whole and their
    child literals are not visited again, so no statement is counted twice or as
    a fragment.
    """
    found, pending = [], [ast.parse(source)]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.JoinedStr):
            text = "".join(_resolve(part) for part in node.values).strip()
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()
        else:
            pending.extend(ast.iter_child_nodes(node))
            continue
        if text.startswith(SQL_START):
            found.append(text)
    return found


def test_backfill_queries_only_documents_and_its_own_state():
    """Every SQL statement must name documents, a knowledge table, or the state."""
    statements = sql_literals(BACKFILL_SOURCE)
    assert statements, "no SQL found; the parser is broken, not the module"
    allowed = {"documents", backfill.BACKFILL_STATE_TABLE, "sqlite_master",
               *knowledge.KNOWLEDGE_TABLES}
    referenced = {
        match.group(1)
        for statement in statements
        for match in TABLE_REFERENCE.finditer(statement)
        if match.group(1).lower() not in SQL_KEYWORDS
    }
    assert "documents" in referenced
    assert referenced <= allowed, f"unexpected tables: {sorted(referenced - allowed)}"
    assert not any("chunk" in table for table in referenced)


def test_backfill_never_writes_to_documents():
    """The tool is read-only with respect to the index itself."""
    for statement in sql_literals(BACKFILL_SOURCE):
        head = statement.upper()
        if head.startswith(("INSERT", "UPDATE", "DELETE", "ALTER", "DROP")):
            assert "documents" not in statement.split("--")[0].lower().replace(
                "document_id", "").replace("document_count", "").replace(
                "document_concepts", ""), f"mutates documents: {statement[:70]}"
