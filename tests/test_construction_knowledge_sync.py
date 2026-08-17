"""PR9.8.2 — knowledge lifecycle inside sync(), plus the zero-search-impact guard.

Runs on tmp_path only: no production database, no Ollama, no real embeddings, no
project indexation. The feature flag is OFF by default and every test that needs
it ON patches `ai_search.CONSTRUCTION_KNOWLEDGE_ENABLED`, the same mechanism the
other flag tests in this suite use.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import sqlite3
from pathlib import Path

import pytest

import ai_search
import ai_search_config
import construction_concept_extractor as ex
import construction_knowledge as ck

DRAWING_NAME = "Vykres_tvar_stropu_3.PP.txt"
DRAWING_DIR = "01_Statika"
KD_NAME = "260728_KD_zapis.txt"
# Body text that mentions every identity term of the drawing. It must never
# become identity for this document (the measured PR9.8.2 failure mode).
KD_BODY = (
    "Zápis z kontrolního dne. monolit výkres tvar strop statika 3.PP "
    "bednění betonáž železobeton výztuž sloupu půdorys řez detail schéma"
)


class FakeEmbeddings:
    """Deterministic stand-in; also counts how often the indexer embedded."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * 8
            for token in re.findall(r"\w+", (text or "").casefold()):
                digest = hashlib.sha256(token[:6].encode()).digest()
                vector = [a + (b / 127.5 - 1.0) for a, b in zip(vector, digest[:8])]
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "Projekt"
    (root / DRAWING_DIR).mkdir(parents=True)
    return root, tmp_path / "index.sqlite3", tmp_path / "lance"


@pytest.fixture
def knowledge_on(monkeypatch):
    monkeypatch.setattr(ai_search, "CONSTRUCTION_KNOWLEDGE_ENABLED", True)


def counting_refresh(monkeypatch) -> list[int]:
    """Wrap the production helper so calls can be counted without disabling it."""
    calls: list[int] = []
    original = ai_search.refresh_knowledge

    def wrapper(con, document_id, path, root):
        calls.append(document_id)
        return original(con, document_id, path, root)

    monkeypatch.setattr(ai_search, "refresh_knowledge", wrapper)
    return calls


def count_deletes(monkeypatch) -> dict[str, int]:
    """Count the delete half of delete/recompute/insert without disabling it.

    Row ids cannot prove this: an INTEGER PRIMARY KEY without AUTOINCREMENT
    reuses the freed rowids, so a delete-then-insert of five rows yields ids
    1..5 again and looks identical to an upsert.
    """
    counts = {"evidence": 0, "concepts": 0}
    delete_evidence = ck.delete_document_evidence
    delete_concepts = ck.delete_document_concepts

    def wrap(key, original):
        def wrapper(connection, document_id):
            counts[key] += 1
            return original(connection, document_id)
        return wrapper

    monkeypatch.setattr(ck, "delete_document_evidence", wrap("evidence", delete_evidence))
    monkeypatch.setattr(ck, "delete_document_concepts", wrap("concepts", delete_concepts))
    return counts


def knowledge_rows(db: Path) -> list[tuple]:
    con = sqlite3.connect(db)
    try:
        return con.execute(
            "SELECT d.name,t.canonical_text,e.source_type,e.source_ref"
            " FROM concept_evidence e"
            " JOIN construction_terms t ON t.id=e.term_id"
            " JOIN documents d ON d.id=e.document_id ORDER BY 1,2,3,4"
        ).fetchall()
    finally:
        con.close()


def terms_for(db: Path, name: str) -> set[str]:
    return {row[1] for row in knowledge_rows(db) if row[0] == name}


def evidence_ids(db: Path) -> set[int]:
    con = sqlite3.connect(db)
    try:
        return {row[0] for row in con.execute("SELECT id FROM concept_evidence")}
    finally:
        con.close()


def table_names(db: Path) -> set[str]:
    con = sqlite3.connect(db)
    try:
        return {row[0] for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def write_drawing(root: Path, text: str = "tvar stropu nad 3.PP monolitická deska") -> Path:
    path = root / DRAWING_DIR / DRAWING_NAME
    path.write_text(text, encoding="utf-8")
    return path


# --- flag default ------------------------------------------------------------


def test_flag_default_is_off():
    assert ai_search_config.CONSTRUCTION_KNOWLEDGE_ENABLED is False
    assert ai_search.CONSTRUCTION_KNOWLEDGE_ENABLED is False


# --- A) NEW ------------------------------------------------------------------


def test_new_document_gets_identity_evidence(runtime, knowledge_on):
    root, db, lance = runtime
    write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)


def test_new_document_projection_is_derived_from_evidence(runtime, knowledge_on):
    root, db, lance = runtime
    write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    con = sqlite3.connect(db)
    try:
        assert con.execute(
            "SELECT count(*) FROM document_concepts c WHERE NOT EXISTS"
            " (SELECT 1 FROM concept_evidence e WHERE e.document_id=c.document_id"
            "  AND e.term_id=c.term_id)").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM document_concepts").fetchone()[0] > 0
    finally:
        con.close()


def test_kd_minutes_body_does_not_become_drawing_identity(runtime, knowledge_on):
    """THE acceptance invariant: identity comes from name/path/class, not body."""
    root, db, lance = runtime
    write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    ai_search.sync(root, db, lance, FakeEmbeddings())

    kd_terms = terms_for(db, KD_NAME)
    assert kd_terms == {"MINUTES"}
    assert kd_terms.isdisjoint({"DRAWING", "tvar", "strop", "monolit", "statika", "3.PP"})
    assert {"DRAWING", "tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)

    # The KD body really is indexed and really does contain those words.
    con = sqlite3.connect(db)
    try:
        body = con.execute(
            "SELECT c.text FROM chunks c JOIN documents d ON d.id=c.document_id"
            " WHERE d.name=?", (KD_NAME,)).fetchone()[0]
    finally:
        con.close()
    for word in ("monolit", "tvar", "strop", "statika"):
        assert word in body.casefold()


def test_no_evidence_row_has_a_body_or_heading_source(runtime, knowledge_on):
    root, db, lance = runtime
    write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    ai_search.sync(root, db, lance, FakeEmbeddings())
    sources = {row[2] for row in knowledge_rows(db)}
    assert sources <= {ex.SOURCE_FILENAME, ex.SOURCE_PATH, ex.SOURCE_DOCUMENT_CLASS}
    assert sources.isdisjoint({"body", "heading"})


# --- B) UNCHANGED ------------------------------------------------------------


def test_unchanged_document_does_not_rerun_the_writer(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    calls = counting_refresh(monkeypatch)
    first = ai_search.sync(root, db, lance, FakeEmbeddings())
    assert first["added"] == 1
    assert len(calls) == 1

    before_ids = evidence_ids(db)
    second = ai_search.sync(root, db, lance, FakeEmbeddings())
    assert second["unchanged"] == 1
    assert len(calls) == 1, "an unchanged document must not delete and reinsert evidence"
    assert evidence_ids(db) == before_ids


# --- C) UPDATED --------------------------------------------------------------


def test_updated_document_deletes_recomputes_and_inserts(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    before_terms, before_count = terms_for(db, DRAWING_NAME), len(evidence_ids(db))

    deletes = count_deletes(monkeypatch)
    path.write_text("jiny obsah tvaru stropu nad 3.PP", encoding="utf-8")
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["changed"] == 1
    # Delete-then-insert, not upsert: both projections are cleared first.
    assert deletes == {"evidence": 1, "concepts": 1}
    assert terms_for(db, DRAWING_NAME) == before_terms
    assert len(evidence_ids(db)) == before_count, "evidence must not accumulate"


def test_updated_document_with_changed_identity_drops_the_stale_terms(runtime, knowledge_on):
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert {"tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)

    renamed = path.with_name("Vykres_vyztuze_sloupu_2.NP.txt")
    path.replace(renamed)
    renamed.write_text("uplne jiny obsah dokumentu", encoding="utf-8")
    ai_search.sync(root, db, lance, FakeEmbeddings())

    fresh = terms_for(db, renamed.name)
    assert {"DRAWING", "statika", "výztuž", "sloup", "2.NP"} <= fresh
    assert fresh.isdisjoint({"tvar", "strop", "3.PP"})
    assert terms_for(db, DRAWING_NAME) == set()


# --- D) RENAME ---------------------------------------------------------------


def test_rename_refreshes_filename_and_path_evidence(runtime, knowledge_on):
    """Content and chunks are untouched, but the identity source moved."""
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)

    archive = root / "02_archiv"
    archive.mkdir()
    target = archive / "Vykres_jiny.txt"
    path.rename(target)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["renamed"] == 1
    assert terms_for(db, DRAWING_NAME) == set()
    fresh = terms_for(db, target.name)
    # The class identity survives the move and is recreated by the refresh.
    assert fresh == {"DRAWING"}
    assert fresh.isdisjoint({"statika", "tvar", "strop", "3.PP"})


def test_rename_does_not_leave_orphan_evidence(runtime, knowledge_on):
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    archive = root / "02_archiv"
    archive.mkdir()
    path.rename(archive / "Vykres_jiny.txt")
    ai_search.sync(root, db, lance, FakeEmbeddings())
    con = sqlite3.connect(db)
    try:
        assert con.execute(
            "SELECT count(*) FROM concept_evidence e WHERE NOT EXISTS"
            " (SELECT 1 FROM documents d WHERE d.id=e.document_id)").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
    finally:
        con.close()


def test_rename_runs_the_writer_even_though_chunks_are_reused(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    calls = counting_refresh(monkeypatch)
    archive = root / "02_archiv"
    archive.mkdir()
    path.rename(archive / "Vykres_jiny.txt")
    embeddings = FakeEmbeddings()
    ai_search.sync(root, db, lance, embeddings)
    assert len(calls) == 1
    assert embeddings.calls == 0, "a rename must still not re-embed"


# --- E) / F) EMPTY EXTRACT ---------------------------------------------------


def test_empty_extract_new_document_gets_identity_without_embedding(runtime, knowledge_on):
    root, db, lance = runtime
    (root / DRAWING_DIR / DRAWING_NAME).write_text("", encoding="utf-8")
    embeddings = FakeEmbeddings()
    result = ai_search.sync(root, db, lance, embeddings)

    assert result["empty"] == 1
    assert result["added"] == 0
    assert embeddings.calls == 0
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    finally:
        con.close()


def test_empty_extract_update_refreshes_identity(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    path = root / DRAWING_DIR / DRAWING_NAME
    path.write_text("", encoding="utf-8")
    ai_search.sync(root, db, lance, FakeEmbeddings())
    before_count = len(evidence_ids(db))
    assert before_count

    deletes = count_deletes(monkeypatch)
    stat = path.stat()
    os.utime(path, (stat.st_atime + 120, stat.st_mtime + 120))
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["empty"] == 1
    assert deletes == {"evidence": 1, "concepts": 1}
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= terms_for(db, DRAWING_NAME)
    assert len(evidence_ids(db)) == before_count


def test_empty_extract_lifecycle_is_unchanged_when_the_flag_is_off(runtime):
    root, db, lance = runtime
    (root / DRAWING_DIR / DRAWING_NAME).write_text("", encoding="utf-8")
    embeddings = FakeEmbeddings()
    result = ai_search.sync(root, db, lance, embeddings)
    assert result["empty"] == 1
    assert result["added"] == 0
    assert embeddings.calls == 0
    assert "concept_evidence" not in table_names(db)


# --- G) flag OFF -------------------------------------------------------------


def test_flag_off_writes_no_knowledge_and_creates_no_schema(runtime, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    calls = counting_refresh(monkeypatch)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["added"] == 2
    assert calls == []
    assert table_names(db).isdisjoint(set(ck.KNOWLEDGE_TABLES))


def test_flag_off_then_on_backfills_nothing_for_unchanged_documents(runtime, monkeypatch):
    """PR9.8.2 has no backfill: an already-indexed document stays without knowledge."""
    root, db, lance = runtime
    write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert "concept_evidence" not in table_names(db)

    monkeypatch.setattr(ai_search, "CONSTRUCTION_KNOWLEDGE_ENABLED", True)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())
    assert result["unchanged"] == 1
    assert "concept_evidence" in table_names(db), "schema init is per run, not per document"
    assert knowledge_rows(db) == []


def test_schema_is_initialized_once_per_run(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    calls = []
    original = ck.ensure_knowledge_schema
    monkeypatch.setattr(
        ck, "ensure_knowledge_schema",
        lambda con: (calls.append(1), original(con))[1],
    )
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert len(calls) == 1


# --- H) writer failure ------------------------------------------------------


def boom(con, document_id, path, root):
    raise RuntimeError("knowledge writer failed")


class FailingLanceTable:
    """A non-knowledge failure inside the same document transaction."""

    version = 1

    def delete(self, *args, **kwargs):
        return None

    def add(self, *args, **kwargs):
        raise RuntimeError("lance add failed")

    def checkout(self, *args, **kwargs):
        return None

    def restore(self):
        return None

    def checkout_latest(self):
        return None


def test_writer_failure_rolls_the_whole_document_back(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    monkeypatch.setattr(ai_search, "refresh_knowledge", boom)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["errors"] == 1
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM concept_evidence").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM document_concepts").fetchone()[0] == 0
        assert con.execute(
            "SELECT status FROM index_status LIMIT 1").fetchone()[0] == "CHYBA"
    finally:
        con.close()


def test_writer_failure_is_not_silently_ignored(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    monkeypatch.setattr(ai_search, "refresh_knowledge", boom)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["errors"] == 2
    assert knowledge_rows(db) == []
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert {row[0] for row in con.execute("SELECT status FROM index_status")} == {"CHYBA"}
    finally:
        con.close()


def test_in_transaction_failure_leaves_the_added_counter_inflated(runtime, monkeypatch):
    """Pins pre-existing sync() behaviour, not something PR9.8.2 introduced.

    counts["added"] is incremented before the documents INSERT is committed, so
    ANY exception raised later inside that transaction reports added=1 alongside
    errors=1 while the database itself rolls back cleanly. Demonstrated here with
    a LanceDB failure and the knowledge flag OFF; the knowledge writer sits in the
    same window and behaves identically.
    """
    root, db, lance = runtime
    write_drawing(root)
    monkeypatch.setattr(ai_search, "lance_table", lambda *a, **k: FailingLanceTable())
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["errors"] == 1
    assert result["added"] == 1, "counter is not rolled back (pre-existing)"
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
    finally:
        con.close()


def test_knowledge_writer_failure_matches_that_same_counter_behaviour(runtime, knowledge_on, monkeypatch):
    root, db, lance = runtime
    write_drawing(root)
    monkeypatch.setattr(ai_search, "refresh_knowledge", boom)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())
    assert (result["errors"], result["added"]) == (1, 1)


def test_writer_failure_on_rename_keeps_the_index_consistent(runtime, knowledge_on, monkeypatch):
    """The rename transaction rolls back, so the old path stays confirmed-missing.

    sync() then removes that document in the removal phase and the knowledge
    cascades away with it. No half-state and no orphan evidence; the document is
    re-indexed on the next run. This is the existing behaviour of any failure in
    the rename transaction, knowledge or not.
    """
    root, db, lance = runtime
    path = write_drawing(root)
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert terms_for(db, DRAWING_NAME)

    archive = root / "02_archiv"
    archive.mkdir()
    path.rename(archive / "Vykres_jiny.txt")
    monkeypatch.setattr(ai_search, "refresh_knowledge", boom)
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["errors"] == 1
    assert result["renamed"] == 0
    assert result["removed"] == 1
    assert knowledge_rows(db) == []
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM concept_evidence").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM document_concepts").fetchone()[0] == 0
    finally:
        con.close()


# --- delete / FK cascade ----------------------------------------------------


def test_removing_a_document_cascades_its_knowledge_away(runtime, knowledge_on):
    root, db, lance = runtime
    path = write_drawing(root)
    (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
    ai_search.sync(root, db, lance, FakeEmbeddings())
    assert terms_for(db, DRAWING_NAME)

    path.unlink()
    result = ai_search.sync(root, db, lance, FakeEmbeddings())

    assert result["removed"] == 1
    assert terms_for(db, DRAWING_NAME) == set()
    con = sqlite3.connect(db)
    try:
        assert con.execute(
            "SELECT count(*) FROM concept_evidence e WHERE NOT EXISTS"
            " (SELECT 1 FROM documents d WHERE d.id=e.document_id)").fetchone()[0] == 0
        assert con.execute(
            "SELECT count(*) FROM document_concepts c WHERE NOT EXISTS"
            " (SELECT 1 FROM documents d WHERE d.id=c.document_id)").fetchone()[0] == 0
    finally:
        con.close()


# --- zero search impact -----------------------------------------------------


SEARCH_SIDE_MODULES = (
    "query_expansion.py",
    "drawing_intent_ranking.py",
    "document_class_affinity.py",
    "metadata_rerank.py",
    "family_revision_rerank.py",
    "drawing_navigation.py",
    "drawing_local_evidence.py",
    "context_packing.py",
    "entity_hints.py",
    "auxiliary_term_coverage.py",
    "revision_ranking.py",
    "revision_recall.py",
    "query_facets.py",
    "answer_intent.py",
    "evidence.py",
    "evidence_runtime.py",
    "document_state.py",
    "old_revision_guard.py",
    "entity_match_bonus.py",
    "intent_requirements.py",
    "ui_services.py",
)
KNOWLEDGE_NAMES = ("construction_knowledge", "construction_concept_extractor")


@pytest.mark.parametrize("module_name", SEARCH_SIDE_MODULES)
def test_search_side_module_does_not_reference_the_knowledge_layer(module_name):
    source = (Path(ai_search.__file__).parent / module_name).read_text(encoding="utf-8")
    for name in KNOWLEDGE_NAMES:
        assert name not in source, f"{module_name} must not read the knowledge layer"


@pytest.mark.parametrize("function_name", ["search", "answer"])
def test_retrieval_functions_do_not_touch_the_knowledge_layer(function_name):
    source = inspect.getsource(getattr(ai_search, function_name))
    for name in KNOWLEDGE_NAMES + ("CONSTRUCTION_KNOWLEDGE_ENABLED", "refresh_knowledge"):
        assert name not in source, f"{function_name}() must stay knowledge-free"


def test_knowledge_layer_is_only_reachable_from_sync():
    sync_source = inspect.getsource(ai_search.sync)
    assert "CONSTRUCTION_KNOWLEDGE_ENABLED" in sync_source
    assert "construction_knowledge.ensure_knowledge_schema" in sync_source


def test_query_expansion_floor_pattern_was_not_modified():
    """PR9.8.2 fixes the floor regex only inside the knowledge extractor."""
    import query_expansion

    assert query_expansion._FLOOR_PP_PATTERN.pattern == r"(?<!\w)(\d+)\s*\.?\s*pp(?!\w)"
    assert ex._FLOOR.pattern != query_expansion._FLOOR_PP_PATTERN.pattern


def test_search_results_are_identical_with_the_flag_on_and_off(tmp_path, monkeypatch):
    """The layer is write-only: turning it on must not move a single result."""
    def build(name: str, enabled: bool):
        root = tmp_path / name / "Projekt"
        (root / DRAWING_DIR).mkdir(parents=True)
        (root / DRAWING_DIR / DRAWING_NAME).write_text(
            "tvar stropu nad 3.PP monolitická deska", encoding="utf-8")
        (root / KD_NAME).write_text(KD_BODY, encoding="utf-8")
        (root / "poznamka.txt").write_text(
            "dodaci list betonove smesi krychelna zkouska", encoding="utf-8")
        db, lance = tmp_path / name / "index.sqlite3", tmp_path / name / "lance"
        monkeypatch.setattr(ai_search, "CONSTRUCTION_KNOWLEDGE_ENABLED", enabled)
        ai_search.sync(root, db, lance, FakeEmbeddings())
        return db, lance

    off_db, off_lance = build("off", False)
    on_db, on_lance = build("on", True)
    assert "concept_evidence" not in table_names(off_db)
    assert knowledge_rows(on_db) != []

    for query in ("tvar stropu 3.PP", "monolit", "kontrolní den", "betonová směs"):
        off = ai_search.search(query, off_db, off_lance, FakeEmbeddings(), limit=8)
        on = ai_search.search(query, on_db, on_lance, FakeEmbeddings(), limit=8)
        assert [row["document"] for row in off] == [row["document"] for row in on], query
        assert [round(row["score"], 9) for row in off] == [
            round(row["score"], 9) for row in on], query
        for row in on:
            assert not any(key.startswith("construction") for key in row["match"])
            assert "knowledge" not in row["match"]
