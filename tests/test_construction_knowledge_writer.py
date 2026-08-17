"""PR9.8.2 — refresh_document_knowledge against a temporary SQLite database.

Delete/recompute/insert semantics, the materialized projection, and the
transaction contract (the writer must never commit, roll back, or BEGIN). Never
touches the production index and never imports the search path.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import construction_concept_extractor as ex
import construction_knowledge as ck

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
);
"""

TARGET_NAME = "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
TARGET_PATH = (
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/101_Tendrová dokumentace/"
    "UR+SP_SRB_5.12.24/ND_Garaze_UR+SP/D1_2_Statika/Statika/"
    "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
)


@pytest.fixture
def connection(tmp_path: Path):
    con = sqlite3.connect(tmp_path / "project.sqlite3")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(DOCUMENTS_DDL)
    ck.ensure_knowledge_schema(con)
    try:
        yield con
    finally:
        con.close()


def add_document(connection: sqlite3.Connection, document_id: int, name: str,
                 relative_path: str = "") -> int:
    connection.execute(
        "INSERT INTO documents"
        "(id,path,relative_path,name,project,content_hash,size,mtime_ns,inode,extraction)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        (document_id, f"/root/{document_id}/{name}", relative_path or name, name,
         "P", f"hash{document_id}", 1, 1, document_id, "text"),
    )
    return document_id


def evidence(connection: sqlite3.Connection, document_id: int):
    return connection.execute(
        "SELECT t.canonical_text,e.source_type,e.source_ref,e.confidence,e.occurrences"
        " FROM concept_evidence e JOIN construction_terms t ON t.id=e.term_id"
        " WHERE e.document_id=? ORDER BY 1,2,3",
        (document_id,),
    ).fetchall()


def projection(connection: sqlite3.Connection, document_id: int):
    return connection.execute(
        "SELECT t.canonical_text,c.confidence,c.evidence_count"
        " FROM document_concepts c JOIN construction_terms t ON t.id=c.term_id"
        " WHERE c.document_id=? ORDER BY 1",
        (document_id,),
    ).fetchall()


def terms_of(connection: sqlite3.Connection, document_id: int) -> set[str]:
    return {row[0] for row in evidence(connection, document_id)}


# --- 1-3: refresh creates evidence, projection, correct counts ---------------


def test_refresh_creates_evidence_for_the_target_drawing(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    written = ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert written == len(evidence(connection, doc))
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP", "d.1.2.02"} <= terms_of(connection, doc)


def test_refresh_creates_the_materialized_projection(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    rows = projection(connection, doc)
    assert {row[0] for row in rows} == terms_of(connection, doc)
    assert all(row[2] >= 1 for row in rows)


def test_evidence_count_matches_the_number_of_active_evidence_rows(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    per_term = dict(connection.execute(
        "SELECT term_id,count(*) FROM concept_evidence WHERE document_id=? GROUP BY term_id",
        (doc,)).fetchall())
    stored = dict(connection.execute(
        "SELECT term_id,evidence_count FROM document_concepts WHERE document_id=?",
        (doc,)).fetchall())
    assert stored == per_term
    # statika comes from two distinct folders, so it really has two rows.
    statika = ck.find_term(connection, "statika",
                           ck.get_or_create_category(connection, ex.CATEGORY_DISCIPLINE))
    assert per_term[statika] == 2


# --- 4: aggregation is deterministic ----------------------------------------


def test_confidence_aggregation_is_max_and_deterministic(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    first = projection(connection, doc)
    expected = connection.execute(
        "SELECT t.canonical_text,max(e.confidence)"
        " FROM concept_evidence e JOIN construction_terms t ON t.id=e.term_id"
        " WHERE e.document_id=? GROUP BY t.canonical_text ORDER BY 1", (doc,)).fetchall()
    assert [(row[0], row[1]) for row in first] == expected
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert projection(connection, doc) == first


def test_projection_confidence_never_exceeds_evidence_confidence(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert connection.execute(
        "SELECT count(*) FROM document_concepts c WHERE c.document_id=? AND c.confidence >"
        " (SELECT max(e.confidence) FROM concept_evidence e"
        "  WHERE e.document_id=c.document_id AND e.term_id=c.term_id)", (doc,)
    ).fetchone()[0] == 0


# --- 5: idempotence ---------------------------------------------------------


def test_second_refresh_with_the_same_input_creates_no_duplicates(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    first_evidence, first_projection = evidence(connection, doc), projection(connection, doc)
    term_count = ck.count_rows(connection, "construction_terms")
    for _ in range(3):
        ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert evidence(connection, doc) == first_evidence
    assert projection(connection, doc) == first_projection
    assert ck.count_rows(connection, "construction_terms") == term_count


# --- 6-8: changed filename / path / class drop the stale evidence -----------


def test_changed_filename_removes_the_old_filename_evidence(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert {"tvar", "strop", "3.PP", "d.1.2.02"} <= terms_of(connection, doc)
    ck.refresh_document_knowledge(connection, doc, "Jiny_nazev.pdf", TARGET_PATH, "DRAWING")
    remaining = terms_of(connection, doc)
    assert remaining.isdisjoint({"tvar", "strop", "3.PP", "d.1.2.02"})
    assert remaining == {"DRAWING", "statika"}


def test_changed_path_removes_the_old_path_evidence(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert "statika" in terms_of(connection, doc)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, "02_archiv/" + TARGET_NAME, "DRAWING")
    assert "statika" not in terms_of(connection, doc)
    assert {"tvar", "strop", "3.PP"} <= terms_of(connection, doc)


def test_changed_document_class_removes_the_old_class_evidence(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert "DRAWING" in terms_of(connection, doc)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "MINUTES")
    remaining = terms_of(connection, doc)
    assert "DRAWING" not in remaining
    assert "MINUTES" in remaining


def test_refresh_never_accumulates_append_only_evidence(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    for name in (TARGET_NAME, "a.pdf", "Tvar_desky.pdf", "Vyztuz_sloupu_2.NP.pdf"):
        ck.refresh_document_knowledge(connection, doc, name, "", "DRAWING")
    assert terms_of(connection, doc) == {"DRAWING", "výztuž", "sloup", "2.NP"}
    assert {row[0] for row in projection(connection, doc)} == terms_of(connection, doc)


def test_refresh_of_one_document_does_not_touch_another(connection):
    first = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    second = add_document(connection, 2, "Vyztuz_sloupu.pdf", "01_Statika/Vyztuz_sloupu.pdf")
    ck.refresh_document_knowledge(connection, first, TARGET_NAME, TARGET_PATH, "DRAWING")
    ck.refresh_document_knowledge(connection, second, "Vyztuz_sloupu.pdf",
                                  "01_Statika/Vyztuz_sloupu.pdf", "DRAWING")
    before = evidence(connection, second)
    ck.refresh_document_knowledge(connection, first, "Neco_jine.pdf", "", "MINUTES")
    assert evidence(connection, second) == before


# --- 9-10: transaction contract ---------------------------------------------


def test_refresh_does_not_commit_the_callers_transaction(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert connection.in_transaction, "the writer must leave the caller's transaction open"


def test_rolling_back_the_callers_transaction_undoes_the_knowledge(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert evidence(connection, doc) != []
    connection.rollback()
    assert evidence(connection, doc) == []
    assert projection(connection, doc) == []
    assert ck.count_rows(connection, "concept_evidence") == 0


def test_refresh_does_not_roll_back_earlier_work_in_the_same_transaction(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    connection.execute("UPDATE documents SET project='CHANGED' WHERE id=?", (doc,))
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    connection.commit()
    assert connection.execute("SELECT project FROM documents WHERE id=?", (doc,)).fetchone()[0] == "CHANGED"
    assert evidence(connection, doc) != []


def test_refresh_issues_no_begin_of_its_own(connection):
    """A nested BEGIN inside BEGIN IMMEDIATE would raise OperationalError."""
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    connection.commit()


# --- 11: delete cascade -----------------------------------------------------


def test_deleting_the_document_cascades_the_knowledge_away(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert ck.count_rows(connection, "concept_evidence") > 0
    connection.execute("DELETE FROM documents WHERE id=?", (doc,))
    assert ck.count_rows(connection, "concept_evidence") == 0
    assert ck.count_rows(connection, "document_concepts") == 0
    # Terms are a shared vocabulary and deliberately survive the document.
    assert ck.count_rows(connection, "construction_terms") > 0


def test_cascade_requires_foreign_keys_which_production_enables(connection):
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    import ai_search
    source = Path(ai_search.__file__).read_text(encoding="utf-8")
    assert "PRAGMA foreign_keys=ON" in source


# --- 12: identity without any chunks ----------------------------------------


def test_identity_is_written_for_a_document_with_no_chunks(connection):
    """An empty extract (scan with no OCR text) still has filename/path/class identity."""
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    assert connection.execute(
        "SELECT count(*) FROM sqlite_master WHERE name='chunks'").fetchone()[0] == 0
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= terms_of(connection, doc)


# --- categories -------------------------------------------------------------


def test_only_the_needed_categories_are_created(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    codes = {row[0] for row in connection.execute("SELECT code FROM concept_categories")}
    assert codes == {
        ck.UNCLASSIFIED_CATEGORY_CODE,   # schema seed, no longer emitted by the extractor
        ex.CATEGORY_DOCUMENT_TYPE,
        ex.CATEGORY_DRAWING_TYPE,
        ex.CATEGORY_STRUCTURAL_ELEMENT,
        ex.CATEGORY_LOCATION_LEVEL,
        ex.CATEGORY_DISCIPLINE,
        ex.CATEGORY_DRAWING_CODE,        # PR9.8.3: sheet codes left UNCLASSIFIED
    }


def test_no_category_is_created_speculatively(connection):
    doc = add_document(connection, 1, "zapis.pdf", "80.KD/zapis.pdf")
    ck.refresh_document_knowledge(connection, doc, "zapis.pdf", "80.KD/zapis.pdf", "MINUTES")
    codes = {row[0] for row in connection.execute("SELECT code FROM concept_categories")}
    assert codes == {ck.UNCLASSIFIED_CATEGORY_CODE, ex.CATEGORY_DOCUMENT_TYPE}


def test_categories_are_created_idempotently(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    before = ck.count_rows(connection, "concept_categories")
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert ck.count_rows(connection, "concept_categories") == before


def test_terms_are_reused_across_documents(connection):
    first = add_document(connection, 1, "Tvar_stropu_3.PP.pdf", "01_Statika/a.pdf")
    second = add_document(connection, 2, "Tvar_stropu_2.NP.pdf", "01_Statika/b.pdf")
    ck.refresh_document_knowledge(connection, first, "Tvar_stropu_3.PP.pdf", "01_Statika/a.pdf", "DRAWING")
    ck.refresh_document_knowledge(connection, second, "Tvar_stropu_2.NP.pdf", "01_Statika/b.pdf", "DRAWING")
    tvar = connection.execute(
        "SELECT count(*) FROM construction_terms WHERE canonical_text='tvar'").fetchone()[0]
    assert tvar == 1


def test_document_with_no_identity_writes_nothing(connection):
    doc = add_document(connection, 1, "nejaky soubor.txt", "nejaka slozka/nejaky soubor.txt")
    assert ck.refresh_document_knowledge(
        connection, doc, "nejaky soubor.txt", "nejaka slozka/nejaky soubor.txt", "UNKNOWN") == 0
    assert evidence(connection, doc) == []
    assert projection(connection, doc) == []


def test_refresh_clears_knowledge_when_identity_disappears(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    assert evidence(connection, doc) != []
    assert ck.refresh_document_knowledge(connection, doc, "x.txt", "y/x.txt", "UNKNOWN") == 0
    assert evidence(connection, doc) == []
    assert projection(connection, doc) == []


def test_evidence_source_types_stay_within_the_schema_check(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    used = {row[0] for row in connection.execute(
        "SELECT DISTINCT source_type FROM concept_evidence")}
    assert used <= set(ck.EVIDENCE_SOURCE_TYPES)
    assert used == {ex.SOURCE_FILENAME, ex.SOURCE_PATH, ex.SOURCE_DOCUMENT_CLASS}


def test_terms_written_by_the_indexer_are_marked_as_index_origin(connection):
    doc = add_document(connection, 1, TARGET_NAME, TARGET_PATH)
    ck.refresh_document_knowledge(connection, doc, TARGET_NAME, TARGET_PATH, "DRAWING")
    origins = {row[0] for row in connection.execute(
        "SELECT DISTINCT origin FROM construction_terms")}
    assert origins == {"index"}
