"""PR9.8.1 — passive knowledge schema foundation.

Runs entirely on a temporary SQLite database. Never touches the production index,
never imports the search / index runtime, and asserts that the new module stays
disconnected from it.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import construction_knowledge as ck

# Mirrors ai_search.connect()'s `documents` DDL so the foreign keys under test are
# the same ones production would use.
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

CONFIDENCE_TABLES = ("concept_evidence", "term_variants", "document_concepts")


def _insert_document(connection: sqlite3.Connection, document_id: int) -> int:
    connection.execute(
        "INSERT INTO documents"
        "(id,path,relative_path,name,project,content_hash,size,mtime_ns,inode,extraction)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        (
            document_id,
            f"/root/doc{document_id}.pdf",
            f"doc{document_id}.pdf",
            f"doc{document_id}.pdf",
            "P",
            f"hash{document_id}",
            1,
            1,
            document_id,
            "text",
        ),
    )
    return document_id


@pytest.fixture
def connection(tmp_path: Path):
    con = sqlite3.connect(tmp_path / "project.sqlite3")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(DOCUMENTS_DDL)
    try:
        yield con
    finally:
        con.close()


@pytest.fixture
def schema(connection: sqlite3.Connection):
    ck.ensure_knowledge_schema(connection)
    return connection


def _objects(connection: sqlite3.Connection) -> set[tuple[str, str, str]]:
    return {
        (kind, name, sql or "")
        for kind, name, sql in connection.execute(
            "SELECT type,name,sql FROM sqlite_master"
        )
    }


def _term(connection: sqlite3.Connection, text="Monolit", origin="index", **kwargs):
    return ck.upsert_construction_term(connection, text, origin, **kwargs)


# --- 1-4: schema creation, idempotence, seed -------------------------------


def test_fresh_database_gets_every_knowledge_table(connection):
    ck.ensure_knowledge_schema(connection)
    names = {name for _kind, name, _sql in _objects(connection)}
    for table in ck.KNOWLEDGE_TABLES:
        assert table in names
    for index in (
        "idx_construction_terms_normalized",
        "idx_construction_terms_category",
        "idx_term_variants_normalized",
        "idx_concept_evidence_document",
        "idx_concept_evidence_term",
        "idx_concept_evidence_source_type",
        "idx_document_concepts_document",
        "idx_document_concepts_term",
    ):
        assert index in names


def test_ensure_schema_is_idempotent(connection):
    ck.ensure_knowledge_schema(connection)
    first = _objects(connection)
    ck.ensure_knowledge_schema(connection)
    assert _objects(connection) == first


def test_unclassified_category_is_seeded_with_id_one(schema):
    row = schema.execute(
        "SELECT id,code,name FROM concept_categories WHERE id=?",
        (ck.UNCLASSIFIED_CATEGORY_ID,),
    ).fetchone()
    assert row == (1, "UNCLASSIFIED", "Unclassified")


def test_unclassified_category_is_not_duplicated_by_second_init(schema):
    ck.ensure_knowledge_schema(schema)
    ck.ensure_knowledge_schema(schema)
    assert ck.count_rows(schema, "concept_categories") == 1


# --- 5: normalization ------------------------------------------------------


@pytest.mark.parametrize("text", ["Monolit", " monolit ", "MONOLIT", "\tMonolit\n"])
def test_normalization_collapses_case_and_whitespace(text):
    assert ck.normalize_construction_term(text) == "monolit"


def test_normalization_collapses_inner_whitespace():
    assert ck.normalize_construction_term("Tvar   stropu") == "tvar stropu"


def test_normalization_preserves_diacritics():
    # Deliberate: no accent folding without a tested reason (see module docstring).
    assert ck.normalize_construction_term("Výztuž") == "výztuž"
    assert ck.normalize_construction_term("Výztuž") != "vyztuz"


def test_normalization_of_blank_input_is_empty():
    assert ck.normalize_construction_term("   ") == ""
    assert ck.normalize_construction_term(None) == ""


# --- 6-7: term identity ----------------------------------------------------


def test_same_normalized_term_in_same_category_is_one_row(schema):
    first = _term(schema, "Monolit")
    second = _term(schema, " monolit ")
    assert first == second
    assert ck.count_rows(schema, "construction_terms") == 1


def test_same_normalized_term_in_another_category_is_allowed(schema):
    discipline = ck.get_or_create_category(schema, "DISCIPLINE", "Discipline")
    unclassified = _term(schema, "Monolit")
    other = _term(schema, "Monolit", category_id=discipline)
    assert unclassified != other
    assert ck.count_rows(schema, "construction_terms") == 2


def test_duplicate_term_via_raw_insert_violates_unique(schema):
    _term(schema, "Monolit")
    with pytest.raises(sqlite3.IntegrityError):
        schema.execute(
            "INSERT INTO construction_terms"
            "(canonical_text,normalized_text,category_id,origin) VALUES(?,?,?,?)",
            ("Monolit", "monolit", ck.UNCLASSIFIED_CATEGORY_ID, "index"),
        )


# --- 8-9: enum constraints -------------------------------------------------


def test_invalid_term_status_is_rejected(schema):
    with pytest.raises(sqlite3.IntegrityError):
        _term(schema, "Monolit", status="totally-invalid")


def test_invalid_term_origin_is_rejected(schema):
    with pytest.raises(sqlite3.IntegrityError):
        _term(schema, "Monolit", origin="scraped-from-ranking")


@pytest.mark.parametrize("status", ck.TERM_STATUSES)
def test_every_declared_status_is_accepted(schema, status):
    assert _term(schema, f"term-{status}", status=status)


@pytest.mark.parametrize("origin", ck.ORIGINS)
def test_every_declared_origin_is_accepted(schema, origin):
    assert _term(schema, f"term-{origin}", origin=origin)


def test_invalid_evidence_source_type_is_rejected(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(schema, document_id, term_id, "body", 0.5)


def test_empty_normalized_term_is_rejected(schema):
    with pytest.raises(sqlite3.IntegrityError):
        _term(schema, "   ")


# --- 10-11, 22: numeric constraints ---------------------------------------


@pytest.mark.parametrize("table", CONFIDENCE_TABLES)
@pytest.mark.parametrize("confidence", [-0.01, -1.0, 1.01, 2.0])
def test_confidence_outside_unit_interval_is_rejected(schema, table, confidence):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        if table == "concept_evidence":
            ck.add_concept_evidence(schema, document_id, term_id, "filename", confidence)
        elif table == "term_variants":
            ck.add_term_variant(schema, term_id, "ŽB", "abbreviation", "manual", confidence)
        else:
            ck.upsert_document_concept(schema, document_id, term_id, confidence)


@pytest.mark.parametrize("occurrences", [0, -1])
def test_evidence_occurrences_below_one_is_rejected(schema, occurrences):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(
            schema, document_id, term_id, "filename", 0.8, occurrences=occurrences
        )


@pytest.mark.parametrize("evidence_count", [0, -1])
def test_document_concept_evidence_count_below_one_is_rejected(schema, evidence_count):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        ck.upsert_document_concept(
            schema, document_id, term_id, 0.8, evidence_count=evidence_count
        )


# --- 12-13: variants -------------------------------------------------------


def test_variant_uniqueness_per_term(schema):
    term_id = _term(schema, "železobeton")
    ck.add_term_variant(schema, term_id, "ŽB", "abbreviation", "manual", 1.0)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_term_variant(schema, term_id, " žb ", "alias", "manual", 0.5)


def test_same_variant_text_may_belong_to_two_terms(schema):
    first = _term(schema, "železobeton")
    second = _term(schema, "železobetonový")
    ck.add_term_variant(schema, first, "ŽB", "abbreviation", "manual", 1.0)
    ck.add_term_variant(schema, second, "ŽB", "abbreviation", "manual", 1.0)
    assert ck.count_rows(schema, "term_variants") == 2


def test_invalid_variant_type_is_rejected(schema):
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_term_variant(schema, term_id, "ŽB", "prefix-guess", "manual", 1.0)


def test_deleting_term_cascades_to_variants(schema):
    term_id = _term(schema, "železobeton")
    ck.add_term_variant(schema, term_id, "ŽB", "abbreviation", "manual", 1.0)
    schema.execute("DELETE FROM construction_terms WHERE id=?", (term_id,))
    assert ck.count_rows(schema, "term_variants") == 0


# --- 14-18: evidence -------------------------------------------------------


def test_duplicate_evidence_is_rejected(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.add_concept_evidence(
        schema, document_id, term_id, "filename", 0.8, source_ref="name"
    )
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(
            schema, document_id, term_id, "filename", 0.8, source_ref="name"
        )


def test_default_empty_source_ref_still_enforces_uniqueness(schema):
    # The point of NOT NULL DEFAULT '': a nullable source_ref would let both of
    # these rows exist, because SQLite treats NULLs as distinct in a UNIQUE index.
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.add_concept_evidence(schema, document_id, term_id, "filename", 0.8)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(schema, document_id, term_id, "filename", 0.4)
    assert ck.count_rows(schema, "concept_evidence") == 1


def test_distinct_source_ref_and_source_type_are_separate_evidence(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.add_concept_evidence(schema, document_id, term_id, "filename", 0.8)
    ck.add_concept_evidence(schema, document_id, term_id, "path", 0.6, source_ref="d1")
    ck.add_concept_evidence(schema, document_id, term_id, "path", 0.6, source_ref="d2")
    assert ck.count_rows(schema, "concept_evidence") == 3


def test_evidence_requires_an_existing_document(schema):
    term_id = _term(schema)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(schema, 4242, term_id, "filename", 0.8)


def test_evidence_requires_an_existing_term(schema):
    document_id = _insert_document(schema, 1)
    with pytest.raises(sqlite3.IntegrityError):
        ck.add_concept_evidence(schema, document_id, 4242, "filename", 0.8)


def test_deleting_document_cascades_to_evidence(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.add_concept_evidence(schema, document_id, term_id, "filename", 0.8)
    schema.execute("DELETE FROM documents WHERE id=?", (document_id,))
    assert ck.count_rows(schema, "concept_evidence") == 0
    assert ck.count_rows(schema, "construction_terms") == 1


def test_deleting_term_cascades_to_evidence(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.add_concept_evidence(schema, document_id, term_id, "filename", 0.8)
    schema.execute("DELETE FROM construction_terms WHERE id=?", (term_id,))
    assert ck.count_rows(schema, "concept_evidence") == 0
    assert schema.execute("SELECT count(*) FROM documents").fetchone()[0] == 1


def test_delete_document_evidence_removes_only_that_document(schema):
    first = _insert_document(schema, 1)
    second = _insert_document(schema, 2)
    term_id = _term(schema)
    ck.add_concept_evidence(schema, first, term_id, "filename", 0.8)
    ck.add_concept_evidence(schema, second, term_id, "filename", 0.8)
    assert ck.delete_document_evidence(schema, first) == 1
    remaining = schema.execute(
        "SELECT document_id FROM concept_evidence"
    ).fetchall()
    assert remaining == [(second,)]


# --- 19-21: document_concepts ---------------------------------------------


def test_document_concepts_primary_key_rejects_duplicate_raw_insert(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.upsert_document_concept(schema, document_id, term_id, 0.8)
    with pytest.raises(sqlite3.IntegrityError):
        schema.execute(
            "INSERT INTO document_concepts(document_id,term_id,confidence)"
            " VALUES(?,?,?)",
            (document_id, term_id, 0.5),
        )


def test_upsert_document_concept_overwrites_the_projection(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.upsert_document_concept(schema, document_id, term_id, 0.4, evidence_count=1)
    ck.upsert_document_concept(schema, document_id, term_id, 0.9, evidence_count=3)
    row = schema.execute(
        "SELECT confidence,evidence_count FROM document_concepts"
        " WHERE document_id=? AND term_id=?",
        (document_id, term_id),
    ).fetchone()
    assert row == (0.9, 3)
    assert ck.count_rows(schema, "document_concepts") == 1


def test_deleting_document_cascades_to_document_concepts(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.upsert_document_concept(schema, document_id, term_id, 0.8)
    schema.execute("DELETE FROM documents WHERE id=?", (document_id,))
    assert ck.count_rows(schema, "document_concepts") == 0


def test_deleting_term_cascades_to_document_concepts(schema):
    document_id = _insert_document(schema, 1)
    term_id = _term(schema)
    ck.upsert_document_concept(schema, document_id, term_id, 0.8)
    schema.execute("DELETE FROM construction_terms WHERE id=?", (term_id,))
    assert ck.count_rows(schema, "document_concepts") == 0


# --- 23: category parent --------------------------------------------------


def test_category_parent_foreign_key_is_enforced(schema):
    with pytest.raises(sqlite3.IntegrityError):
        ck.get_or_create_category(schema, "CHILD", "Child", parent_id=4242)


def test_category_parent_accepts_an_existing_category(schema):
    parent = ck.get_or_create_category(schema, "DISCIPLINE", "Discipline")
    child = ck.get_or_create_category(schema, "STATIKA", "Statika", parent_id=parent)
    stored = schema.execute(
        "SELECT parent_id FROM concept_categories WHERE id=?", (child,)
    ).fetchone()[0]
    assert stored == parent


def test_get_or_create_category_is_idempotent(schema):
    first = ck.get_or_create_category(schema, "DISCIPLINE", "Discipline")
    second = ck.get_or_create_category(schema, "DISCIPLINE", "Discipline")
    assert first == second
    assert ck.count_rows(schema, "concept_categories") == 2


# --- 24-28: no side effects ----------------------------------------------


def test_existing_document_rows_survive_schema_creation_unchanged(connection):
    _insert_document(connection, 7)
    before = connection.execute("SELECT * FROM documents").fetchall()
    ck.ensure_knowledge_schema(connection)
    assert connection.execute("SELECT * FROM documents").fetchall() == before


def test_schema_creation_seeds_no_terms(schema):
    assert ck.count_rows(schema, "construction_terms") == 0


def test_schema_creation_seeds_no_variants(schema):
    assert ck.count_rows(schema, "term_variants") == 0


def test_schema_creation_seeds_no_evidence(schema):
    assert ck.count_rows(schema, "concept_evidence") == 0


def test_schema_creation_seeds_no_document_concepts(schema):
    assert ck.count_rows(schema, "document_concepts") == 0


def test_schema_creation_touches_no_other_table(connection):
    before = _objects(connection)
    ck.ensure_knowledge_schema(connection)
    after = _objects(connection)
    assert before <= after
    created = {name for _kind, name, _sql in after - before}
    assert "documents" not in created


def test_ensure_schema_does_not_commit(tmp_path):
    # executescript() would implicitly COMMIT and silently end an open
    # BEGIN IMMEDIATE - the transaction shape sync() relies on.
    db = tmp_path / "project.sqlite3"
    con = sqlite3.connect(db)
    con.executescript(DOCUMENTS_DDL)
    con.commit()
    con.execute("BEGIN IMMEDIATE")
    ck.ensure_knowledge_schema(con)
    assert con.in_transaction
    con.rollback()
    names = {
        name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert "construction_terms" not in names
    con.close()


def test_count_rows_rejects_unknown_table(schema):
    with pytest.raises(ValueError):
        ck.count_rows(schema, "documents")


# --- isolation guard: only the index path may reference the knowledge layer ---

# PR9.8.1 asserted that NO module referenced the layer. PR9.8.2 deliberately
# connects it to sync(), so the guard narrows: the write side may import it, the
# search path may not. See test_construction_knowledge_sync.py for the search-side
# half of this invariant.
KNOWLEDGE_MODULES = ("construction_knowledge", "construction_concept_extractor")
WRITE_SIDE_MODULES = frozenset({
    "ai_search.py",                     # sync() writes evidence; search() does not read it
    "ai_search_config.py",              # CONSTRUCTION_KNOWLEDGE_ENABLED
    "construction_knowledge.py",
    "construction_concept_extractor.py",
    # PR9.8.3: the maintenance backfill. Allowed here because it is not imported
    # by anything (see test_construction_knowledge_backfill.py's own guard) - it
    # is an operator-invoked tool, so it is write side by definition.
    "construction_knowledge_backfill.py",
    # PR9.9.4: curated mapping maintenance. Uses normalize_construction_term and
    # read-only project-DB validation; never writes construction_terms and is
    # not imported by search/QE/admission/annotation.
    "external_concept_mapping.py",
    # PR9.9.5: curated mapping diagnostics leaf. Uses normalize_construction_term
    # for local identity only; never writes knowledge; search() may lazy-import
    # it for SearchTrace metadata when EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED.
    "external_concept_diagnostics.py",
})


def test_only_the_write_path_references_the_knowledge_layer():
    root = Path(__file__).resolve().parent.parent
    offenders = []
    for module in sorted(root.glob("*.py")):
        if module.name in WRITE_SIDE_MODULES:
            continue
        source = module.read_text(encoding="utf-8")
        if any(name in source for name in KNOWLEDGE_MODULES):
            offenders.append(module.name)
    assert offenders == [], (
        "the knowledge layer is write-only; these modules reference it: "
        f"{offenders}"
    )
