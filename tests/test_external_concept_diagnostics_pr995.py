"""PR9.9.5 — curated external concept diagnostics / explainability only."""
from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path

import ai_search
import ai_search_config
import construction_concept_extractor as ex
import construction_knowledge as ck
import external_concept_diagnostics as ecd
import external_concept_mapping as ecm
import external_construction_vocab as ecv
import external_query_annotation as eqa
import pytest

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mini.json"
MAP_FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mappings_mini.json"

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

RETRIEVAL_CONSUMERS = (
    "query_expansion.py",
    "drawing_navigation.py",
    "drawing_metadata_admission.py",
    "drawing_local_evidence.py",
    "document_class_affinity.py",
    "family_revision_rerank.py",
    "metadata_rerank.py",
    "drawing_intent_ranking.py",
)


class _FakeEmbeddings:
    def encode(self, texts):
        return [[0.0, 1.0] for _ in texts]


def _seed_project_db(path: Path) -> Path:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(DOCUMENTS_DDL)
    ck.ensure_knowledge_schema(connection)
    for canonical in ("stěna", "sloup", "strop", "výztuž"):
        category_id = ck.get_or_create_category(
            connection,
            ex.CATEGORY_STRUCTURAL_ELEMENT,
            name=ex.CATEGORY_NAMES[ex.CATEGORY_STRUCTURAL_ELEMENT],
        )
        ck.upsert_construction_term(
            connection, canonical, origin="seed", category_id=category_id
        )
    connection.commit()
    connection.close()
    return path


def _mapped_vocab(tmp_path: Path) -> Path:
    vocab = tmp_path / "vocab.sqlite"
    project = _seed_project_db(tmp_path / "project.sqlite3")
    ecv.import_snapshot(VOCAB_FIXTURE, vocab, write=True)
    report = ecm.import_curated_mappings(MAP_FIXTURE, vocab, project, write=True)
    assert report.written == 2
    return vocab


def _mini_index(tmp_path: Path) -> tuple[Path, Path]:
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    with sqlite3.connect(db) as con:
        con.executescript(
            """
            CREATE TABLE documents(
              id INTEGER PRIMARY KEY, name TEXT, path TEXT, relative_path TEXT,
              content_hash TEXT, mtime REAL, size INTEGER, project TEXT
            );
            CREATE TABLE chunks(
              id TEXT PRIMARY KEY, document_id INTEGER, ordinal INTEGER,
              heading TEXT, text TEXT, page INTEGER
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
              chunk_id UNINDEXED, text, content='', tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        con.execute(
            "INSERT INTO documents(id,name,path,relative_path,content_hash,mtime,size)"
            " VALUES(1,'wall.txt','/wall.txt','wall.txt','h',0,1)"
        )
        con.execute(
            "INSERT INTO chunks(id,document_id,ordinal,heading,text,page)"
            " VALUES('h:0',1,0,'','stena wall',1)"
        )
        con.execute(
            "INSERT INTO chunks_fts(chunk_id,text) VALUES('h:0','stena wall')"
        )
        con.commit()
    lance.mkdir()
    return db, lance


def _disable_optional_search_flags(monkeypatch):
    monkeypatch.setattr(ai_search, "lance_table", lambda *_a, **_k: None)
    for name in (
        "AUXILIARY_TERM_COVERAGE_ENABLED",
        "REVISION_RECALL_ENABLED",
        "DRAWING_METADATA_ADMISSION_ENABLED",
        "FAMILY_REVISION_RERANK_ENABLED",
        "DOCUMENT_CLASS_AFFINITY_ENABLED",
        "DRAWING_INTENT_RANKING_ENABLED",
        "METADATA_RERANK_ENABLED",
        "ENTITY_MATCH_BONUS_ENABLED",
        "REVISION_RANKING_ENABLED",
        "EXTERNAL_CONCEPT_RESOLVER_ENABLED",
    ):
        if hasattr(ai_search, name):
            monkeypatch.setattr(ai_search, name, False)


@pytest.fixture
def mapped_db(tmp_path: Path) -> Path:
    return _mapped_vocab(tmp_path)


# ---------------------------------------------------------------------------
# helper API
# ---------------------------------------------------------------------------

def test_stena_and_sloup_diagnostics(mapped_db: Path):
    wall = ecd.diagnose_curated_external_mappings("stěna", mapped_db)
    assert wall["status"] == "ok"
    assert len(wall["mappings"]) == 1
    row = wall["mappings"][0]
    assert row["local_category"] == ex.CATEGORY_STRUCTURAL_ELEMENT
    assert row["local_normalized_text"] == "stěna"
    assert row["external_code"] == "IfcWall"
    assert row["preferred_label"] == "stěna"
    assert row["mapping_type"] == ecm.MAPPING_TYPE_EXACT
    assert row["origin"] == ecm.ORIGIN_CURATED
    assert row["language"] == "cs-CZ"
    assert "note" in row

    column = ecd.diagnose_curated_external_mappings("sloup", mapped_db)
    assert [m["external_code"] for m in column["mappings"]] == ["IfcColumn"]


def test_monolit_and_strop_have_no_mapping_diagnostics(mapped_db: Path):
    assert ecd.diagnose_curated_external_mappings("monolit", mapped_db)["mappings"] == []
    assert ecd.diagnose_curated_external_mappings("strop", mapped_db)["mappings"] == []
    # Accent-stripped local form is a different identity — no curated row.
    assert ecd.diagnose_curated_external_mappings("stena", mapped_db)["mappings"] == []


def test_no_fuzzy_or_resolver_inference(mapped_db: Path):
    # Resolver would match "Wall" alias; curated diagnostics must not.
    assert ecd.diagnose_curated_external_mappings("Wall", mapped_db)["mappings"] == []
    # Parent IFC class label is not a curated local term.
    assert (
        ecd.diagnose_curated_external_mappings("Built Element", mapped_db)["mappings"]
        == []
    )


def test_missing_db_empty_diagnostics(tmp_path: Path):
    assert ecd.diagnose_curated_external_mappings("stěna", None)["status"] == "no_db"
    missing = tmp_path / "missing.sqlite"
    payload = ecd.diagnose_curated_external_mappings("stěna", missing)
    assert payload["status"] == "error"
    assert payload["mappings"] == []


def test_vocab_without_mapping_table_is_empty(tmp_path: Path):
    vocab = tmp_path / "vocab_only.sqlite"
    ecv.import_snapshot(VOCAB_FIXTURE, vocab, write=True)
    payload = ecd.diagnose_curated_external_mappings("stěna", vocab)
    assert payload["status"] == "ok"
    assert payload["mappings"] == []


def test_diagnostics_do_not_duplicate_annotation_module(mapped_db: Path):
    # Annotation (resolver) still works independently; diagnostics uses mappings.
    ann = eqa.annotate_query_external_concepts("stena", mapped_db)
    diag = ecd.diagnose_curated_external_mappings("stěna", mapped_db)
    assert ann["annotations"][0]["code"] == "IfcWall"
    assert diag["mappings"][0]["external_code"] == "IfcWall"
    # Different metadata contracts.
    assert "annotations" in ann and "mappings" not in ann
    assert "mappings" in diag and "annotations" not in diag


# ---------------------------------------------------------------------------
# search wiring / behavioral identity
# ---------------------------------------------------------------------------

def test_flag_defaults_off():
    assert ai_search_config.EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED is False
    assert ai_search.EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED is False


def test_feature_off_diagnostics_absent(monkeypatch, tmp_path: Path, mapped_db: Path):
    db, lance = _mini_index(tmp_path)
    _disable_optional_search_flags(monkeypatch)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED", False)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", str(mapped_db))
    trace = ai_search.SearchTrace()
    ai_search.search("stěna", db, lance, _FakeEmbeddings(), limit=3, trace=trace)
    assert "external_concept_mappings" not in trace.metadata


def test_diagnostics_on_off_identical_search(monkeypatch, tmp_path: Path, mapped_db: Path):
    db, lance = _mini_index(tmp_path)
    _disable_optional_search_flags(monkeypatch)
    emb = _FakeEmbeddings()

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED", False)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", None)
    off_trace = ai_search.SearchTrace()
    off_rows = ai_search.search("stěna", db, lance, emb, limit=3, trace=off_trace)

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED", True)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", str(mapped_db))
    on_trace = ai_search.SearchTrace()
    on_rows = ai_search.search("stěna", db, lance, emb, limit=3, trace=on_trace)

    assert [r.get("chunk_id") or r.get("document") for r in off_rows] == [
        r.get("chunk_id") or r.get("document") for r in on_rows
    ]
    assert [round(float(r.get("score") or 0), 8) for r in off_rows] == [
        round(float(r.get("score") or 0), 8) for r in on_rows
    ]
    assert off_trace.query_terms == on_trace.query_terms
    assert off_trace.query_expanded == on_trace.query_expanded
    assert off_trace.expansion_terms == on_trace.expansion_terms
    assert off_trace.bm25_candidates == on_trace.bm25_candidates
    assert off_trace.rrf_candidates == on_trace.rrf_candidates
    assert off_trace.final_candidates == on_trace.final_candidates

    assert "external_concept_mappings" not in off_trace.metadata
    payload = on_trace.metadata["external_concept_mappings"]
    assert payload["status"] == "ok"
    assert [m["external_code"] for m in payload["mappings"]] == ["IfcWall"]
    # Diagnostics only — no resolver annotation unless that flag is also on.
    assert "external_concepts" not in on_trace.metadata


def test_sloup_diagnostics_in_trace_only(monkeypatch, tmp_path: Path, mapped_db: Path):
    db, lance = _mini_index(tmp_path)
    _disable_optional_search_flags(monkeypatch)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED", True)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", str(mapped_db))
    trace = ai_search.SearchTrace()
    rows = ai_search.search("sloup", db, lance, _FakeEmbeddings(), limit=3, trace=trace)
    codes = [m["external_code"] for m in trace.metadata["external_concept_mappings"]["mappings"]]
    assert codes == ["IfcColumn"]
    blob = json.dumps(rows, ensure_ascii=False)
    assert "IfcColumn" not in blob
    assert "IfcWall" not in blob


def test_monolit_trace_has_empty_mappings(monkeypatch, tmp_path: Path, mapped_db: Path):
    db, lance = _mini_index(tmp_path)
    _disable_optional_search_flags(monkeypatch)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_DIAGNOSTICS_ENABLED", True)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", str(mapped_db))
    trace = ai_search.SearchTrace()
    ai_search.search("monolit", db, lance, _FakeEmbeddings(), limit=3, trace=trace)
    assert trace.metadata["external_concept_mappings"]["mappings"] == []


# ---------------------------------------------------------------------------
# isolation / no retrieval consumption
# ---------------------------------------------------------------------------

def test_retrieval_modules_do_not_import_mapping_or_diagnostics():
    forbidden = {
        "external_concept_mapping",
        "external_concept_diagnostics",
        "external_concept_resolver",
        "external_query_annotation",
        "external_construction_vocab",
    }
    for name in RETRIEVAL_CONSUMERS:
        path = ROOT / name
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, name


def test_ai_search_no_toplevel_diagnostics_or_mapping_import():
    tree = ast.parse((ROOT / "ai_search.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in {
                    "external_concept_diagnostics",
                    "external_concept_mapping",
                }
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in {
                "external_concept_diagnostics",
                "external_concept_mapping",
            }


def test_diagnostics_module_does_not_import_search_or_qe():
    tree = ast.parse(Path(ecd.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for name in (
        "ai_search",
        "query_expansion",
        "drawing_navigation",
        "drawing_metadata_admission",
        "external_concept_resolver",
        "external_query_annotation",
    ):
        assert name not in imported
    assert "external_concept_mapping" in imported
    assert "construction_knowledge" in imported
