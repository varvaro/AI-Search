"""PR9.9.3 — annotation-only external concept query interpretation."""
from __future__ import annotations

import ast
from pathlib import Path

import ai_search
import ai_search_config
import external_construction_vocab as ecv
import external_query_annotation as eqa
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mini.json"

CONSUMER_MODULES = (
    "query_expansion.py",
    "drawing_metadata_admission.py",
    "drawing_navigation.py",
    "drawing_local_evidence.py",
    "evidence.py",
    "evidence_runtime.py",
    "context_packing.py",
    "entity_hints.py",
)


@pytest.fixture()
def vocab_db(tmp_path: Path) -> Path:
    db = tmp_path / "vocab.sqlite"
    assert ecv.import_snapshot(FIXTURE, db, write=True).write is True
    return db


# ---------------------------------------------------------------------------
#  helper unit behavior
# ---------------------------------------------------------------------------

def test_derive_surfaces_tokens_and_single_whole_query():
    assert "stena" in {s.casefold() for s in eqa.derive_query_surfaces("stena")}
    surfaces = eqa.derive_query_surfaces("najdi stenu")
    assert "najdi" in surfaces
    assert "stenu" in surfaces


def test_annotate_exact_and_accent(vocab_db: Path):
    for query in ("stěna", "stena", "STĚNA"):
        payload = eqa.annotate_query_external_concepts(query, vocab_db)
        assert payload["status"] == "ok"
        codes = [a["code"] for a in payload["annotations"]]
        assert codes == ["IfcWall"]
        assert payload["annotations"][0]["preferred_label"] == "stěna"
        assert payload["annotations"][0]["match_kind"] == "preferred_label"


def test_annotate_sloup_deska(vocab_db: Path):
    assert [
        a["code"]
        for a in eqa.annotate_query_external_concepts("sloup", vocab_db)["annotations"]
    ] == ["IfcColumn"]
    assert [
        a["code"]
        for a in eqa.annotate_query_external_concepts("deska", vocab_db)["annotations"]
    ] == ["IfcSlab"]


@pytest.mark.parametrize(
    "query",
    ["strop", "monolit", "výztuž", "vyztuz", "základ", "VZT", "TZB"],
)
def test_annotate_negatives(vocab_db: Path, query: str):
    payload = eqa.annotate_query_external_concepts(query, vocab_db)
    assert payload["status"] == "ok"
    assert payload["annotations"] == []


def test_no_db_and_missing_path_status(tmp_path: Path):
    assert eqa.annotate_query_external_concepts("stena", None)["status"] == "no_db"
    missing = tmp_path / "missing.sqlite"
    payload = eqa.annotate_query_external_concepts("stena", missing)
    assert payload["status"] == "error"
    assert payload["annotations"] == []
    assert not missing.exists()


def test_no_hierarchy_inference(vocab_db: Path):
    wall = eqa.annotate_query_external_concepts("stěna", vocab_db)["annotations"]
    codes = [a["code"] for a in wall]
    assert codes == ["IfcWall"]
    assert "IfcBuiltElement" not in codes
    assert "IfcColumn" not in codes
    assert "IfcSlab" not in codes
    # Multi-word preferred labels are not auto-matched via partial tokens,
    # and never expand into hierarchy children/siblings.
    assert eqa.annotate_query_external_concepts("Built", vocab_db)["annotations"] == []
    assert eqa.annotate_query_external_concepts("Element", vocab_db)["annotations"] == []


def test_provenance_fields(vocab_db: Path):
    ann = eqa.annotate_query_external_concepts("Wall", vocab_db)["annotations"][0]
    for key in (
        "query_surface",
        "lookup_key",
        "source",
        "version",
        "uri",
        "code",
        "preferred_label",
        "language",
        "match_kind",
        "matched_text",
    ):
        assert key in ann
    assert ann["match_kind"] == "alias"
    assert ann["matched_text"] == "Wall"


def test_dedup_stable(vocab_db: Path):
    # Whole query "stena" and token "stena" share one lookup key → one annotation.
    first = eqa.annotate_query_external_concepts("stena", vocab_db)["annotations"]
    second = eqa.annotate_query_external_concepts("stena", vocab_db)["annotations"]
    assert first == second
    assert len(first) == 1


# ---------------------------------------------------------------------------
#  search wiring: flag OFF / ON annotation-only
# ---------------------------------------------------------------------------

class _FakeEmbeddings:
    def encode(self, texts, **kwargs):
        return [[0.0, 1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 1.0, 0.0]

    def embed_documents(self, texts):
        return [[0.0, 1.0, 0.0] for _ in texts]


def test_flag_defaults():
    assert ai_search_config.EXTERNAL_CONCEPT_RESOLVER_ENABLED is False
    assert ai_search_config.EXTERNAL_CONCEPT_VOCAB_DB_PATH is None
    assert ai_search_config.CONSTRUCTION_KNOWLEDGE_ENABLED is False
    assert ai_search_config.DRAWING_METADATA_ADMISSION_ENABLED is True


def test_flag_off_does_not_call_annotation(monkeypatch):
    called = []

    def boom(*_a, **_k):
        called.append(1)
        raise AssertionError("annotation must not run when flag is False")

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_RESOLVER_ENABLED", False)
    monkeypatch.setattr(
        "external_query_annotation.annotate_query_external_concepts", boom, raising=False
    )
    # Import path is lazy inside search — patch the module function after ensure.
    import external_query_annotation as mod

    monkeypatch.setattr(mod, "annotate_query_external_concepts", boom)

    # Exercise only the annotation gate by simulating the search branch.
    trace = ai_search.SearchTrace()
    query = "stena"
    if ai_search.EXTERNAL_CONCEPT_RESOLVER_ENABLED:
        from external_query_annotation import annotate_query_external_concepts

        trace.metadata["external_concepts"] = annotate_query_external_concepts(
            query, ai_search.EXTERNAL_CONCEPT_VOCAB_DB_PATH
        )
    assert called == []
    assert "external_concepts" not in trace.metadata


def test_search_flag_off_trace_has_no_external_key(monkeypatch, tmp_path: Path):
    """With flag False, even with a SearchTrace, metadata must omit the key."""
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    # Build a minimal searchable index via ai_search.sync is too heavy; use
    # existing helper from tests if available — otherwise stub FTS empty path.
    import sqlite3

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
            " VALUES(1,'a.txt','/a.txt','a.txt','h',0,1)"
        )
        con.execute(
            "INSERT INTO chunks(id,document_id,ordinal,heading,text,page)"
            " VALUES('h:0',1,0,'','hello stena',1)"
        )
        con.execute(
            "INSERT INTO chunks_fts(chunk_id,text) VALUES('h:0','hello stena')"
        )
        con.commit()
    lance.mkdir()
    # Lance table missing — search may fail on vector. Monkeypatch lance_table
    # and embed to avoid Lance dependency for this gate test.
    monkeypatch.setattr(ai_search, "lance_table", lambda *_a, **_k: None)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_RESOLVER_ENABLED", False)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", None)
    # Disable channels that need more infrastructure.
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
    ):
        if hasattr(ai_search, name):
            monkeypatch.setattr(ai_search, name, False)

    emb = _FakeEmbeddings()
    trace = ai_search.SearchTrace()
    rows = ai_search.search("stena", db, lance, emb, limit=3, trace=trace)
    assert isinstance(rows, list)
    assert "external_concepts" not in trace.metadata


def test_search_flag_on_annotation_only(monkeypatch, tmp_path: Path, vocab_db: Path):
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    import sqlite3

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
    ):
        if hasattr(ai_search, name):
            monkeypatch.setattr(ai_search, name, False)

    emb = _FakeEmbeddings()

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_RESOLVER_ENABLED", False)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", None)
    off_trace = ai_search.SearchTrace()
    off_rows = ai_search.search("stena", db, lance, emb, limit=3, trace=off_trace)

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_RESOLVER_ENABLED", True)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", str(vocab_db))
    on_trace = ai_search.SearchTrace()
    on_rows = ai_search.search("stena", db, lance, emb, limit=3, trace=on_trace)

    # Returned rows identical ignoring any non-stable keys.
    assert [r.get("chunk_id") or r.get("document") for r in off_rows] == [
        r.get("chunk_id") or r.get("document") for r in on_rows
    ]
    assert [round(float(r.get("score") or 0), 8) for r in off_rows] == [
        round(float(r.get("score") or 0), 8) for r in on_rows
    ]
    # Retrieval inputs identical.
    assert off_trace.query_terms == on_trace.query_terms
    assert off_trace.query_expanded == on_trace.query_expanded
    assert off_trace.expansion_terms == on_trace.expansion_terms
    assert off_trace.bm25_candidates == on_trace.bm25_candidates
    assert off_trace.rrf_candidates == on_trace.rrf_candidates
    assert off_trace.final_candidates == on_trace.final_candidates

    assert "external_concepts" not in off_trace.metadata
    ext = on_trace.metadata["external_concepts"]
    assert ext["status"] == "ok"
    assert [a["code"] for a in ext["annotations"]] == ["IfcWall"]


def test_flag_on_no_path_does_not_break_search(monkeypatch, tmp_path: Path):
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    import sqlite3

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
        con.commit()
    lance.mkdir()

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
    ):
        if hasattr(ai_search, name):
            monkeypatch.setattr(ai_search, name, False)

    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_RESOLVER_ENABLED", True)
    monkeypatch.setattr(ai_search, "EXTERNAL_CONCEPT_VOCAB_DB_PATH", None)
    trace = ai_search.SearchTrace()
    rows = ai_search.search("stena", db, lance, _FakeEmbeddings(), limit=3, trace=trace)
    assert isinstance(rows, list)
    assert trace.metadata["external_concepts"]["status"] == "no_db"
    assert trace.metadata["external_concepts"]["annotations"] == []


# ---------------------------------------------------------------------------
#  isolation / flagship navigation helpers
# ---------------------------------------------------------------------------

def test_consumers_do_not_import_annotation_or_resolver():
    for name in CONSUMER_MODULES:
        path = ROOT / name
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in {
                        "external_query_annotation",
                        "external_concept_resolver",
                    }, name
            if isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in {
                    "external_query_annotation",
                    "external_concept_resolver",
                }, name


def test_ai_search_does_not_import_annotation_at_module_level():
    tree = ast.parse((ROOT / "ai_search.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "external_query_annotation"
        if isinstance(node, ast.ImportFrom) and node.module:
            # Top-level from-import only — lazy import inside search is allowed.
            if isinstance(getattr(node, "col_offset", None), int):
                pass
    # Ensure no top-level import statement for the annotation module.
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "external_query_annotation"
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "external_query_annotation"


def test_annotation_not_fed_to_qe_or_navigation(vocab_db: Path):
    payload = eqa.annotate_query_external_concepts("stena", vocab_db)
    # QE still independent.
    import query_expansion as qe

    expansion = qe.expand_query("stena")
    assert "IfcWall" not in expansion.terms
    # Navigation subject tokens do not include IFC codes.
    import drawing_navigation as dn

    assert "IfcWall" not in dn.subject_tokens("stena")
    assert "IfcWall" not in dn.subject_match_tokens("stena")
    assert payload["annotations"][0]["code"] == "IfcWall"


def test_flagship_queries_annotation_empty_or_harmless(vocab_db: Path):
    for query in (
        "najdi výkres monolitu 3.PP",
        "najdi výkres tvaru stropu 3.PP",
        "najdi detail zapuštěné převázky",
        "najdi výkres výztuže pilot",
        "jak probíhalo schválení výkresu tvaru 3.PP",
    ):
        payload = eqa.annotate_query_external_concepts(query, vocab_db)
        assert payload["status"] == "ok"
        # Current mini fixture has no monolit/tvar/strop/detail/pilot surfaces.
        assert payload["annotations"] == []


def test_module_leaf_imports_only_resolver_stack():
    tree = ast.parse(Path(eqa.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "external_concept_resolver" in imported
    assert "external_construction_vocab" in imported
    for forbidden in (
        "ai_search",
        "drawing_navigation",
        "drawing_metadata_admission",
        "query_expansion",
        "evidence",
        "context_packing",
    ):
        assert forbidden not in imported
