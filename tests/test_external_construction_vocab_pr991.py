"""PR9.9.1 — external construction vocabulary foundation (offline sidecar)."""
from __future__ import annotations

import ast
import importlib
import json
import sqlite3
from pathlib import Path

import ai_search_config
import construction_knowledge as ck
import external_construction_vocab as ecv
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mini.json"
MODULE_PATH = Path(ecv.__file__)

RUNTIME_MODULES = (
    "ai_search.py",
    "drawing_navigation.py",
    "drawing_metadata_admission.py",
    "drawing_local_evidence.py",
    "query_expansion.py",
    "document_class_affinity.py",
    "construction_knowledge.py",
    "construction_knowledge_backfill.py",
    "construction_concept_extractor.py",
)


# ---------------------------------------------------------------------------
#  normalization
# ---------------------------------------------------------------------------

def test_lookup_key_folds_czech_diacritics():
    assert ecv.normalize_external_lookup_key("stěna") == ecv.normalize_external_lookup_key(
        "stena"
    )
    assert ecv.normalize_external_lookup_key("výztuž") == ecv.normalize_external_lookup_key(
        "vyztuz"
    )


def test_lookup_key_case_and_whitespace_stable():
    assert ecv.normalize_external_lookup_key("  Stěna  ") == "stena"
    assert ecv.normalize_external_lookup_key("STĚNA") == "stena"


def test_lookup_key_idempotent():
    once = ecv.normalize_external_lookup_key("Výztuž")
    twice = ecv.normalize_external_lookup_key(once)
    assert once == twice == "vyztuz"


def test_canonical_labels_preserve_unicode_in_fixture_storage(tmp_path):
    db = tmp_path / "vocab.sqlite"
    report = ecv.import_snapshot(FIXTURE, db, write=True)
    assert report.write is True
    with ecv.connect_vocab(db) as connection:
        wall = connection.execute(
            "SELECT preferred_label FROM external_concepts WHERE code=?",
            ("IfcWall",),
        ).fetchone()
        assert wall["preferred_label"] == "stěna"
        assert "ě" in wall["preferred_label"]


# ---------------------------------------------------------------------------
#  schema
# ---------------------------------------------------------------------------

def test_schema_creates_required_tables_and_indexes(tmp_path):
    db = tmp_path / "vocab.sqlite"
    with ecv.connect_vocab(db, write=True) as connection:
        ecv.ensure_vocab_schema(connection)
        connection.commit()
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        for name in ecv.VOCAB_TABLES:
            assert name in tables
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'"
            )
        }
        assert "idx_ext_concepts_lookup" in indexes
        assert "idx_ext_concepts_code" in indexes
        assert "idx_ext_hierarchy_parent" in indexes


def test_foreign_keys_cascade(tmp_path):
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(FIXTURE, db, write=True)
    with ecv.connect_vocab(db, write=True) as connection:
        source_id = connection.execute("SELECT id FROM vocab_sources").fetchone()[0]
        connection.execute("DELETE FROM vocab_sources WHERE id=?", (source_id,))
        connection.commit()
        assert ecv.count_table(connection, "external_concepts") == 0
        assert ecv.count_table(connection, "external_aliases") == 0
        assert ecv.count_table(connection, "external_hierarchy") == 0


# ---------------------------------------------------------------------------
#  dry-run / write / idempotency
# ---------------------------------------------------------------------------

def test_dry_run_does_not_create_or_mutate_db(tmp_path):
    db = tmp_path / "missing.sqlite"
    assert not db.exists()
    report = ecv.import_snapshot(FIXTURE, db, write=False)
    assert report.dry_run is True
    assert report.write is False
    assert report.counts.concepts == 4
    assert report.counts.aliases == 3
    assert report.counts.hierarchy == 3
    assert not db.exists()


def test_write_import_stores_source_concepts_aliases_hierarchy(tmp_path):
    db = tmp_path / "vocab.sqlite"
    report = ecv.import_snapshot(FIXTURE, db, write=True)
    assert report.write is True
    assert report.source == "test_ifc_fixture"
    assert report.version == "0.1.0"
    assert len(report.fingerprint) == 64
    with ecv.connect_vocab(db) as connection:
        source = connection.execute("SELECT * FROM vocab_sources").fetchone()
        assert source["source"] == "test_ifc_fixture"
        assert source["version"] == "0.1.0"
        assert source["fingerprint"] == report.fingerprint
        assert ecv.count_table(connection, "external_concepts") == 4
        assert ecv.count_table(connection, "external_aliases") == 3
        assert ecv.count_table(connection, "external_hierarchy") == 3
        wall = connection.execute(
            "SELECT * FROM external_concepts WHERE code='IfcWall'"
        ).fetchone()
        assert wall["preferred_label"] == "stěna"
        assert wall["language"] == "cs-CZ"
        assert wall["lookup_key"] == "stena"
        assert "buildingsmart" in wall["uri"]


def test_import_idempotent(tmp_path):
    db = tmp_path / "vocab.sqlite"
    first = ecv.import_snapshot(FIXTURE, db, write=True)
    second = ecv.import_snapshot(FIXTURE, db, write=True)
    assert first.fingerprint == second.fingerprint
    assert second.replaced_existing is True
    with ecv.connect_vocab(db) as connection:
        assert ecv.count_table(connection, "vocab_sources") == 1
        assert ecv.count_table(connection, "external_concepts") == 4
        assert ecv.count_table(connection, "external_aliases") == 3
        assert ecv.count_table(connection, "external_hierarchy") == 3
        codes = [
            row[0]
            for row in connection.execute(
                "SELECT code FROM external_concepts ORDER BY code"
            )
        ]
        assert codes == ["IfcBuiltElement", "IfcColumn", "IfcSlab", "IfcWall"]


# ---------------------------------------------------------------------------
#  API / hierarchy / lookup
# ---------------------------------------------------------------------------

def test_find_by_lookup_key_accent_insensitive(tmp_path):
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(FIXTURE, db, write=True)
    with ecv.connect_vocab(db) as connection:
        by_diacritic = ecv.find_by_lookup_key(connection, "stěna")
        by_plain = ecv.find_by_lookup_key(connection, "stena")
        assert {row["code"] for row in by_diacritic} == {"IfcWall"}
        assert {row["code"] for row in by_plain} == {"IfcWall"}


def test_get_concept_by_uri_and_hierarchy(tmp_path):
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(FIXTURE, db, write=True)
    with ecv.connect_vocab(db) as connection:
        parent = ecv.get_concept_by_uri(
            connection,
            "https://identifier.buildingsmart.org/uri/buildingsmart/ifc/4.3/class/IfcBuiltElement",
        )
        assert parent is not None
        children = ecv.get_children(connection, int(parent["id"]))
        assert {row["code"] for row in children} == {
            "IfcWall",
            "IfcColumn",
            "IfcSlab",
        }
        wall = connection.execute(
            "SELECT id FROM external_concepts WHERE code='IfcWall'"
        ).fetchone()
        parents = ecv.get_parents(connection, int(wall["id"]))
        assert [row["code"] for row in parents] == ["IfcBuiltElement"]


def test_alias_is_not_hierarchy_edge(tmp_path):
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(FIXTURE, db, write=True)
    with ecv.connect_vocab(db) as connection:
        # English alias "Wall" resolves via aliases, not hierarchy.
        hits = ecv.find_by_lookup_key(connection, "Wall")
        assert {row["code"] for row in hits} == {"IfcWall"}
        assert {row["match_kind"] for row in hits} == {"alias"}
        hierarchy_labels = {
            row[0]
            for row in connection.execute(
                "SELECT relation_type FROM external_hierarchy"
            )
        }
        assert hierarchy_labels == {"IS_A"}
        assert ecv.count_table(connection, "external_hierarchy") == 3


# ---------------------------------------------------------------------------
#  provenance / isolation from construction knowledge
# ---------------------------------------------------------------------------

def test_external_data_does_not_enter_construction_knowledge(tmp_path):
    vocab_db = tmp_path / "vocab.sqlite"
    knowledge_db = tmp_path / "knowledge.sqlite"
    ecv.import_snapshot(FIXTURE, vocab_db, write=True)

    with sqlite3.connect(knowledge_db) as connection:
        connection.execute(
            "CREATE TABLE documents("
            "id INTEGER PRIMARY KEY, name TEXT, path TEXT, relative_path TEXT,"
            " content_hash TEXT, mtime REAL, size INTEGER)"
        )
        ck.ensure_knowledge_schema(connection)
        connection.commit()
        for table in ck.KNOWLEDGE_TABLES:
            if table == "concept_categories":
                assert ck.count_rows(connection, table) == 1  # UNCLASSIFIED seed
            else:
                assert ck.count_rows(connection, table) == 0


def test_cli_dry_run_and_write(tmp_path):
    db = tmp_path / "cli.sqlite"
    dry_code = ecv.main(["--snapshot", str(FIXTURE), "--db", str(db)])
    assert dry_code == 0
    assert not db.exists()
    write_code = ecv.main(["--snapshot", str(FIXTURE), "--db", str(db), "--write"])
    assert write_code == 0
    assert db.is_file()


# ---------------------------------------------------------------------------
#  runtime isolation
# ---------------------------------------------------------------------------

def test_runtime_modules_do_not_import_external_vocab():
    for name in RUNTIME_MODULES:
        path = ROOT / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "external_construction_vocab", name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "external_construction_vocab", name


def test_feature_flags_unchanged():
    assert ai_search_config.CONSTRUCTION_KNOWLEDGE_ENABLED is False
    assert ai_search_config.DRAWING_METADATA_ADMISSION_ENABLED is True


def test_module_has_no_network_or_ifcopenshell_dependency():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for forbidden in ("urllib", "requests", "ifcopenshell", "httpx", "aiohttp"):
        assert forbidden not in imported
    assert "ai_search" not in imported
    assert "drawing_navigation" not in imported
    assert "construction_knowledge" not in imported
    assert "socket" not in imported
    # Docstring may mention bSDD/IFC as design context; runtime must not call them.
    assert "urllib.request" not in source
    assert "import ifcopenshell" not in source
    assert "import bsdd" not in source



def test_search_path_does_not_touch_vocab_open(monkeypatch):
    """Representative import of search stack must not open the sidecar."""

    def boom(*_a, **_k):
        raise AssertionError("external vocab opened from search path")

    monkeypatch.setattr(ecv, "connect_vocab", boom)
    monkeypatch.setattr(ecv, "import_snapshot", boom)
    # Re-importing ai_search must succeed without calling vocab APIs.
    importlib.reload(importlib.import_module("ai_search_config"))
    import ai_search

    assert ai_search.CONSTRUCTION_KNOWLEDGE_ENABLED is False
    assert "external_construction_vocab" not in getattr(ai_search, "__dict__", {})


def test_fixture_is_not_claimed_as_full_dictionary():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert payload["source"] == "test_ifc_fixture"
    assert payload["version"] == "0.1.0"
    assert len(payload["concepts"]) == 4
