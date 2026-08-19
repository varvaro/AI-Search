"""PR9.9.4 — curated local ↔ external concept mappings (sidecar only)."""
from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from pathlib import Path

import construction_concept_extractor as ex
import construction_knowledge as ck
import external_concept_mapping as ecm
import external_concept_resolver as ecr
import external_construction_vocab as ecv
import external_query_annotation as eqa
import pytest

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mini.json"
MAP_FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mappings_mini.json"

WALL_URI = (
    "https://identifier.buildingsmart.org/uri/buildingsmart/ifc/4.3/class/IfcWall"
)
COLUMN_URI = (
    "https://identifier.buildingsmart.org/uri/buildingsmart/ifc/4.3/class/IfcColumn"
)
SLAB_URI = (
    "https://identifier.buildingsmart.org/uri/buildingsmart/ifc/4.3/class/IfcSlab"
)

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

RUNTIME_MODULES = (
    "ai_search.py",
    "external_query_annotation.py",
    "drawing_navigation.py",
    "drawing_metadata_admission.py",
    "drawing_local_evidence.py",
    "query_expansion.py",
    "document_class_affinity.py",
    "construction_knowledge.py",
    "construction_knowledge_backfill.py",
    "construction_concept_extractor.py",
    "external_concept_resolver.py",
)


def _count_mappings(db: Path) -> int:
    with ecv.connect_vocab(db, write=False) as connection:
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='local_external_mappings'"
        ).fetchone() is None:
            return 0
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM local_external_mappings"
            ).fetchone()[0]
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_project_db(path: Path, terms: list[tuple[str, str]]) -> Path:
    """Create a minimal real knowledge schema with the given (category, term) rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(DOCUMENTS_DDL)
    ck.ensure_knowledge_schema(connection)
    for category_code, canonical in terms:
        category_id = ck.get_or_create_category(
            connection,
            category_code,
            name=ex.CATEGORY_NAMES.get(category_code, category_code),
        )
        ck.upsert_construction_term(
            connection, canonical, origin="seed", category_id=category_id
        )
    connection.commit()
    connection.close()
    return path


@pytest.fixture
def project_db(tmp_path: Path) -> Path:
    return _seed_project_db(
        tmp_path / "project.sqlite3",
        [
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "stěna"),
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "sloup"),
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "strop"),
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "výztuž"),
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "základ"),
        ],
    )


@pytest.fixture
def vocab_db(tmp_path: Path) -> Path:
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(VOCAB_FIXTURE, db, write=True)
    return db


@pytest.fixture
def mapped_db(vocab_db: Path, project_db: Path) -> Path:
    report = ecm.import_curated_mappings(
        MAP_FIXTURE, vocab_db, project_db, write=True
    )
    assert report.written == 2
    return vocab_db


# ---------------------------------------------------------------------------
# A. schema upgrade
# ---------------------------------------------------------------------------

def test_schema_upgrade_preserves_vocab_and_adds_mapping_table(tmp_path: Path):
    db = tmp_path / "vocab.sqlite"
    ecv.import_snapshot(VOCAB_FIXTURE, db, write=True)
    with ecv.connect_vocab(db, write=False) as connection:
        before_concepts = ecv.count_table(connection, "external_concepts")
        before_aliases = ecv.count_table(connection, "external_aliases")
        tables_before = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert "local_external_mappings" not in tables_before
    assert before_concepts == 4

    with ecv.connect_vocab(db, write=True) as connection:
        ecm.ensure_mapping_schema(connection)
        connection.commit()
        ecm.ensure_mapping_schema(connection)  # idempotent
        connection.commit()
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "local_external_mappings" in tables
        assert ecv.count_table(connection, "external_concepts") == before_concepts
        assert ecv.count_table(connection, "external_aliases") == before_aliases
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM local_external_mappings"
            ).fetchone()[0]
            == 0
        )


# ---------------------------------------------------------------------------
# B/C/D. exact curated mapping, provenance, idempotency
# ---------------------------------------------------------------------------

def test_exact_curated_mappings_and_provenance(mapped_db: Path):
    wall = ecm.get_external_mappings_for_local_term(
        mapped_db,
        local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
        local_text="stěna",
    )
    assert len(wall) == 1
    assert wall[0].external_uri == WALL_URI
    assert wall[0].external_code == "IfcWall"
    assert wall[0].preferred_label == "stěna"
    assert wall[0].mapping_type == ecm.MAPPING_TYPE_EXACT
    assert wall[0].origin == ecm.ORIGIN_CURATED
    assert wall[0].local_normalized_text == ck.normalize_construction_term("stěna")

    column = ecm.get_external_mappings_for_local_term(
        mapped_db,
        local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
        local_text="sloup",
    )
    assert len(column) == 1
    assert column[0].external_code == "IfcColumn"
    assert column[0].mapping_type == ecm.MAPPING_TYPE_EXACT
    assert column[0].origin == ecm.ORIGIN_CURATED

    reverse = ecm.get_local_mappings_for_external_uri(mapped_db, WALL_URI)
    assert len(reverse) == 1
    assert reverse[0].local_normalized_text == "stěna"


def test_import_idempotent(vocab_db: Path, project_db: Path):
    first = ecm.import_curated_mappings(
        MAP_FIXTURE, vocab_db, project_db, write=True
    )
    second = ecm.import_curated_mappings(
        MAP_FIXTURE, vocab_db, project_db, write=True
    )
    assert first.written == 2
    assert second.written == 0
    assert second.skipped_existing == 2
    assert _count_mappings(vocab_db) == 2


def test_dry_run_does_not_write(vocab_db: Path, project_db: Path):
    report = ecm.import_curated_mappings(
        MAP_FIXTURE, vocab_db, project_db, write=False
    )
    assert report.dry_run is True
    assert report.accepted == 2
    assert report.written == 0
    with ecv.connect_vocab(vocab_db, write=False) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "local_external_mappings" not in tables


# ---------------------------------------------------------------------------
# E/F. missing / ambiguous local term
# ---------------------------------------------------------------------------

def test_missing_local_term_rejected(vocab_db: Path, tmp_path: Path):
    project = _seed_project_db(
        tmp_path / "project_only_sloup.sqlite3",
        [(ex.CATEGORY_STRUCTURAL_ELEMENT, "sloup")],
    )
    with pytest.raises(ecm.MappingError, match="no construction_terms"):
        ecm.import_curated_mappings(MAP_FIXTURE, vocab_db, project, write=True)


def test_category_required_for_same_normalized_across_categories(
    vocab_db: Path, tmp_path: Path
):
    project = _seed_project_db(
        tmp_path / "project_dual.sqlite3",
        [
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "sloup"),
            (ex.CATEGORY_DISCIPLINE, "sloup"),
            (ex.CATEGORY_STRUCTURAL_ELEMENT, "stěna"),
        ],
    )
    # Wrong category → missing for STRUCTURAL_ELEMENT stěna is fine; for sloup
    # wrong category must not match STRUCTURAL mapping identity.
    wrong = ecm.validate_local_mapping(
        project, ex.CATEGORY_DISCIPLINE, "stěna"
    )
    assert wrong.ok is False
    right = ecm.validate_local_mapping(
        project, ex.CATEGORY_STRUCTURAL_ELEMENT, "sloup"
    )
    assert right.ok is True
    report = ecm.import_curated_mappings(
        MAP_FIXTURE, vocab_db, project, write=True
    )
    assert report.written == 2
    # Discipline-category "sloup" is a different local identity — no mapping.
    assert (
        ecm.get_external_mappings_for_local_term(
            vocab_db,
            local_category=ex.CATEGORY_DISCIPLINE,
            local_text="sloup",
        )
        == []
    )


# ---------------------------------------------------------------------------
# G/H. missing external / invalid type / origin
# ---------------------------------------------------------------------------

def test_unknown_external_uri_rejected(vocab_db: Path, project_db: Path, tmp_path: Path):
    bad = tmp_path / "bad_uri.json"
    bad.write_text(
        json.dumps(
            {
                "source": "test",
                "mappings": [
                    {
                        "local_category": "STRUCTURAL_ELEMENT",
                        "local_term": "stěna",
                        "external_uri": "https://example.invalid/IfcFake",
                        "mapping_type": "EXACT_CONCEPT",
                        "origin": "curated",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ecm.MappingError, match="unknown external_uri"):
        ecm.import_curated_mappings(bad, vocab_db, project_db, write=True)


def test_invalid_mapping_type_rejected(project_db: Path, tmp_path: Path):
    bad = tmp_path / "bad_type.json"
    bad.write_text(
        json.dumps(
            {
                "source": "test",
                "mappings": [
                    {
                        "local_category": "STRUCTURAL_ELEMENT",
                        "local_term": "stěna",
                        "external_uri": WALL_URI,
                        "mapping_type": "SYNONYM",
                        "origin": "curated",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ecm.MappingError, match="invalid mapping_type"):
        ecm.import_curated_mappings(bad, None, project_db, write=False)


def test_non_curated_origin_rejected(project_db: Path, tmp_path: Path):
    bad = tmp_path / "bad_origin.json"
    bad.write_text(
        json.dumps(
            {
                "source": "test",
                "mappings": [
                    {
                        "local_category": "STRUCTURAL_ELEMENT",
                        "local_term": "stěna",
                        "external_uri": WALL_URI,
                        "mapping_type": "EXACT_CONCEPT",
                        "origin": "inferred",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ecm.MappingError, match="origin must be"):
        ecm.import_curated_mappings(bad, None, project_db, write=False)


# ---------------------------------------------------------------------------
# I/J. no automatic inference; strop safety
# ---------------------------------------------------------------------------

def test_resolver_match_does_not_create_mapping(vocab_db: Path):
    matches = ecr.resolve_external_concepts(vocab_db, "stěna")
    assert matches and matches[0].code == "IfcWall"
    assert (
        ecm.get_external_mappings_for_local_term(
            vocab_db,
            local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
            local_text="stěna",
        )
        == []
    )


def test_hierarchy_and_aliases_do_not_create_mappings(vocab_db: Path):
    # Parent/child exist in fixture; aliases exist — still no mapping rows.
    with ecv.connect_vocab(vocab_db, write=False) as connection:
        assert ecv.count_table(connection, "external_hierarchy") >= 1
        assert ecv.count_table(connection, "external_aliases") >= 1
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert "local_external_mappings" not in tables
    assert ecm.get_local_mappings_for_external_uri(vocab_db, WALL_URI) == []
    assert ecm.get_local_mappings_for_external_uri(vocab_db, SLAB_URI) == []


def test_strop_has_no_automatic_slab_mapping(mapped_db: Path):
    assert (
        ecm.get_external_mappings_for_local_term(
            mapped_db,
            local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
            local_text="strop",
        )
        == []
    )
    assert ecm.get_local_mappings_for_external_uri(mapped_db, SLAB_URI) == []
    payload = json.loads(MAP_FIXTURE.read_text(encoding="utf-8"))
    terms = {row["local_term"] for row in payload["mappings"]}
    assert "strop" not in terms
    assert "deska" not in terms
    assert "monolit" not in terms


# ---------------------------------------------------------------------------
# K. accent semantics
# ---------------------------------------------------------------------------

def test_local_identity_preserves_diacritics_unlike_external_lookup(mapped_db: Path):
    local_norm = ck.normalize_construction_term("stěna")
    folded = ecv.normalize_external_lookup_key("stěna")
    assert local_norm == "stěna"
    assert folded == "stena"
    assert local_norm != folded

    # Local identity lookup uses construction-term normalization (diacritics kept).
    by_diacritic = ecm.get_external_mappings_for_local_term(
        mapped_db,
        local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
        local_text="STĚNA",
    )
    assert len(by_diacritic) == 1
    assert by_diacritic[0].preferred_label == "stěna"
    assert "ě" in by_diacritic[0].preferred_label

    # Accent-stripped "stena" is a different local normalized_text — no mapping.
    assert (
        ecm.get_external_mappings_for_local_term(
            mapped_db,
            local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
            local_text="stena",
        )
        == []
    )


# ---------------------------------------------------------------------------
# L. read-only project validation
# ---------------------------------------------------------------------------

def test_validate_local_mapping_read_only(project_db: Path):
    before = _sha256(project_db)
    result = ecm.validate_local_mapping(
        project_db, ex.CATEGORY_STRUCTURAL_ELEMENT, "stěna"
    )
    assert result.ok is True
    assert result.term_id is not None
    assert result.canonical_text == "stěna"
    assert _sha256(project_db) == before


def test_missing_project_db_fails_cleanly(tmp_path: Path):
    missing = tmp_path / "nope.sqlite3"
    result = ecm.validate_local_mapping(
        missing, ex.CATEGORY_STRUCTURAL_ELEMENT, "stěna"
    )
    assert result.ok is False
    assert "does not exist" in (result.error or "")


def test_write_requires_project_db_by_default(vocab_db: Path):
    with pytest.raises(ecm.MappingError, match="project DB path is required"):
        ecm.import_curated_mappings(MAP_FIXTURE, vocab_db, None, write=False)


# ---------------------------------------------------------------------------
# M. runtime isolation
# ---------------------------------------------------------------------------

def test_runtime_modules_do_not_import_mapping_layer():
    forbidden = {"external_concept_mapping"}
    for name in RUNTIME_MODULES:
        path = ROOT / name
        assert path.is_file(), name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, name


def test_mapping_module_does_not_import_search_stack():
    tree = ast.parse(Path(ecm.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for name in (
        "ai_search",
        "external_query_annotation",
        "query_expansion",
        "drawing_navigation",
        "drawing_metadata_admission",
        "external_concept_resolver",
    ):
        assert name not in imported


# ---------------------------------------------------------------------------
# N. annotation isolation (PR9.9.3 unchanged; does not consult mappings)
# ---------------------------------------------------------------------------

def test_annotation_still_works_without_consulting_mappings(mapped_db: Path):
    payload = eqa.annotate_query_external_concepts("stena", mapped_db)
    assert payload["status"] == "ok"
    assert payload["annotations"][0]["code"] == "IfcWall"
    assert payload["annotations"][0]["preferred_label"] == "stěna"
    # Annotation path never reads local_external_mappings — only resolver labels.
    tree = ast.parse(Path(eqa.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "external_concept_mapping"
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "external_concept_mapping"


def test_cli_main_dry_run(vocab_db: Path, project_db: Path, capsys):
    code = ecm.main(
        [
            "--mappings",
            str(MAP_FIXTURE),
            "--db",
            str(vocab_db),
            "--project-db",
            str(project_db),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    with ecv.connect_vocab(vocab_db, write=False) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "local_external_mappings" not in tables


def test_cli_write_mappings(vocab_db: Path, project_db: Path, capsys):
    code = ecm.main(
        [
            "--mappings",
            str(MAP_FIXTURE),
            "--db",
            str(vocab_db),
            "--project-db",
            str(project_db),
            "--write-mappings",
        ]
    )
    assert code == 0
    assert "WRITE" in capsys.readouterr().out
    wall = ecm.get_external_mappings_for_local_term(
        vocab_db,
        local_category=ex.CATEGORY_STRUCTURAL_ELEMENT,
        local_text="stěna",
    )
    assert wall[0].external_code == "IfcWall"
