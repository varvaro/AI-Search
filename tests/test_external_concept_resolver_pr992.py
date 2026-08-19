"""PR9.9.2 — offline external concept resolver prototype."""
from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import ai_search_config
import external_concept_resolver as ecr
import external_construction_vocab as ecv
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "external_vocab_mini.json"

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


@pytest.fixture()
def vocab_db(tmp_path: Path) -> Path:
    db = tmp_path / "vocab.sqlite"
    report = ecv.import_snapshot(FIXTURE, db, write=True)
    assert report.write is True
    return db


def _codes(matches: list[ecr.ExternalConceptMatch]) -> list[str | None]:
    return [m.code for m in matches]


# ---------------------------------------------------------------------------
#  exact / accent / case / whitespace
# ---------------------------------------------------------------------------

def test_sten_canonical_resolves_ifcwall(vocab_db: Path):
    matches = ecr.resolve_external_concepts(vocab_db, "stěna")
    assert _codes(matches) == ["IfcWall"]
    assert matches[0].match_kind == "preferred_label"
    assert matches[0].preferred_label == "stěna"
    assert matches[0].matched_text == "stěna"


def test_stena_accent_insensitive(vocab_db: Path):
    matches = ecr.resolve_external_concepts(vocab_db, "stena")
    assert _codes(matches) == ["IfcWall"]
    assert matches[0].uri.endswith("/IfcWall")


def test_case_normalization(vocab_db: Path):
    assert _codes(ecr.resolve_external_concepts(vocab_db, "STĚNA")) == ["IfcWall"]


def test_whitespace_normalization(vocab_db: Path):
    assert _codes(ecr.resolve_external_concepts(vocab_db, "  stěna  ")) == ["IfcWall"]


def test_sloup_and_deska(vocab_db: Path):
    assert _codes(ecr.resolve_external_concepts(vocab_db, "sloup")) == ["IfcColumn"]
    assert _codes(ecr.resolve_external_concepts(vocab_db, "deska")) == ["IfcSlab"]


# ---------------------------------------------------------------------------
#  negatives / no invention
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "token",
    ["strop", "monolit", "VZT", "TZB", "výztuž", "vyztuz", "základ", ""],
)
def test_no_invented_matches(vocab_db: Path, token: str):
    assert ecr.resolve_external_concepts(vocab_db, token) == []


def test_manual_pilot_matrix(vocab_db: Path):
    expected = {
        "stěna": ["IfcWall"],
        "stena": ["IfcWall"],
        "sloup": ["IfcColumn"],
        "deska": ["IfcSlab"],
        "strop": [],
        "monolit": [],
        "výztuž": [],
        "vyztuz": [],
        "základ": [],
        "VZT": [],
        "TZB": [],
    }
    for query, codes in expected.items():
        assert _codes(ecr.resolve_external_concepts(vocab_db, query)) == codes, query


# ---------------------------------------------------------------------------
#  alias + dedupe + provenance
# ---------------------------------------------------------------------------

def test_explicit_alias_resolves_canonical(vocab_db: Path):
    matches = ecr.resolve_external_concepts(vocab_db, "Wall")
    assert len(matches) == 1
    assert matches[0].code == "IfcWall"
    assert matches[0].match_kind == "alias"
    assert matches[0].matched_text == "Wall"
    assert matches[0].preferred_label == "stěna"
    assert matches[0].source == "test_ifc_fixture"
    assert matches[0].version == "0.1.0"
    assert matches[0].language == "cs-CZ"
    assert "buildingsmart" in matches[0].uri


def test_preferred_wins_over_alias_same_concept(tmp_path: Path):
    """When preferred and alias share a lookup key, preferred_label wins once."""
    snapshot = {
        "source": "dedupe_fixture",
        "version": "1",
        "default_language": "cs-CZ",
        "concepts": [
            {
                "uri": "urn:test:Wall",
                "code": "IfcWall",
                "preferred_label": "stěna",
                "language": "cs-CZ",
                "aliases": [{"alias": "stena", "language": "cs-CZ"}],
            }
        ],
        "hierarchy": [],
    }
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(
        __import__("json").dumps(snapshot, ensure_ascii=False), encoding="utf-8"
    )
    db = tmp_path / "dedupe.sqlite"
    ecv.import_snapshot(snap_path, db, write=True)
    matches = ecr.resolve_external_concepts(db, "stena")
    assert len(matches) == 1
    assert matches[0].match_kind == "preferred_label"
    assert matches[0].matched_text == "stěna"


def test_deterministic_ordering_multiple_concepts(tmp_path: Path):
    snapshot = {
        "source": "order_fixture",
        "version": "1",
        "concepts": [
            {
                "uri": "urn:test:B",
                "code": "B",
                "preferred_label": "alpha",
                "language": "en",
                "aliases": [],
            },
            {
                "uri": "urn:test:A",
                "code": "A",
                "preferred_label": "alpha",
                "language": "en",
                "aliases": [],
            },
        ],
        "hierarchy": [],
    }
    snap_path = tmp_path / "order.json"
    snap_path.write_text(
        __import__("json").dumps(snapshot, ensure_ascii=False), encoding="utf-8"
    )
    db = tmp_path / "order.sqlite"
    ecv.import_snapshot(snap_path, db, write=True)
    first = _codes(ecr.resolve_external_concepts(db, "alpha"))
    second = _codes(ecr.resolve_external_concepts(db, "alpha"))
    assert first == second == ["A", "B"]


def test_provenance_fields_complete(vocab_db: Path):
    match = ecr.resolve_external_concepts(vocab_db, "sloup")[0]
    data = match.as_dict()
    for key in (
        "source",
        "version",
        "uri",
        "code",
        "preferred_label",
        "language",
        "match_kind",
        "matched_text",
        "lookup_key",
    ):
        assert key in data
        assert data[key] is not None or key == "code"


# ---------------------------------------------------------------------------
#  read-only / errors / no hierarchy synonymy
# ---------------------------------------------------------------------------

def test_missing_db_raises(tmp_path: Path):
    with pytest.raises(ecr.ResolverError, match="does not exist"):
        ecr.resolve_external_concepts(tmp_path / "missing.sqlite", "stěna")


def test_missing_schema_raises(tmp_path: Path):
    db = tmp_path / "empty.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE unrelated(id INTEGER)")
        connection.commit()
    with pytest.raises(ecr.ResolverError, match="missing required tables"):
        ecr.resolve_external_concepts(db, "stěna")


def test_resolver_does_not_create_db(tmp_path: Path):
    missing = tmp_path / "never_created.sqlite"
    with pytest.raises(ecr.ResolverError):
        ecr.resolve_external_concepts(missing, "stěna")
    assert not missing.exists()


def test_hierarchy_not_used_as_synonyms(vocab_db: Path):
    # Parent preferred label does not pull children.
    parent = ecr.resolve_external_concepts(vocab_db, "Built Element")
    assert _codes(parent) == ["IfcBuiltElement"]
    # Child does not pull parent/siblings.
    wall = ecr.resolve_external_concepts(vocab_db, "stěna")
    assert _codes(wall) == ["IfcWall"]
    assert "IfcBuiltElement" not in _codes(wall)
    assert "IfcColumn" not in _codes(wall)
    assert "IfcSlab" not in _codes(wall)


# ---------------------------------------------------------------------------
#  runtime isolation / flags / CLI
# ---------------------------------------------------------------------------

def test_runtime_modules_do_not_import_resolver():
    for name in RUNTIME_MODULES:
        path = ROOT / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "external_concept_resolver", name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert (
                    node.module.split(".")[0] != "external_concept_resolver"
                ), name


def test_ai_search_does_not_import_resolver_module():
    """PR9.9.3 may gate SearchTrace annotation on the config flag, but must not
    import the resolver module itself (annotation leaf is lazy-imported only)."""
    source = (ROOT / "ai_search.py").read_text(encoding="utf-8")
    assert "external_concept_resolver" not in source
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {
                    "external_concept_resolver",
                    "external_query_annotation",
                }
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {
                "external_concept_resolver",
                "external_query_annotation",
            }


def test_feature_flags():
    assert ai_search_config.EXTERNAL_CONCEPT_RESOLVER_ENABLED is False
    assert ai_search_config.CONSTRUCTION_KNOWLEDGE_ENABLED is False
    assert ai_search_config.DRAWING_METADATA_ADMISSION_ENABLED is True


def test_cli_readonly_resolve(vocab_db: Path, capsys):
    code = ecr.main(["--db", str(vocab_db), "--query", "stena"])
    assert code == 0
    out = capsys.readouterr().out
    assert "lookup_key: stena" in out
    assert "IfcWall" in out
    assert "match: preferred_label" in out
    assert "stěna" in out


def test_cli_missing_db(tmp_path: Path, capsys):
    code = ecr.main(["--db", str(tmp_path / "no.sqlite"), "--query", "stena"])
    assert code == 2
    err = capsys.readouterr().err
    assert "resolve refused" in err


def test_module_has_no_network_imports():
    tree = ast.parse(Path(ecr.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for forbidden in ("urllib", "requests", "ifcopenshell", "ai_search", "httpx"):
        assert forbidden not in imported
    assert "external_construction_vocab" in imported
