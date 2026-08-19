"""PR9.9.1 — offline external construction vocabulary foundation (bSDD/IFC-ready).

Sidecar SQLite store for versioned external concepts. WRITE/IMPORT only via an
explicit maintenance CLI. Nothing in the search, ranking, QE, admission, or
drawing-navigation path imports or reads this module.

Does NOT:
  * call live bSDD / network APIs
  * depend on IfcOpenShell at runtime
  * write into construction_terms / concept_evidence / document_concepts
  * enable CONSTRUCTION_KNOWLEDGE_ENABLED
  * represent aliases as hierarchy, or project equivalence as relations
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_WHITESPACE = re.compile(r"\s+")

HIERARCHY_RELATION_IS_A = "IS_A"
ALLOWED_HIERARCHY_RELATIONS = frozenset({HIERARCHY_RELATION_IS_A})

DEFAULT_SIDECAR_NAME = "external_construction_vocab.sqlite"

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS vocab_sources(
        id               INTEGER PRIMARY KEY,
        source           TEXT NOT NULL,
        version          TEXT NOT NULL,
        default_language TEXT NULL,
        fingerprint      TEXT NOT NULL,
        imported_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(source, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS external_concepts(
        id              INTEGER PRIMARY KEY,
        source_id       INTEGER NOT NULL REFERENCES vocab_sources(id)
                        ON DELETE CASCADE,
        uri             TEXT NOT NULL,
        code            TEXT NOT NULL,
        preferred_label TEXT NOT NULL,
        language        TEXT NOT NULL,
        lookup_key      TEXT NOT NULL,
        concept_kind    TEXT NULL,
        UNIQUE(source_id, uri)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS external_aliases(
        id         INTEGER PRIMARY KEY,
        concept_id INTEGER NOT NULL REFERENCES external_concepts(id)
                   ON DELETE CASCADE,
        alias      TEXT NOT NULL,
        language   TEXT NOT NULL,
        lookup_key TEXT NOT NULL,
        UNIQUE(concept_id, language, alias)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS external_hierarchy(
        parent_concept_id INTEGER NOT NULL REFERENCES external_concepts(id)
                          ON DELETE CASCADE,
        child_concept_id  INTEGER NOT NULL REFERENCES external_concepts(id)
                          ON DELETE CASCADE,
        relation_type     TEXT NOT NULL
                          CHECK(relation_type IN ('{HIERARCHY_RELATION_IS_A}')),
        PRIMARY KEY(parent_concept_id, child_concept_id, relation_type),
        CHECK(parent_concept_id <> child_concept_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ext_concepts_code"
    " ON external_concepts(source_id, code)",
    "CREATE INDEX IF NOT EXISTS idx_ext_concepts_lookup"
    " ON external_concepts(lookup_key)",
    "CREATE INDEX IF NOT EXISTS idx_ext_aliases_lookup"
    " ON external_aliases(lookup_key)",
    "CREATE INDEX IF NOT EXISTS idx_ext_hierarchy_parent"
    " ON external_hierarchy(parent_concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_ext_hierarchy_child"
    " ON external_hierarchy(child_concept_id)",
)

VOCAB_TABLES = (
    "vocab_sources",
    "external_concepts",
    "external_aliases",
    "external_hierarchy",
)


class VocabError(RuntimeError):
    """Refuse to import or open an invalid vocabulary snapshot/database."""


@dataclass(frozen=True)
class ImportCounts:
    sources: int = 0
    concepts: int = 0
    aliases: int = 0
    hierarchy: int = 0


@dataclass
class ImportReport:
    dry_run: bool
    write: bool
    source: str
    version: str
    fingerprint: str
    snapshot_path: str
    db_path: str | None
    counts: ImportCounts
    replaced_existing: bool = False
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "write": self.write,
            "source": self.source,
            "version": self.version,
            "fingerprint": self.fingerprint,
            "snapshot_path": self.snapshot_path,
            "db_path": self.db_path,
            "counts": asdict(self.counts),
            "replaced_existing": self.replaced_existing,
            "errors": list(self.errors),
        }


def normalize_external_lookup_key(text: str) -> str:
    """Accent-insensitive local lookup key. Does not mutate canonical labels.

    NFC compose → casefold → NFC → NFD → strip combining marks → whitespace.
    So lookup_key("stěna") == lookup_key("stena") while preferred labels keep
    Czech diacritics in storage.
    """
    composed = unicodedata.normalize("NFC", text or "")
    folded = unicodedata.normalize("NFC", composed.casefold())
    decomposed = unicodedata.normalize("NFD", folded)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _WHITESPACE.sub(" ", stripped).strip()


def connect_vocab(db_path: Path, *, write: bool = False) -> sqlite3.Connection:
    """Open the sidecar DB. Write mode creates the file; read mode requires it."""
    path = Path(db_path)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
    else:
        if not path.is_file():
            raise VocabError(f"vocabulary database does not exist: {path}")
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def ensure_vocab_schema(connection: sqlite3.Connection) -> None:
    """Idempotent DDL for the sidecar vocabulary tables."""
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)


def _canonical_snapshot_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _fingerprint_payload(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_snapshot_bytes(payload)).hexdigest()


def load_snapshot(path: Path) -> dict[str, Any]:
    """Load and structurally validate a vocabulary snapshot JSON file."""
    snapshot_path = Path(path)
    if not snapshot_path.is_file():
        raise VocabError(f"snapshot not found: {snapshot_path}")
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VocabError(f"invalid JSON snapshot: {exc}") from exc
    if not isinstance(payload, dict):
        raise VocabError("snapshot root must be an object")
    return _validate_snapshot(payload)


def _require_nonempty_str(row: dict[str, Any], key: str, ctx: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise VocabError(f"{ctx}: missing/empty {key!r}")
    return value.strip()


def _validate_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    source = payload.get("source")
    version = payload.get("version")
    if not isinstance(source, str) or not source.strip():
        raise VocabError("snapshot.source is required")
    if not isinstance(version, str) or not version.strip():
        raise VocabError("snapshot.version is required")
    default_language = payload.get("default_language")
    if default_language is not None and (
        not isinstance(default_language, str) or not default_language.strip()
    ):
        raise VocabError("snapshot.default_language must be a non-empty string when set")

    concepts = payload.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        raise VocabError("snapshot.concepts must be a non-empty list")

    codes: set[str] = set()
    uris: set[str] = set()
    normalized_concepts: list[dict[str, Any]] = []
    for index, raw in enumerate(concepts):
        ctx = f"concepts[{index}]"
        if not isinstance(raw, dict):
            raise VocabError(f"{ctx} must be an object")
        uri = _require_nonempty_str(raw, "uri", ctx)
        code = _require_nonempty_str(raw, "code", ctx)
        preferred_label = _require_nonempty_str(raw, "preferred_label", ctx)
        language = _require_nonempty_str(raw, "language", ctx)
        if uri in uris:
            raise VocabError(f"duplicate concept uri: {uri}")
        if code in codes:
            raise VocabError(f"duplicate concept code: {code}")
        uris.add(uri)
        codes.add(code)
        aliases_raw = raw.get("aliases") or []
        if not isinstance(aliases_raw, list):
            raise VocabError(f"{ctx}.aliases must be a list")
        aliases: list[dict[str, str]] = []
        seen_alias: set[tuple[str, str]] = set()
        for a_index, alias_row in enumerate(aliases_raw):
            a_ctx = f"{ctx}.aliases[{a_index}]"
            if not isinstance(alias_row, dict):
                raise VocabError(f"{a_ctx} must be an object")
            alias = _require_nonempty_str(alias_row, "alias", a_ctx)
            alias_language = _require_nonempty_str(alias_row, "language", a_ctx)
            key = (alias_language, alias)
            if key in seen_alias:
                raise VocabError(f"{a_ctx}: duplicate alias for language")
            seen_alias.add(key)
            aliases.append({"alias": alias, "language": alias_language})
        kind = raw.get("concept_kind")
        if kind is not None and (not isinstance(kind, str) or not kind.strip()):
            raise VocabError(f"{ctx}.concept_kind must be a non-empty string when set")
        normalized_concepts.append(
            {
                "uri": uri,
                "code": code,
                "preferred_label": preferred_label,
                "language": language,
                "aliases": aliases,
                "concept_kind": kind.strip() if isinstance(kind, str) else None,
            }
        )

    hierarchy_raw = payload.get("hierarchy") or []
    if not isinstance(hierarchy_raw, list):
        raise VocabError("snapshot.hierarchy must be a list")
    hierarchy: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for index, edge in enumerate(hierarchy_raw):
        ctx = f"hierarchy[{index}]"
        if not isinstance(edge, dict):
            raise VocabError(f"{ctx} must be an object")
        parent = _require_nonempty_str(edge, "parent_code", ctx)
        child = _require_nonempty_str(edge, "child_code", ctx)
        relation = _require_nonempty_str(edge, "relation_type", ctx)
        if relation not in ALLOWED_HIERARCHY_RELATIONS:
            raise VocabError(f"{ctx}: unsupported relation_type {relation!r}")
        if parent == child:
            raise VocabError(f"{ctx}: parent_code and child_code must differ")
        if parent not in codes or child not in codes:
            raise VocabError(f"{ctx}: parent/child codes must exist in concepts")
        key = (parent, child, relation)
        if key in seen_edges:
            raise VocabError(f"{ctx}: duplicate hierarchy edge")
        seen_edges.add(key)
        hierarchy.append(
            {"parent_code": parent, "child_code": child, "relation_type": relation}
        )

    return {
        "source": source.strip(),
        "version": version.strip(),
        "default_language": (
            default_language.strip() if isinstance(default_language, str) else None
        ),
        "concepts": normalized_concepts,
        "hierarchy": hierarchy,
    }


def _count_snapshot(payload: dict[str, Any]) -> ImportCounts:
    aliases = sum(len(concept["aliases"]) for concept in payload["concepts"])
    return ImportCounts(
        sources=1,
        concepts=len(payload["concepts"]),
        aliases=aliases,
        hierarchy=len(payload["hierarchy"]),
    )


def import_snapshot(
    snapshot_path: Path | str,
    db_path: Path | str | None = None,
    *,
    write: bool = False,
) -> ImportReport:
    """Import a vocabulary snapshot. Dry-run by default (no DB mutation)."""
    path = Path(snapshot_path)
    payload = load_snapshot(path)
    fingerprint = _fingerprint_payload(payload)
    counts = _count_snapshot(payload)
    if not write:
        return ImportReport(
            dry_run=True,
            write=False,
            source=payload["source"],
            version=payload["version"],
            fingerprint=fingerprint,
            snapshot_path=str(path),
            db_path=str(db_path) if db_path is not None else None,
            counts=counts,
        )

    if db_path is None:
        raise VocabError("--db / db_path is required for --write")

    target = Path(db_path)
    connection = connect_vocab(target, write=True)
    replaced = False
    try:
        ensure_vocab_schema(connection)
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT id FROM vocab_sources WHERE source=? AND version=?",
            (payload["source"], payload["version"]),
        ).fetchone()
        if existing is not None:
            replaced = True
            connection.execute(
                "DELETE FROM vocab_sources WHERE id=?", (int(existing["id"]),)
            )
        cursor = connection.execute(
            "INSERT INTO vocab_sources(source, version, default_language, fingerprint)"
            " VALUES(?,?,?,?) RETURNING id",
            (
                payload["source"],
                payload["version"],
                payload["default_language"],
                fingerprint,
            ),
        )
        source_id = int(cursor.fetchone()[0])
        code_to_id: dict[str, int] = {}
        for concept in payload["concepts"]:
            lookup = normalize_external_lookup_key(concept["preferred_label"])
            if not lookup:
                raise VocabError(
                    f"empty lookup_key for label {concept['preferred_label']!r}"
                )
            row = connection.execute(
                "INSERT INTO external_concepts"
                "(source_id, uri, code, preferred_label, language, lookup_key, concept_kind)"
                " VALUES(?,?,?,?,?,?,?) RETURNING id",
                (
                    source_id,
                    concept["uri"],
                    concept["code"],
                    concept["preferred_label"],
                    concept["language"],
                    lookup,
                    concept["concept_kind"],
                ),
            ).fetchone()
            concept_id = int(row[0])
            code_to_id[concept["code"]] = concept_id
            for alias_row in concept["aliases"]:
                alias_lookup = normalize_external_lookup_key(alias_row["alias"])
                if not alias_lookup:
                    raise VocabError(f"empty lookup_key for alias {alias_row['alias']!r}")
                connection.execute(
                    "INSERT INTO external_aliases"
                    "(concept_id, alias, language, lookup_key) VALUES(?,?,?,?)",
                    (
                        concept_id,
                        alias_row["alias"],
                        alias_row["language"],
                        alias_lookup,
                    ),
                )
        for edge in payload["hierarchy"]:
            connection.execute(
                "INSERT INTO external_hierarchy"
                "(parent_concept_id, child_concept_id, relation_type) VALUES(?,?,?)",
                (
                    code_to_id[edge["parent_code"]],
                    code_to_id[edge["child_code"]],
                    edge["relation_type"],
                ),
            )
        connection.commit()
    except Exception:
        connection.rollback()
        connection.close()
        raise
    connection.close()
    return ImportReport(
        dry_run=False,
        write=True,
        source=payload["source"],
        version=payload["version"],
        fingerprint=fingerprint,
        snapshot_path=str(path),
        db_path=str(target),
        counts=counts,
        replaced_existing=replaced,
    )


def get_concept_by_uri(
    connection: sqlite3.Connection, uri: str, *, source: str | None = None
) -> sqlite3.Row | None:
    if source is None:
        return connection.execute(
            "SELECT c.* FROM external_concepts c WHERE c.uri=?", (uri,)
        ).fetchone()
    return connection.execute(
        "SELECT c.* FROM external_concepts c"
        " JOIN vocab_sources s ON s.id=c.source_id"
        " WHERE c.uri=? AND s.source=?",
        (uri, source),
    ).fetchone()


def find_by_lookup_key(
    connection: sqlite3.Connection, text: str
) -> list[sqlite3.Row]:
    key = normalize_external_lookup_key(text)
    if not key:
        return []
    concept_rows = connection.execute(
        "SELECT c.*, 'preferred' AS match_kind FROM external_concepts c"
        " WHERE c.lookup_key=?"
        " ORDER BY c.code",
        (key,),
    ).fetchall()
    alias_rows = connection.execute(
        "SELECT c.*, 'alias' AS match_kind FROM external_concepts c"
        " JOIN external_aliases a ON a.concept_id=c.id"
        " WHERE a.lookup_key=?"
        " ORDER BY c.code",
        (key,),
    ).fetchall()
    seen: set[int] = set()
    merged: list[sqlite3.Row] = []
    for row in list(concept_rows) + list(alias_rows):
        concept_id = int(row["id"])
        if concept_id in seen:
            continue
        seen.add(concept_id)
        merged.append(row)
    return merged


def get_children(connection: sqlite3.Connection, concept_id: int) -> list[sqlite3.Row]:
    return connection.execute(
        "SELECT c.* FROM external_concepts c"
        " JOIN external_hierarchy h ON h.child_concept_id=c.id"
        " WHERE h.parent_concept_id=? AND h.relation_type=?"
        " ORDER BY c.code",
        (concept_id, HIERARCHY_RELATION_IS_A),
    ).fetchall()


def get_parents(connection: sqlite3.Connection, concept_id: int) -> list[sqlite3.Row]:
    return connection.execute(
        "SELECT c.* FROM external_concepts c"
        " JOIN external_hierarchy h ON h.parent_concept_id=c.id"
        " WHERE h.child_concept_id=? AND h.relation_type=?"
        " ORDER BY c.code",
        (concept_id, HIERARCHY_RELATION_IS_A),
    ).fetchall()


def count_table(connection: sqlite3.Connection, table: str) -> int:
    if table not in VOCAB_TABLES:
        raise VocabError(f"unknown vocabulary table: {table}")
    return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def format_report(report: ImportReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "WRITE"
    lines = [
        f"external vocabulary import [{mode}]",
        f"  source={report.source!r} version={report.version!r}",
        f"  fingerprint={report.fingerprint}",
        f"  snapshot={report.snapshot_path}",
        f"  db={report.db_path}",
        f"  counts: sources={report.counts.sources}"
        f" concepts={report.counts.concepts}"
        f" aliases={report.counts.aliases}"
        f" hierarchy={report.counts.hierarchy}",
        f"  replaced_existing={report.replaced_existing}",
    ]
    if report.errors:
        lines.append(f"  errors={report.errors}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="external_construction_vocab",
        description=(
            "Import an offline external construction vocabulary snapshot into a "
            "sidecar SQLite DB. Dry-run unless --write is given. Never touches "
            "the project document index or construction knowledge tables."
        ),
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        metavar="PATH",
        help="path to a vocabulary snapshot JSON file",
    )
    parser.add_argument(
        "--db",
        metavar="PATH",
        help="sidecar vocabulary SQLite path (required with --write)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="persist into --db (default: validate-only dry-run, no DB mutation)",
    )
    parser.add_argument(
        "--report-json",
        metavar="PATH",
        help="also write the import report as JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = import_snapshot(
            Path(args.snapshot),
            Path(args.db) if args.db else None,
            write=bool(args.write),
        )
    except VocabError as exc:
        print(f"vocab import refused: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if report.errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
