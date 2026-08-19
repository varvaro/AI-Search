"""PR9.9.4 — curated local ↔ external concept mappings (sidecar, no search use).

Stores human-approved links between Construction Knowledge terms
(category_code + normalized_text) and external_concepts rows in the PR9.9.1
sidecar. Never writes the project DB. Never feeds QE/admission/ranking/answer.

Stable local identity:
  (local_category code, local_normalized_text)
using construction_knowledge.normalize_construction_term — NOT construction_terms.id
(ids are unstable across rebuilds) and NOT external accent-folded lookup keys.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import construction_knowledge as ck
from external_construction_vocab import (
    VocabError,
    connect_vocab,
    ensure_vocab_schema,
)

MAPPING_TYPE_EXACT = "EXACT_CONCEPT"
MAPPING_TYPE_RELATED = "RELATED_CONCEPT"
MAPPING_TYPES = frozenset({MAPPING_TYPE_EXACT, MAPPING_TYPE_RELATED})
ORIGIN_CURATED = "curated"

_MAPPING_SCHEMA_STATEMENTS: tuple[str, ...] = (
    f"""
    CREATE TABLE IF NOT EXISTS local_external_mappings(
        id                    INTEGER PRIMARY KEY,
        local_category        TEXT NOT NULL,
        local_normalized_text TEXT NOT NULL CHECK(local_normalized_text <> ''),
        external_concept_id   INTEGER NOT NULL REFERENCES external_concepts(id)
                              ON DELETE CASCADE,
        mapping_type          TEXT NOT NULL
                              CHECK(mapping_type IN (
                                  '{MAPPING_TYPE_EXACT}',
                                  '{MAPPING_TYPE_RELATED}'
                              )),
        origin                TEXT NOT NULL CHECK(origin = '{ORIGIN_CURATED}'),
        note                  TEXT NULL,
        created_at            TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(
            local_category,
            local_normalized_text,
            external_concept_id,
            mapping_type
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_local_ext_map_local"
    " ON local_external_mappings(local_category, local_normalized_text)",
    "CREATE INDEX IF NOT EXISTS idx_local_ext_map_external"
    " ON local_external_mappings(external_concept_id)",
)


class MappingError(RuntimeError):
    """Refuse an invalid curated mapping import or validation request."""


@dataclass(frozen=True)
class LocalTermValidation:
    ok: bool
    local_category: str
    local_normalized_text: str
    term_id: int | None = None
    canonical_text: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class LocalExternalMapping:
    local_category: str
    local_normalized_text: str
    external_uri: str
    external_code: str | None
    preferred_label: str
    language: str | None
    mapping_type: str
    origin: str
    note: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MappingImportReport:
    dry_run: bool
    write: bool
    mappings_path: str
    vocab_db_path: str | None
    project_db_path: str | None
    accepted: int = 0
    written: int = 0
    skipped_existing: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_mapping_schema(connection: sqlite3.Connection) -> None:
    """Additive upgrade: vocab tables first, then mapping table/indexes."""
    ensure_vocab_schema(connection)
    for statement in _MAPPING_SCHEMA_STATEMENTS:
        connection.execute(statement)


def validate_local_mapping(
    project_db_path: str | Path,
    local_category: str,
    local_term: str,
) -> LocalTermValidation:
    """Confirm exactly one construction_terms row for (category_code, normalized).

    Opens the project DB read-only. Never creates/updates knowledge rows.
    """
    category = (local_category or "").strip()
    if not category:
        return LocalTermValidation(
            False, "", "", error="local_category is required"
        )
    normalized = ck.normalize_construction_term(local_term)
    if not normalized:
        return LocalTermValidation(
            False, category, "", error="local_term normalizes to empty"
        )
    path = Path(project_db_path)
    if not path.is_file():
        return LocalTermValidation(
            False,
            category,
            normalized,
            error=f"project database does not exist: {path}",
        )
    uri = f"file:{path}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            rows = connection.execute(
                """
                SELECT t.id, t.canonical_text, t.normalized_text, g.code
                FROM construction_terms t
                JOIN concept_categories g ON g.id = t.category_id
                WHERE g.code = ? AND t.normalized_text = ?
                ORDER BY t.id
                """,
                (category, normalized),
            ).fetchall()
    except sqlite3.Error as exc:
        return LocalTermValidation(
            False,
            category,
            normalized,
            error=f"project database read failed: {exc}",
        )
    if not rows:
        return LocalTermValidation(
            False,
            category,
            normalized,
            error=(
                f"no construction_terms row for category={category!r} "
                f"normalized={normalized!r}"
            ),
        )
    if len(rows) > 1:
        return LocalTermValidation(
            False,
            category,
            normalized,
            error=(
                f"ambiguous construction_terms rows ({len(rows)}) for "
                f"category={category!r} normalized={normalized!r}"
            ),
        )
    row = rows[0]
    return LocalTermValidation(
        True,
        category,
        normalized,
        term_id=int(row["id"]),
        canonical_text=str(row["canonical_text"]),
    )


def _load_mapping_payload(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MappingError(f"mappings file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MappingError(f"invalid mappings JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise MappingError("mappings root must be an object")
    mappings = payload.get("mappings")
    if not isinstance(mappings, list) or not mappings:
        raise MappingError("mappings must be a non-empty list")
    return payload


def _validate_mapping_row(raw: dict[str, Any], index: int) -> dict[str, str | None]:
    ctx = f"mappings[{index}]"
    if not isinstance(raw, dict):
        raise MappingError(f"{ctx} must be an object")
    for key in ("local_category", "local_term", "external_uri", "mapping_type", "origin"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise MappingError(f"{ctx}: missing/empty {key!r}")
    mapping_type = raw["mapping_type"].strip()
    origin = raw["origin"].strip()
    if mapping_type not in MAPPING_TYPES:
        raise MappingError(f"{ctx}: invalid mapping_type {mapping_type!r}")
    if origin != ORIGIN_CURATED:
        raise MappingError(f"{ctx}: origin must be {ORIGIN_CURATED!r} in this PR")
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        raise MappingError(f"{ctx}: note must be a string when set")
    return {
        "local_category": raw["local_category"].strip(),
        "local_term": raw["local_term"].strip(),
        "external_uri": raw["external_uri"].strip(),
        "mapping_type": mapping_type,
        "origin": origin,
        "note": note.strip() if isinstance(note, str) and note.strip() else None,
    }


def import_curated_mappings(
    mappings_path: str | Path,
    vocab_db_path: str | Path | None,
    project_db_path: str | Path | None,
    *,
    write: bool = False,
    skip_local_validation: bool = False,
) -> MappingImportReport:
    """Dry-run by default. Write requires vocab DB + project DB validation."""
    path = Path(mappings_path)
    payload = _load_mapping_payload(path)
    rows = [_validate_mapping_row(raw, i) for i, raw in enumerate(payload["mappings"])]
    report = MappingImportReport(
        dry_run=not write,
        write=write,
        mappings_path=str(path),
        vocab_db_path=str(vocab_db_path) if vocab_db_path else None,
        project_db_path=str(project_db_path) if project_db_path else None,
        accepted=len(rows),
    )

    if not skip_local_validation:
        if project_db_path is None:
            raise MappingError(
                "project DB path is required for local-term validation "
                "(or pass skip_local_validation=True for tests only)"
            )
        for row in rows:
            result = validate_local_mapping(
                project_db_path, row["local_category"], row["local_term"]
            )
            if not result.ok:
                raise MappingError(result.error or "local term validation failed")
            row["local_normalized_text"] = result.local_normalized_text
    else:
        for row in rows:
            row["local_normalized_text"] = ck.normalize_construction_term(
                row["local_term"]
            )
            if not row["local_normalized_text"]:
                raise MappingError(
                    f"local_term {row['local_term']!r} normalizes to empty"
                )

    if not write:
        return report

    if vocab_db_path is None:
        raise MappingError("vocab --db path is required for --write-mappings")

    connection = connect_vocab(Path(vocab_db_path), write=True)
    try:
        ensure_mapping_schema(connection)
        connection.execute("BEGIN IMMEDIATE")
        written = 0
        skipped = 0
        for row in rows:
            concept = connection.execute(
                "SELECT id FROM external_concepts WHERE uri=?",
                (row["external_uri"],),
            ).fetchone()
            if concept is None:
                raise MappingError(
                    f"unknown external_uri in sidecar: {row['external_uri']!r}"
                )
            concept_id = int(concept["id"])
            existing = connection.execute(
                """
                SELECT id FROM local_external_mappings
                WHERE local_category=? AND local_normalized_text=?
                  AND external_concept_id=? AND mapping_type=?
                """,
                (
                    row["local_category"],
                    row["local_normalized_text"],
                    concept_id,
                    row["mapping_type"],
                ),
            ).fetchone()
            if existing is not None:
                skipped += 1
                continue
            connection.execute(
                """
                INSERT INTO local_external_mappings(
                    local_category, local_normalized_text, external_concept_id,
                    mapping_type, origin, note
                ) VALUES(?,?,?,?,?,?)
                """,
                (
                    row["local_category"],
                    row["local_normalized_text"],
                    concept_id,
                    row["mapping_type"],
                    row["origin"],
                    row["note"],
                ),
            )
            written += 1
        connection.commit()
        report.written = written
        report.skipped_existing = skipped
    except Exception:
        connection.rollback()
        connection.close()
        raise
    connection.close()
    return report


def _mapping_rows_exist(connection: sqlite3.Connection) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='local_external_mappings'"
    ).fetchone()
    return row is not None


def _row_to_mapping(row: sqlite3.Row) -> LocalExternalMapping:
    return LocalExternalMapping(
        local_category=str(row["local_category"]),
        local_normalized_text=str(row["local_normalized_text"]),
        external_uri=str(row["external_uri"]),
        external_code=str(row["external_code"]) if row["external_code"] else None,
        preferred_label=str(row["preferred_label"]),
        language=str(row["language"]) if row["language"] else None,
        mapping_type=str(row["mapping_type"]),
        origin=str(row["origin"]),
        note=str(row["note"]) if row["note"] is not None else None,
    )


def get_external_mappings_for_local_term(
    db_path: str | Path,
    *,
    local_category: str,
    local_text: str,
) -> list[LocalExternalMapping]:
    """Read curated mappings for one local (category, term) identity."""
    category = (local_category or "").strip()
    normalized = ck.normalize_construction_term(local_text)
    if not category or not normalized:
        return []
    connection = connect_vocab(Path(db_path), write=False)
    try:
        if not _mapping_rows_exist(connection):
            return []
        rows = connection.execute(
            """
            SELECT
                m.local_category,
                m.local_normalized_text,
                c.uri AS external_uri,
                c.code AS external_code,
                c.preferred_label,
                c.language,
                m.mapping_type,
                m.origin,
                m.note
            FROM local_external_mappings m
            JOIN external_concepts c ON c.id = m.external_concept_id
            WHERE m.local_category = ? AND m.local_normalized_text = ?
            ORDER BY m.mapping_type, c.code, c.uri
            """,
            (category, normalized),
        ).fetchall()
    finally:
        connection.close()
    return [_row_to_mapping(row) for row in rows]


def get_external_mappings_for_local_normalized_text(
    db_path: str | Path,
    *,
    local_text: str,
) -> list[LocalExternalMapping]:
    """Read curated mappings whose local_normalized_text equals the normalized input.

    Category is part of identity; when several categories share a normalized
    form, every curated row is returned (deterministic order). Never infers.
    """
    normalized = ck.normalize_construction_term(local_text)
    if not normalized:
        return []
    connection = connect_vocab(Path(db_path), write=False)
    try:
        if not _mapping_rows_exist(connection):
            return []
        rows = connection.execute(
            """
            SELECT
                m.local_category,
                m.local_normalized_text,
                c.uri AS external_uri,
                c.code AS external_code,
                c.preferred_label,
                c.language,
                m.mapping_type,
                m.origin,
                m.note
            FROM local_external_mappings m
            JOIN external_concepts c ON c.id = m.external_concept_id
            WHERE m.local_normalized_text = ?
            ORDER BY m.local_category, m.mapping_type, c.code, c.uri
            """,
            (normalized,),
        ).fetchall()
    finally:
        connection.close()
    return [_row_to_mapping(row) for row in rows]


def get_local_mappings_for_external_uri(
    db_path: str | Path, external_uri: str
) -> list[LocalExternalMapping]:
    uri = (external_uri or "").strip()
    if not uri:
        return []
    connection = connect_vocab(Path(db_path), write=False)
    try:
        if not _mapping_rows_exist(connection):
            return []
        rows = connection.execute(
            """
            SELECT
                m.local_category,
                m.local_normalized_text,
                c.uri AS external_uri,
                c.code AS external_code,
                c.preferred_label,
                c.language,
                m.mapping_type,
                m.origin,
                m.note
            FROM local_external_mappings m
            JOIN external_concepts c ON c.id = m.external_concept_id
            WHERE c.uri = ?
            ORDER BY m.local_category, m.local_normalized_text, m.mapping_type
            """,
            (uri,),
        ).fetchall()
    finally:
        connection.close()
    return [_row_to_mapping(row) for row in rows]


def format_mapping_report(report: MappingImportReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "WRITE"
    lines = [
        f"curated mapping import [{mode}]",
        f"  mappings={report.mappings_path}",
        f"  vocab_db={report.vocab_db_path}",
        f"  project_db={report.project_db_path}",
        f"  accepted={report.accepted} written={report.written}"
        f" skipped_existing={report.skipped_existing}",
    ]
    if report.errors:
        lines.append(f"  errors={report.errors}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="external_concept_mapping",
        description=(
            "Import curated local↔external concept mappings into a vocabulary "
            "sidecar. Dry-run unless --write-mappings. Validates local terms "
            "against an explicit project DB (read-only)."
        ),
    )
    parser.add_argument(
        "--mappings",
        required=True,
        metavar="PATH",
        help="path to curated mappings JSON",
    )
    parser.add_argument(
        "--db",
        metavar="PATH",
        help="sidecar vocabulary SQLite path (required with --write-mappings)",
    )
    parser.add_argument(
        "--project-db",
        metavar="PATH",
        help="project.sqlite3 for read-only local-term validation",
    )
    parser.add_argument(
        "--write-mappings",
        action="store_true",
        help="persist mappings (default: validate-only dry-run)",
    )
    parser.add_argument(
        "--skip-local-validation",
        action="store_true",
        help="test/dev only: skip project-DB local term checks",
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
        report = import_curated_mappings(
            Path(args.mappings),
            Path(args.db) if args.db else None,
            Path(args.project_db) if args.project_db else None,
            write=bool(args.write_mappings),
            skip_local_validation=bool(args.skip_local_validation),
        )
    except (MappingError, VocabError) as exc:
        print(f"mapping import refused: {exc}", file=sys.stderr)
        return 2
    print(format_mapping_report(report))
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
