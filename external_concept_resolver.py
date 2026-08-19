"""PR9.9.2 — offline external concept resolver prototype (read-only).

Resolves a short user token/phrase against an explicitly supplied PR9.9.1
sidecar vocabulary DB via accent-insensitive lookup keys.

Does NOT:
  * discover a production DB path
  * create/initialize/import schema or rows
  * call live bSDD / network APIs
  * expand QE / FTS / admission / ranking
  * treat IFC hierarchy as lexical synonyms
  * invent Czech aliases not present in the imported snapshot
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from external_construction_vocab import (
    VOCAB_TABLES,
    VocabError,
    connect_vocab,
    normalize_external_lookup_key,
)

MatchKind = Literal["preferred_label", "alias"]

REQUIRED_TABLES = frozenset(VOCAB_TABLES)


class ResolverError(RuntimeError):
    """Controlled failure: missing DB, missing schema, or invalid input path."""


@dataclass(frozen=True)
class ExternalConceptMatch:
    source: str
    version: str
    uri: str
    code: str | None
    preferred_label: str
    language: str | None
    match_kind: MatchKind
    matched_text: str
    lookup_key: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_schema(connection: sqlite3.Connection) -> None:
    present = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    missing = sorted(REQUIRED_TABLES - present)
    if missing:
        raise ResolverError(
            "vocabulary database is missing required tables: " + ", ".join(missing)
        )


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise ResolverError(f"vocabulary database does not exist: {path}")
    try:
        connection = connect_vocab(path, write=False)
    except VocabError as exc:
        raise ResolverError(str(exc)) from exc
    try:
        _require_schema(connection)
    except ResolverError:
        connection.close()
        raise
    return connection


def resolve_external_concepts(
    db_path: str | Path,
    text: str,
    *,
    limit: int = 10,
) -> list[ExternalConceptMatch]:
    """Exact lookup-key resolution against an explicit sidecar DB.

    Preferred-label hits win over alias hits for the same concept. Order is
    deterministic: preferred_label before alias, then source, version, code, uri.
    Hierarchy is never traversed.
    """
    if limit < 1:
        raise ResolverError("limit must be >= 1")
    lookup_key = normalize_external_lookup_key(text)
    if not lookup_key:
        return []

    connection = _open_readonly(Path(db_path))
    try:
        preferred_rows = connection.execute(
            """
            SELECT
                s.source AS source,
                s.version AS version,
                c.uri AS uri,
                c.code AS code,
                c.preferred_label AS preferred_label,
                c.language AS language,
                'preferred_label' AS match_kind,
                c.preferred_label AS matched_text,
                c.lookup_key AS lookup_key
            FROM external_concepts c
            JOIN vocab_sources s ON s.id = c.source_id
            WHERE c.lookup_key = ?
            ORDER BY s.source, s.version, c.code, c.uri
            """,
            (lookup_key,),
        ).fetchall()
        alias_rows = connection.execute(
            """
            SELECT
                s.source AS source,
                s.version AS version,
                c.uri AS uri,
                c.code AS code,
                c.preferred_label AS preferred_label,
                c.language AS language,
                'alias' AS match_kind,
                a.alias AS matched_text,
                a.lookup_key AS lookup_key
            FROM external_aliases a
            JOIN external_concepts c ON c.id = a.concept_id
            JOIN vocab_sources s ON s.id = c.source_id
            WHERE a.lookup_key = ?
            ORDER BY s.source, s.version, c.code, c.uri, a.alias
            """,
            (lookup_key,),
        ).fetchall()
    finally:
        connection.close()

    matches: list[ExternalConceptMatch] = []
    seen_uris: set[tuple[str, str, str]] = set()  # source, version, uri

    def _append(row: sqlite3.Row) -> None:
        key = (str(row["source"]), str(row["version"]), str(row["uri"]))
        if key in seen_uris:
            return
        seen_uris.add(key)
        matches.append(
            ExternalConceptMatch(
                source=str(row["source"]),
                version=str(row["version"]),
                uri=str(row["uri"]),
                code=str(row["code"]) if row["code"] is not None else None,
                preferred_label=str(row["preferred_label"]),
                language=str(row["language"]) if row["language"] is not None else None,
                match_kind=row["match_kind"],  # type: ignore[arg-type]
                matched_text=str(row["matched_text"]),
                lookup_key=str(row["lookup_key"]),
            )
        )

    for row in preferred_rows:
        _append(row)
    for row in alias_rows:
        _append(row)
    return matches[:limit]


def format_resolve_report(query: str, matches: list[ExternalConceptMatch]) -> str:
    key = normalize_external_lookup_key(query)
    lines = [
        f"query: {query}",
        f"lookup_key: {key}",
        f"matches: {len(matches)}",
        "",
    ]
    if not matches:
        lines.append("(no match)")
        return "\n".join(lines)
    for match in matches:
        lines.extend(
            [
                match.code or match.uri,
                f"  label: {match.preferred_label}",
                f"  source: {match.source}",
                f"  version: {match.version}",
                f"  uri: {match.uri}",
                f"  language: {match.language}",
                f"  match: {match.match_kind}",
                f"  matched_text: {match.matched_text}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="external_concept_resolver",
        description=(
            "Read-only offline resolve of a token against an explicit external "
            "vocabulary sidecar DB. Never discovers production paths, never "
            "writes, never expands retrieval."
        ),
    )
    parser.add_argument(
        "--db",
        required=True,
        metavar="PATH",
        help="explicit sidecar vocabulary SQLite path (must already exist)",
    )
    parser.add_argument(
        "--query",
        required=True,
        metavar="TEXT",
        help="token or short phrase to resolve",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        metavar="N",
        help="maximum matches to print (default 10)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        matches = resolve_external_concepts(
            Path(args.db), args.query, limit=max(1, int(args.limit))
        )
    except ResolverError as exc:
        print(f"resolve refused: {exc}", file=sys.stderr)
        return 2
    print(format_resolve_report(args.query, matches), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
