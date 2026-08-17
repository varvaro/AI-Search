"""PR9.8.5 — activation of the bounded drawing classifier and the v2 identity
generation key.

Two claims are locked here:

  1. DOCUMENT_CLASSIFIER_V2_ENABLED is now ON by default, and turning it off
     still restores the pre-PR9.8.4 classification for every input, so the
     activation is reversible by configuration alone.
  2. `construction_identity_v2` is a genuinely independent generation key: a
     completed `construction_identity_v1` row must not make a v2 run look done,
     and a v2 run must never read, update, reset or delete the v1 row - v1 stays
     as the historical audit baseline of what the corpus was written under.

Temp databases only; no production path is ever named. Helpers are reused from
tests/test_construction_knowledge_backfill.py rather than re-implemented.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_search_config
import construction_knowledge_backfill as backfill
import document_class_affinity as dca

from test_construction_knowledge_backfill import (
    KD_MINUTES,
    NEUTRAL,
    TARGET_DRAWING,
    index_database,
)

V1 = "construction_identity_v1"
V2 = "construction_identity_v2"

# Real production filenames. Each is a documented PR9.8.4 case: RD1 (stage code
# plus a substantive filename signal), RD2 (drawing type plus a documentation
# path), and two documents that must not move.
RD1_SHEET = (
    "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf",
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní dokumentace/"
    "ZG/00_Zajištění stavební jámy/"
    "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf",
)
RD2_SHEET = (
    "Garaze_NDS_2023_09_20-26_REZ AA.pdf",
    "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
    "Komplet PD_NDS_Garaze_DPS/D11_ASŘ/Garaze_NDS_2023_09_20-26_REZ AA.pdf",
)
ARTIFACT_SHEET = (
    "NDS_ZAL_DSPS_00_Desky-260609.pdf",
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/"
    "103_Dokumentace skut provedení/NDS_ZAL_DSPS_00_Desky-260609.pdf",
)


# --- 1. activation default ---------------------------------------------------


def test_classifier_v2_is_on_by_default():
    assert ai_search_config.DOCUMENT_CLASSIFIER_V2_ENABLED is True
    assert dca.DOCUMENT_CLASSIFIER_V2_ENABLED is True


@pytest.mark.parametrize("name,relative_path", [RD1_SHEET, RD2_SHEET])
def test_activated_classifier_calls_the_audited_sheets_drawings(name, relative_path):
    assert dca.classify_document(name, relative_path) is dca.DocumentClass.DRAWING


# --- 2. deactivation is still a full rollback --------------------------------


@pytest.mark.parametrize("name,relative_path", [RD1_SHEET, RD2_SHEET])
def test_turning_the_flag_off_restores_the_legacy_class(name, relative_path,
                                                        monkeypatch):
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    assert dca.classify_document(name, relative_path) is dca.DocumentClass.UNKNOWN


def test_artifact_sheet_stays_unknown_in_both_states(monkeypatch):
    name, relative_path = ARTIFACT_SHEET
    assert dca.classify_document(name, relative_path) is dca.DocumentClass.UNKNOWN
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    assert dca.classify_document(name, relative_path) is dca.DocumentClass.UNKNOWN


def test_legacy_classes_are_unaffected_by_the_activation(monkeypatch):
    """Activation must not have moved anything the chain already classified."""
    cases = (
        (TARGET_DRAWING, dca.DocumentClass.DRAWING),
        (KD_MINUTES, dca.DocumentClass.MINUTES),
        (NEUTRAL, dca.DocumentClass.UNKNOWN),
    )
    for (name, relative_path), expected in cases:
        assert dca.classify_document(name, relative_path) is expected
        monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
        assert dca.classify_document(name, relative_path) is expected
        monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)


# --- 3. the current generation key -------------------------------------------


def test_current_generation_key_is_v2():
    assert backfill.BACKFILL_KEY == V2


def test_report_and_api_default_to_the_current_generation_key(tmp_path):
    db_path = index_database(tmp_path)
    report = backfill.run_knowledge_backfill(db_path)
    assert report.backfill_key == V2
    assert report.mode == "dry-run"


def test_cli_dry_run_reports_the_current_generation_key(tmp_path, capsys):
    db_path = index_database(tmp_path)
    assert backfill.main(["--db", str(db_path)]) == 0
    assert f"backfill_key             : {V2}" in capsys.readouterr().out


# --- helpers for the state-table claims -------------------------------------


def _seed_completed_v1(db_path: Path, *, horizon: int, snapshot: int) -> dict:
    """Write a completed v1 state row, as the production database has today."""
    connection = sqlite3.connect(db_path, isolation_level=None)
    try:
        backfill.ensure_backfill_state_schema(connection)
        connection.execute(
            f"INSERT INTO {backfill.BACKFILL_STATE_TABLE}"
            "(backfill_key,last_document_id,max_document_id,"
            "document_count_snapshot,status,completed_at)"
            " VALUES(?,?,?,?,'complete','2026-08-17 15:30:00')",
            (V1, horizon, horizon, snapshot),
        )
    finally:
        connection.close()
    return _state_row(db_path, V1)


def _state_row(db_path: Path, key: str) -> dict | None:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = connection.execute(
            f"SELECT backfill_key,last_document_id,max_document_id,"
            f"document_count_snapshot,status,started_at,updated_at,completed_at"
            f" FROM {backfill.BACKFILL_STATE_TABLE} WHERE backfill_key=?",
            (key,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return dict(zip((
        "backfill_key", "last_document_id", "max_document_id",
        "document_count_snapshot", "status", "started_at", "updated_at",
        "completed_at",
    ), row))


def _state_keys(db_path: Path) -> list[str]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return [r[0] for r in connection.execute(
            f"SELECT backfill_key FROM {backfill.BACKFILL_STATE_TABLE}"
            " ORDER BY backfill_key")]
    finally:
        connection.close()


# --- 4. a completed v1 does not satisfy v2 ----------------------------------


def test_completed_v1_does_not_make_v2_look_complete(tmp_path):
    db_path = index_database(tmp_path)
    _seed_completed_v1(db_path, horizon=3, snapshot=3)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        assert backfill.is_knowledge_backfill_complete(connection, V1) is True
        assert backfill.is_knowledge_backfill_complete(connection, V2) is False
        # The default argument must be the *current* generation, not any
        # completed one, or activation would be reported as already backfilled.
        assert backfill.is_knowledge_backfill_complete(connection) is False
        assert backfill.read_backfill_state(connection) is None
        assert backfill.read_backfill_state(connection, V1).complete is True
    finally:
        connection.close()


def test_completed_v1_does_not_short_circuit_a_v2_write(tmp_path):
    db_path = index_database(tmp_path)
    _seed_completed_v1(db_path, horizon=3, snapshot=3)
    report = backfill.run_knowledge_backfill(db_path, write=True)
    assert report.backfill_key == V2
    assert report.complete is True
    # A short-circuited run scans nothing; a real first v2 pass scans the corpus.
    assert report.documents_scanned == 3


# --- 5.-7. v2 gets its own row, cursor and high-water mark -------------------


def test_v2_write_adds_a_second_state_row(tmp_path):
    db_path = index_database(tmp_path)
    _seed_completed_v1(db_path, horizon=3, snapshot=3)
    backfill.run_knowledge_backfill(db_path, write=True)
    assert _state_keys(db_path) == [V1, V2]
    v2 = _state_row(db_path, V2)
    assert v2["status"] == "complete"
    assert v2["last_document_id"] == 3
    assert v2["max_document_id"] == 3
    assert v2["document_count_snapshot"] == 3
    assert v2["completed_at"] is not None


def test_v1_row_is_untouched_by_a_v2_write(tmp_path):
    db_path = index_database(tmp_path)
    before = _seed_completed_v1(db_path, horizon=3, snapshot=3)
    backfill.run_knowledge_backfill(db_path, write=True)
    assert _state_row(db_path, V1) == before


def test_v2_keeps_its_own_cursor_and_horizon(tmp_path):
    """A partial v2 run must resume from its own cursor, not from v1's."""
    db_path = index_database(tmp_path, documents=[
        (10, *TARGET_DRAWING), (20, *KD_MINUTES), (30, *NEUTRAL),
    ])
    _seed_completed_v1(db_path, horizon=30, snapshot=3)

    class StopAfterFirstBatch:
        def __init__(self):
            self.calls = 0

        def is_set(self) -> bool:
            self.calls += 1
            # Let setup and the first batch through, then request a stop.
            return self.calls > 2

    partial = backfill.run_knowledge_backfill(
        db_path, write=True, batch_size=1, stop_event=StopAfterFirstBatch(),
    )
    assert partial.stopped is True
    assert partial.complete is False
    v2_partial = _state_row(db_path, V2)
    assert v2_partial["status"] == "running"
    assert v2_partial["last_document_id"] == 10
    assert v2_partial["max_document_id"] == 30
    assert _state_row(db_path, V1)["status"] == "complete"

    resumed = backfill.run_knowledge_backfill(db_path, write=True, batch_size=1)
    assert resumed.start_cursor == 10
    assert resumed.complete is True
    assert _state_row(db_path, V2)["last_document_id"] == 30
    assert _state_row(db_path, V1)["last_document_id"] == 30
    assert _state_row(db_path, V1)["status"] == "complete"


# --- 8. a completed v2 rerun is a no-op -------------------------------------


def test_completed_v2_rerun_is_a_no_op(tmp_path):
    db_path = index_database(tmp_path)
    _seed_completed_v1(db_path, horizon=3, snapshot=3)
    backfill.run_knowledge_backfill(db_path, write=True)
    first = _state_row(db_path, V2)

    again = backfill.run_knowledge_backfill(db_path, write=True)
    assert again.complete is True
    assert again.documents_scanned == 0
    assert again.batches_committed == 0
    assert _state_row(db_path, V2)["last_document_id"] == first["last_document_id"]
    assert _state_row(db_path, V2)["completed_at"] == first["completed_at"]
    assert _state_keys(db_path) == [V1, V2]


# --- 9. restarting v2 leaves v1 alone ---------------------------------------


def test_restarting_v2_does_not_delete_or_reset_v1(tmp_path):
    db_path = index_database(tmp_path)
    before_v1 = _seed_completed_v1(db_path, horizon=3, snapshot=3)
    backfill.run_knowledge_backfill(db_path, write=True)
    restarted = backfill.run_knowledge_backfill(db_path, write=True, restart=True)
    assert restarted.restarted is True
    assert restarted.documents_scanned == 3
    assert restarted.complete is True
    assert _state_keys(db_path) == [V1, V2]
    assert _state_row(db_path, V1) == before_v1


# --- 10. keys are evaluated independently -----------------------------------


def test_the_two_generation_keys_are_evaluated_independently(tmp_path):
    db_path = index_database(tmp_path)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        # No state table at all yet: neither key is complete, and neither raises.
        assert backfill.is_knowledge_backfill_complete(connection, V1) is False
        assert backfill.is_knowledge_backfill_complete(connection, V2) is False
    finally:
        connection.close()

    backfill.run_knowledge_backfill(db_path, write=True)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        # v2 ran, v1 never did in this database - the reverse of production.
        assert backfill.is_knowledge_backfill_complete(connection, V2) is True
        assert backfill.is_knowledge_backfill_complete(connection, V1) is False
        assert backfill.read_backfill_state(connection, V1) is None
    finally:
        connection.close()
    assert _state_keys(db_path) == [V2]


# --- v2 evidence really reflects the activated classifier --------------------


def test_v2_write_records_drawing_identity_for_a_reclassified_sheet(tmp_path):
    """The point of the key bump: these 93 documents gain a DOCUMENT_TYPE row."""
    import construction_concept_extractor as extractor

    db_path = index_database(tmp_path, documents=[(1, *RD1_SHEET)])
    backfill.run_knowledge_backfill(db_path, write=True)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT e.source_type,g.code,t.canonical_text"
            " FROM concept_evidence e"
            " JOIN construction_terms t ON t.id=e.term_id"
            " JOIN concept_categories g ON g.id=t.category_id"
            " WHERE e.document_id=1"
        ).fetchall()
    finally:
        connection.close()
    assert (extractor.SOURCE_DOCUMENT_CLASS,
            extractor.CATEGORY_DOCUMENT_TYPE, "DRAWING") in rows


def test_the_same_sheet_yields_no_document_type_under_the_legacy_classifier(
        tmp_path, monkeypatch):
    """Proves the v1 corpus genuinely lacks these rows, not just that v2 adds."""
    import construction_concept_extractor as extractor

    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    db_path = index_database(tmp_path, documents=[(1, *RD1_SHEET)])
    backfill.run_knowledge_backfill(db_path, write=True, backfill_key=V1)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        codes = {r[0] for r in connection.execute(
            "SELECT g.code FROM concept_evidence e"
            " JOIN construction_terms t ON t.id=e.term_id"
            " JOIN concept_categories g ON g.id=t.category_id"
            " WHERE e.document_id=1")}
    finally:
        connection.close()
    assert extractor.CATEGORY_DOCUMENT_TYPE not in codes
    assert extractor.CATEGORY_STRUCTURAL_ELEMENT in codes
