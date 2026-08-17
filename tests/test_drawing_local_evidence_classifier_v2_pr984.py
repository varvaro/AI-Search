"""PR9.8.4 — drawing_local_evidence under the bounded classifier V2.

`select_local_evidence` gates on "this document classifies as DRAWING", so
PR9.8.4 can open that gate for 93 production documents. The audit measured
score and ordering but not this gate, so it is verified here directly.

The claim under test is that the class gate is *necessary but not sufficient*:
newly reclassified sheets must still satisfy the subtype and subject gates, and
nothing may be enriched merely because its class changed.

Fixture databases only; the production index is never opened.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import document_class_affinity as dca
import drawing_local_evidence as dle
import drawing_navigation as dn
from drawing_navigation import DrawingSubtype

# A real reclassified production sheet (RD1: DSPS stage code + "Půdorys") and a
# folder chain that keeps the legacy chain at UNKNOWN.
RECLASSIFIED_NAME = "NDS_ZAL_DSPS_02_Půdorys-260609.pdf"
RECLASSIFIED_DIR = (
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/"
    "103_Dokumentace skut provedení/Pilotové založení"
)
QUERY_PLAN = "najdi mi výkres půdorys pilotového založení?"


@pytest.fixture
def v2_on(monkeypatch):
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)


@pytest.fixture
def v2_off(monkeypatch):
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)


def _row(name: str, *, directory: str, document_id: int = 1, quote: str = "",
         heading: str = "") -> dict:
    return {
        "document": name,
        "path": f"/proj/{directory}/{name}",
        "relative_path": f"{directory}/{name}",
        "quote": quote,
        "heading": heading,
        "project": "P",
        "score": 1.0,
        "source": "Dokument",
        "document_id": document_id,
        "chunk_id": f"current:{document_id}",
    }


def _database(tmp_path: Path, row: dict,
              chunks: list[tuple[int, str, str]]) -> Path:
    database_dir = tmp_path / "database"
    database_dir.mkdir(exist_ok=True)
    with sqlite3.connect(database_dir / "project.sqlite3") as connection:
        connection.executescript(
            """
            CREATE TABLE documents(
                id INTEGER PRIMARY KEY,
                path TEXT,
                name TEXT,
                content_hash TEXT
            );
            CREATE TABLE chunks(
                id TEXT PRIMARY KEY,
                document_id INTEGER,
                ordinal INTEGER,
                heading TEXT,
                text TEXT
            );
            """
        )
        connection.execute(
            "INSERT INTO documents(id,path,name,content_hash) VALUES(?,?,?,?)",
            (row["document_id"], row["path"], row["document"], "digest"),
        )
        connection.executemany(
            "INSERT INTO chunks(id,document_id,ordinal,heading,text)"
            " VALUES(?,?,?,?,?)",
            [(f"digest:{ordinal}", row["document_id"], ordinal, heading, text)
             for ordinal, heading, text in chunks],
        )
    return database_dir


# --- the premise: this document really does change class --------------------


def test_the_fixture_sheet_is_reclassified_by_the_flag(v2_off):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR)
    assert dca.classify_document(row["document"], row["relative_path"]) \
        is dca.DocumentClass.UNKNOWN


def test_the_fixture_sheet_is_a_drawing_with_the_flag_on(v2_on):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR)
    assert dca.classify_document(row["document"], row["relative_path"]) \
        is dca.DocumentClass.DRAWING


def test_the_query_is_a_drawing_navigation_query():
    assert dn.is_drawing_navigation_query(QUERY_PLAN) is True
    assert dn.subject_tokens(QUERY_PLAN) != ()


# --- A) the class gate can now open ----------------------------------------


def test_reclassified_sheet_can_now_yield_local_evidence(tmp_path, v2_on):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR,
               quote="obecny text bez predmetu")
    database_dir = _database(tmp_path, row, [
        (0, "Legenda", "seznam vrstev a materialu"),
        (1, "Půdorys pilotového založení",
         "pudorys pilotoveho zalozeni, rozmisteni pilot P30 az P43"),
    ])
    evidence = dle.select_local_evidence(
        QUERY_PLAN, row["document_id"], row, DrawingSubtype.PLAN,
        database_dir=database_dir,
    )
    assert evidence is not None
    assert evidence.ordinal == 1
    assert evidence.subject_overlap > 0


def test_the_same_sheet_yields_nothing_with_the_flag_off(tmp_path, v2_off):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR,
               quote="obecny text bez predmetu")
    database_dir = _database(tmp_path, row, [
        (0, "Legenda", "seznam vrstev a materialu"),
        (1, "Půdorys pilotového založení",
         "pudorys pilotoveho zalozeni, rozmisteni pilot P30 az P43"),
    ])
    assert dle.select_local_evidence(
        QUERY_PLAN, row["document_id"], row, DrawingSubtype.PLAN,
        database_dir=database_dir,
    ) is None


# --- B) the class gate is not sufficient -----------------------------------


def test_wrong_subtype_is_still_refused_after_reclassification(tmp_path, v2_on):
    """A "půdorys" sheet must not answer a section (řez) request.

    This is the gate the audit could not measure: opening the class gate must
    not let a sheet through on a subtype its filename does not prove.
    """
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR)
    database_dir = _database(tmp_path, row, [
        (0, "Řez A-A", "rez pilotovym zalozenim, hloubka pilot"),
    ])
    assert dle._supports_subtype(row, DrawingSubtype.SECTION) is False
    assert dle.select_local_evidence(
        QUERY_PLAN, row["document_id"], row, DrawingSubtype.SECTION,
        database_dir=database_dir,
    ) is None


def test_reclassified_sheet_without_subject_overlap_yields_nothing(
        tmp_path, v2_on):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR,
               quote="puvodni citace")
    database_dir = _database(tmp_path, row, [
        (0, "Tabulka", "seznam polozek bez jakekoli souvisejici zminky"),
    ])
    assert dle.select_local_evidence(
        QUERY_PLAN, row["document_id"], row, DrawingSubtype.PLAN,
        database_dir=database_dir,
    ) is None


def test_reclassified_sheet_is_refused_for_a_non_navigation_query(
        tmp_path, v2_on):
    query = "jak probihalo schvaleni vykresu tvaru 3.PP"
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR)
    database_dir = _database(tmp_path, row, [
        (0, "Půdorys", "pudorys pilotoveho zalozeni"),
    ])
    assert dn.is_drawing_navigation_query(query) is False
    assert dle.select_local_evidence(
        query, row["document_id"], row, DrawingSubtype.PLAN,
        database_dir=database_dir,
    ) is None


# --- C) administrative documents stay blocked by precedence ----------------


ADMIN_BLOCKED = (
    # legacy TECHNICAL_REPORT: admin noun and an earlier rule, both hold
    ("ND Smíchov_ZSJ_VTD_01_Technická zpráva-R01-250304.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní dokumentace"),
    # legacy CONTRACT
    ("20250428_PP_VTD_ZG_revize03_podepsané.pdf",
     "03_SUB/03_SOD, DOD, ZR SUB/01_SoD/Předávací protokoly PD"),
    # legacy BUDGET
    ("ZL 004 Detail hydroizolace na NDS - rozpočet.pdf",
     "01_OBJEDNATEL/03_ZMENOVA RIZENI/ZL 004 detail hydroizolace NDS"),
    # stays UNKNOWN: stage code but no substantive signal
    ("NDS_ZAL_DSPS_00_Desky-260609.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/103_Dokumentace skut provedení"),
)


@pytest.mark.parametrize("name,directory", ADMIN_BLOCKED)
def test_administrative_document_is_still_blocked(name, directory, tmp_path,
                                                  v2_on):
    row = _row(name, directory=directory, quote="puvodni citace")
    database_dir = _database(tmp_path, row, [
        (0, "Půdorys pilotového založení",
         "pudorys pilotoveho zalozeni, rozmisteni pilot"),
    ])
    assert dca.classify_document(row["document"], row["relative_path"]) \
        is not dca.DocumentClass.DRAWING
    assert dle.select_local_evidence(
        QUERY_PLAN, row["document_id"], row, DrawingSubtype.PLAN,
        database_dir=database_dir,
    ) is None


# --- D) enrich_results: order and ranking untouched ------------------------


def test_enrich_results_replaces_only_the_quote_and_keeps_order(tmp_path, v2_on):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR,
               quote="puvodni citace")
    database_dir = _database(tmp_path, row, [
        (0, "Půdorys pilotového založení",
         "pudorys pilotoveho zalozeni, rozmisteni pilot P30"),
    ])
    other = _row("neco jineho.pdf", directory="01_OBJEDNATEL", document_id=2,
                 quote="jina citace")
    results = [row, other]
    enriched = dle.enrich_results(
        QUERY_PLAN, results, (DrawingSubtype.PLAN,), database_dir=database_dir)
    assert [r["document"] for r in enriched] == [r["document"] for r in results]
    assert [r["score"] for r in enriched] == [r["score"] for r in results]
    assert enriched[0]["quote"] != "puvodni citace"
    assert "_drawing_local_evidence" in enriched[0]
    assert enriched[1] == other


def test_enrich_results_is_a_no_op_with_the_flag_off(tmp_path, v2_off):
    row = _row(RECLASSIFIED_NAME, directory=RECLASSIFIED_DIR,
               quote="puvodni citace")
    database_dir = _database(tmp_path, row, [
        (0, "Půdorys pilotového založení",
         "pudorys pilotoveho zalozeni, rozmisteni pilot P30"),
    ])
    results = [row]
    enriched = dle.enrich_results(
        QUERY_PLAN, results, (DrawingSubtype.PLAN,), database_dir=database_dir)
    assert enriched == results
    assert enriched[0]["quote"] == "puvodni citace"
