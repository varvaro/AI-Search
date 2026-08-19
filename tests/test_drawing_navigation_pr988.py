"""PR9.8.8 — generic DRAWING class + bounded QE subject expansion in navigation."""
from __future__ import annotations

import json
from pathlib import Path

import ai_search
import document_class_affinity as dca
import drawing_navigation as dn
import query_expansion as qe
from drawing_navigation import DrawingSubtype


MODULE_PATH = Path(dn.__file__)
SENTINEL = "Nenalezeno v indexovaných dokumentech."

# Synthetic sheet names — drawing-code pattern so classify_document → DRAWING,
# without hardcoding a production path or a one-off synonym table.
SHAPE_SHEET = "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
UNRELATED_FLOOR = "D.1.4.b.2_VZT-101-Pudorys_3.PP.pdf"
SECTION_SHEET = "D.1.2.10_-_Rez_zarizeni.pdf"
PILOT_SHEET = "Garaze_piloty_Pudorys_pilot.pdf"
PREVAZKA_SHEET = "NDS_ZSJ_VTD_08_TYPOVY_Detail_08D2A.pdf"


def _row(document, quote="", heading="", path="", score=1.0):
    return {
        "document": document,
        "path": path or f"/proj/{document}",
        "relative_path": path or f"proj/{document}",
        "quote": quote,
        "heading": heading,
        "project": "P",
        "score": score,
    }


def _disable_other_flags(monkeypatch):
    monkeypatch.setattr(ai_search, "OLD_REVISION_GUARD_ENABLED", False)
    monkeypatch.setattr(ai_search, "DOCUMENT_STATE_GATE_ENABLED", False)
    monkeypatch.setattr(ai_search, "EVIDENCE_RUNTIME_VALIDATION_ENABLED", False)
    monkeypatch.setattr(ai_search, "CITATION_CONTRACT_ENABLED", False)
    monkeypatch.setattr(ai_search, "JSON_SENTINEL_FALLBACK_ENABLED", False)
    monkeypatch.setattr(ai_search, "QUERY_FOCUSED_CONTEXT_PACKING_ENABLED", False)
    monkeypatch.setattr(ai_search, "ENTITY_HINTS_ENABLED", False)


# ---------------------------------------------------------------------------
#  Q1 — generic DRAWING without sheet-type keyword + monolit→tvar
# ---------------------------------------------------------------------------

def test_q1_query_is_generic_drawing():
    q = "najdi výkres monolitu 3.PP"
    assert dn.is_drawing_navigation_query(q) is True
    assert dn.derive_requested_subtypes(q) == (DrawingSubtype.GENERIC_DRAWING,)


def test_shape_sheet_is_drawing_class_without_subtype_keyword():
    row = _row(SHAPE_SHEET, quote="ocr noise xxx")
    assert dca.classify_document(row["document"], row["path"]) is dca.DocumentClass.DRAWING
    assert dn.classify_result_subtypes(row) == frozenset()
    assert dn.is_drawing_document(row) is True


def test_monolit_expands_to_tvar_via_existing_qe():
    q = "najdi výkres monolitu 3.PP"
    expansion = qe.expand_query(q)
    folded_terms = {qe._fold(t) for t in expansion.terms}
    assert "tvar" in folded_terms
    assert "monolitu" in dn.subject_tokens(q)
    assert "tvar" in dn.subject_match_tokens(q)
    assert "tvar" not in dn.subject_tokens(q)


def test_q1_generic_drawing_matches_shape_sheet():
    q = "najdi výkres monolitu 3.PP"
    rows = [
        _row(UNRELATED_FLOOR, quote="Pudorys 3.PP VZT"),
        _row(SHAPE_SHEET, quote="ocr garbage"),
    ]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is False
    assert out.text != SENTINEL
    assert "Nenalezeno" not in out.text
    assert len(out.matches) == 1
    assert out.matches[0].document == SHAPE_SHEET
    assert out.matches[0].subtype is DrawingSubtype.GENERIC_DRAWING
    assert SHAPE_SHEET in out.text
    # OCR noise must not be promoted as a technical quote.
    assert "ocr garbage" not in out.text


def test_unrelated_drawing_same_floor_rejected():
    q = "najdi výkres monolitu 3.PP"
    rows = [_row(UNRELATED_FLOOR, quote="Pudorys vzduchotechniky 3.PP")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is True
    assert out.text == SENTINEL


def test_answer_short_circuits_without_ollama(monkeypatch):
    q = "najdi výkres monolitu 3.PP"
    rows = [_row(SHAPE_SHEET)]
    _disable_other_flags(monkeypatch)
    called = []

    def boom(*_a, **_k):
        called.append(1)
        raise AssertionError("Ollama must not run for drawing-navigation")

    monkeypatch.setattr(ai_search, "_call_ollama", boom)
    result = ai_search.answer(q, rows)
    assert called == []
    assert result["model"] == "drawing-navigation"
    assert SENTINEL not in result["answer"]
    assert SHAPE_SHEET in result["answer"]
    assert any(SHAPE_SHEET == (c.get("document") or "") for c in result["citations"])


# ---------------------------------------------------------------------------
#  specific subtypes stay strict
# ---------------------------------------------------------------------------

def test_section_query_rejects_drawing_without_section_signal():
    q = "najdi řez monolitické konstrukce"
    assert DrawingSubtype.SECTION in dn.derive_requested_subtypes(q)
    rows = [_row(SHAPE_SHEET, quote="tvar stropu bez rezu")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert all(m.subtype is not DrawingSubtype.SECTION for m in out.matches)
    # Generic may still be requested only if "vykres" present — this query has řez only.
    assert DrawingSubtype.GENERIC_DRAWING not in dn.derive_requested_subtypes(q)
    assert out.abstained is True or DrawingSubtype.SECTION in out.missing


def test_detail_query_rejects_drawing_without_detail_signal():
    q = "najdi detail zapuštěné převázky"
    assert dn.derive_requested_subtypes(q) == (DrawingSubtype.DETAIL,)
    rows = [_row(SHAPE_SHEET, quote="tvar stropu")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is True
    assert out.text == SENTINEL


def test_plan_query_rejects_drawing_without_plan_signal():
    q = "najdi půdorys retenční nádrže"
    assert dn.derive_requested_subtypes(q) == (DrawingSubtype.PLAN,)
    rows = [_row(SHAPE_SHEET, quote="tvar stropu")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is True


def test_section_still_matches_explicit_section_sheet():
    q = "najdi řez zařízení"
    rows = [_row(SECTION_SHEET, quote="ŘEZ A-A zařízení")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is False
    assert out.matches[0].subtype is DrawingSubtype.SECTION


# ---------------------------------------------------------------------------
#  existing PASS contrasts
# ---------------------------------------------------------------------------

def test_q2_detail_prevazky_still_matches():
    q = "najdi detail zapuštěné převázky"
    rows = [
        _row(
            PREVAZKA_SHEET,
            quote="POUZE PRO ZAPUŠTĚNÍ PŘEVÁZKY dl. ~2,5 m",
            heading="Detail",
        ),
    ]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is False
    assert out.matches[0].subtype is DrawingSubtype.DETAIL
    assert PREVAZKA_SHEET in out.text


def test_q3_pilot_drawing_still_matches():
    q = "najdi výkres výztuže pilot"
    rows = [_row(PILOT_SHEET, quote="PŮDORYS PILOT", heading="Půdorys pilot")]
    out = dn.render_drawing_navigation(q, rows)
    assert out is not None
    assert out.abstained is False
    assert out.matches[0].document == PILOT_SHEET
    assert PILOT_SHEET in out.text


# ---------------------------------------------------------------------------
#  process query non-regression
# ---------------------------------------------------------------------------

def test_process_query_is_not_drawing_navigation():
    q = "jak probíhalo schválení výkresu tvaru 3.PP"
    assert dn.is_drawing_navigation_query(q) is False
    assert dn.try_render(q, [_row(SHAPE_SHEET)]) is None


def test_process_query_does_not_short_circuit_answer(monkeypatch):
    q = "jak probíhalo schválení výkresu tvaru 3.PP"
    rows = [_row("zapis_KD.pdf", quote="Schválení výkresu tvaru 3.PP na KD.")]
    _disable_other_flags(monkeypatch)
    sink = []

    def fake_call(model, prompt, format_schema=None, timeout=240):
        sink.append(1)
        return json.dumps({"body": [{"text": "Schváleno na KD.", "zdroj_index": 1, "typ": "fakt"}], "nenalezeno": False})

    monkeypatch.setattr(ai_search, "_call_ollama", fake_call)
    result = ai_search.answer(q, rows)
    assert sink == [1]
    assert result["model"] != "drawing-navigation"


# ---------------------------------------------------------------------------
#  no second synonym dictionary / no retrieval deps in module surface
# ---------------------------------------------------------------------------

def test_module_has_no_local_synonym_dict():
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert "DRAWING_NAVIGATION_SYNONYMS" not in source
    assert "CONSTRUCTION_VOCABULARY" not in source
    assert "query_expansion" in source
    assert "document_class_affinity" in source
    assert "expand_query(" in source


def test_no_knowledge_imports():
    source = MODULE_PATH.read_text(encoding="utf-8")
    for forbidden in (
        "construction_knowledge",
        "concept_evidence",
        "drawing_metadata_admission",
        "sqlite3",
    ):
        assert forbidden not in source
