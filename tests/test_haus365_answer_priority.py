"""HAUS365 contractual-penalty answer-layer guard (round_029).

Layer C: drop general Sankční řád / Příloha č. 16 from LLM ZDROJE when a
named-party SOD is already in the pool. Layer D: concise-prompt priority +
num_predict cap. Retrieval, citations, and answer_results stay unchanged.
"""
from __future__ import annotations

import json

import ai_search


QUERY = "Jaká je smluvní pokuta pro Haus365 při nepoužití pracovní přilby?"
SOD_DOC = "SOD_HAUS365_NDS_k el. podpisu_podepsané.pdf"
SANCTION_DOC = "Příloha č. 16_Sankční řád_NDS.pdf"
OTHER_CONTRACT = "NDS_SOD_FERI_NOT251110_30.07.25.docx"


def _row(document, quote, score=1.0):
    return {
        "document": document,
        "path": f"/proj/{document}",
        "project": "240783160_Garáže_NDS",
        "heading": "SMLUVNÍ POKUTY",
        "quote": quote,
        "score": score,
        "match": {
            "fts_hit": True,
            "vector_hit": True,
            "semantic_similarity": 0.7,
            "filename_match": False,
        },
    }


def _haus365_rows():
    return [
        _row(
            SOD_DOC,
            "j) nepoužití OOPP, hlavně ochranné přilby, vesty, obuv ................ 5.000,- Kč",
            0.069,
        ),
        _row(
            SANCTION_DOC,
            "nepoužití ochranné přilby ................ 12.500,- Kč",
            0.033,
        ),
        _row(OTHER_CONTRACT, "Smluvní pokuta 5.000,- Kč za porušení BOZP.", 0.040),
    ]


def _mock_ollama(monkeypatch, responses):
    calls = []
    remaining = list(responses)

    class FakeResponse:
        def __init__(self, text):
            self._text = text

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"response": self._text}).encode()

    def fake_urlopen(request, timeout=0):
        calls.append(json.loads(request.data.decode()))
        text = remaining.pop(0) if remaining else ""
        return FakeResponse(text)

    monkeypatch.setattr(ai_search.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_guard_drops_general_sanction_when_party_sod_present():
    rows = _haus365_rows()
    filtered = ai_search._prefer_party_contract_context(QUERY, rows)
    names = [row["document"] for row in filtered]
    assert SOD_DOC in names
    assert SANCTION_DOC not in names
    assert OTHER_CONTRACT in names
    assert rows[1]["document"] == SANCTION_DOC


def test_guard_keeps_identity_without_named_party():
    rows = _haus365_rows()
    out = ai_search._prefer_party_contract_context(
        "Jaká je smluvní pokuta při nepoužití pracovní přilby?",
        rows,
    )
    assert out is rows


def test_guard_keeps_identity_without_party_contract():
    rows = [
        _row(SANCTION_DOC, "12.500,- Kč"),
        _row(OTHER_CONTRACT, "5.000,- Kč"),
    ]
    out = ai_search._prefer_party_contract_context(QUERY, rows)
    assert out is rows


def test_guard_keeps_sanction_doc_that_names_the_party():
    party_annex = _row("Příloha č. 16_Sankční řád_HAUS365.pdf", "12.500,- Kč")
    rows = [_row(SOD_DOC, "5.000,- Kč"), party_annex]
    out = ai_search._prefer_party_contract_context(QUERY, rows)
    assert out is rows
    assert party_annex in out


def test_answer_omits_sankcni_rad_from_prompt_but_keeps_citations(monkeypatch):
    rows = _haus365_rows()
    payload = {
        "body": [{"text": "5 000 Kč za nepoužití ochranné přilby.", "zdroj_index": 1, "typ": "fakt"}],
        "nenalezeno": False,
    }
    calls = _mock_ollama(monkeypatch, [json.dumps(payload)])
    result = ai_search.answer(QUERY, rows)

    prompt = calls[0]["prompt"]
    assert SOD_DOC in prompt
    assert f"[1] {SOD_DOC}" in prompt
    assert SANCTION_DOC not in prompt
    assert "12.500" not in prompt
    assert "Sankčním řádem" in prompt
    assert "stejném řádku" in prompt
    assert "1 až 3" in prompt
    assert calls[0]["num_predict"] == ai_search.CONCISE_JSON_NUM_PREDICT == 768
    assert calls[0]["format"] == ai_search.CONCISE_ANSWER_SCHEMA

    assert result["citations"] is rows
    assert [c["document"] for c in result["citations"]] == [
        SOD_DOC, SANCTION_DOC, OTHER_CONTRACT,
    ]
    assert "5 000" in result["answer"]
    assert "12 500" not in result["answer"]
    assert SOD_DOC in result["answer"]
    assert SANCTION_DOC not in result["answer"]


def test_checklist_path_keeps_default_num_predict(monkeypatch):
    rows = _haus365_rows()
    payload = {"shrnuti": "ok", "oblasti": [], "nenalezene": []}
    calls = _mock_ollama(monkeypatch, [json.dumps(payload)])
    ai_search.answer("Jaké jsou požadavky investora na dokumentaci?", rows)
    assert calls[0]["num_predict"] == ai_search.OLLAMA_NUM_PREDICT
    assert calls[0]["num_predict"] != ai_search.CONCISE_JSON_NUM_PREDICT
