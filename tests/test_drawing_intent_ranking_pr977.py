"""PR9.7.7 — DRAWING_LOOKUP post-retrieval ranking bonus.

Lookup queries must prefer a DRAWING sheet over KD minutes. Process questions
that mention a výkres must not demote KD via this layer.
"""
from __future__ import annotations

import hashlib
import inspect
import re

import pytest

import ai_search
import ai_search_config
import document_class_affinity as dca
import drawing_intent_ranking as dirank


LOOKUP_Q = "najdi výkres monolitu 3.PP"
APPROVAL_Q = "jak probíhalo schválení výkresu tvaru 3.PP"
DRAWING_NAME = "D.1.2.02_Tvar_stropu_3.PP.pdf"
KD_NAME = "260728_KD_zapis.txt"


class _HashedEmbeddings:
    """Token-hashed fake embedder so KD minutes and drawing sheets diverge."""

    name = "fake"

    def encode(self, texts, **kw):
        vectors = []
        for text in texts:
            vector = [0.0] * 16
            for token in re.findall(r"\w+", (text or "").casefold()):
                digest = hashlib.sha256(token[:6].encode()).digest()
                vector = [a + (b / 127.5 - 1.0) for a, b in zip(vector, digest[:16])]
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


def _text_pdf(text: str) -> bytes:
    """Tiny pdftotext-readable PDF so DRAWING files keep a .pdf suffix."""
    payload = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >> stream\n" % len(payload) + payload + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    parts = [b"%PDF-1.4\n"]
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(b"".join(parts)))
        parts.append(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref_at = len(b"".join(parts))
    xref = [b"xref\n0 %d\n" % (len(objects) + 1), b"0000000000 65535 f \n"]
    for off in offsets:
        xref.append(b"%010d 00000 n \n" % off)
    parts.extend(xref)
    parts.append(
        b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, xref_at)
    )
    return b"".join(parts)


@pytest.fixture
def backend(tmp_path):
    root = tmp_path / "Projekt"
    root.mkdir()
    (root / DRAWING_NAME).write_bytes(_text_pdf("tvar stropu nad 3.PP"))
    (root / KD_NAME).write_text(
        "Zápis z kontrolního dne. Jak probíhalo schválení výkresu tvaru 3.PP. "
        "Schválení výkresu tvaru stropu nad 3.PP bylo projednáno na KD. "
        "VD monolitu. Úkol: schválení výkresu tvaru. "
        "výkres tvaru stropu nad 3.PP VD monolitu schválení kontrolní den"
    )
    (root / "poznamka.txt").write_text("dodací list betonové směsi krychelná zkouška")
    embeddings = _HashedEmbeddings()
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    ai_search.sync(root, db, lance, embeddings)
    return tmp_path, embeddings


def _docs(rows):
    return [row["document"] for row in rows]


def test_flag_default_is_on():
    assert ai_search_config.DRAWING_INTENT_RANKING_ENABLED is True
    assert ai_search.DRAWING_INTENT_RANKING_ENABLED is True


@pytest.mark.parametrize("query", [
    LOOKUP_Q,
    "najdi půdorys 3.PP",
    "najít schéma výztuže",
    "vyhledej detail atypického styku",
])
def test_lookup_intent_fires(query):
    assert dirank.is_drawing_lookup_intent(query) is True


@pytest.mark.parametrize("query", [
    APPROVAL_Q,
    "jak probíhalo schválení výkresu",
    "smlouva monolit",
    "výkres monolitu",
    "kdo schválil výkres tvaru",
])
def test_process_and_bare_drawing_queries_are_not_lookup(query):
    assert dirank.is_drawing_lookup_intent(query) is False


def test_lookup_boosts_drawing_filename_not_kd():
    drawing = dirank.compute_drawing_intent_bonus(LOOKUP_Q, DRAWING_NAME, "")
    kd = dirank.compute_drawing_intent_bonus(LOOKUP_Q, KD_NAME, "")
    assert drawing.lookup is True
    assert drawing.document_class == dca.DocumentClass.DRAWING.value
    assert "tvar" in drawing.filename_tokens
    assert drawing.bonus == pytest.approx(
        dirank.DRAWING_CLASS_BONUS + dirank.FILENAME_TOKEN_BONUS
    )
    assert kd.bonus == pytest.approx(0.0)
    assert kd.reason == "lookup_no_signal"


def test_approval_query_is_zero_for_drawing_and_kd():
    drawing = dirank.compute_drawing_intent_bonus(APPROVAL_Q, DRAWING_NAME, "")
    kd = dirank.compute_drawing_intent_bonus(APPROVAL_Q, KD_NAME, "")
    assert drawing.bonus == 0.0
    assert kd.bonus == 0.0
    assert drawing.reason == "not_drawing_lookup"
    assert kd.reason == "not_drawing_lookup"


def test_does_not_penalize_minutes():
    kd = dirank.compute_drawing_intent_bonus(LOOKUP_Q, KD_NAME, "")
    assert kd.bonus >= 0.0
    assert kd.document_class == dca.DocumentClass.MINUTES.value


def test_acceptance_lookup_drawing_in_top3(backend, monkeypatch):
    state, embeddings = backend
    monkeypatch.setattr(ai_search, "DRAWING_INTENT_RANKING_ENABLED", True)
    rows = ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8,
    )
    top3 = _docs(rows)[:3]
    assert DRAWING_NAME in top3
    drawing = next(row for row in rows if row["document"] == DRAWING_NAME)
    assert drawing["match"]["drawing_intent_ranking"]["lookup"] is True
    assert drawing["match"]["drawing_intent_ranking"]["bonus"] > 0


def test_acceptance_approval_keeps_kd_on_top(backend, monkeypatch):
    """Process questions must not receive DRAWING_LOOKUP boost.

    DCA mismatch on MINUTES (PR9.6.0) is a separate layer and is left off
    here so the fixture isolates this PR: KD stays above the sheet.
    """
    state, embeddings = backend
    monkeypatch.setattr(ai_search, "DOCUMENT_CLASS_AFFINITY_ENABLED", False)
    monkeypatch.setattr(ai_search, "DRAWING_INTENT_RANKING_ENABLED", True)
    rows = ai_search.search(
        APPROVAL_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8,
        is_question=True,
    )
    assert rows
    assert rows[0]["document"] == KD_NAME
    assert DRAWING_NAME not in _docs(rows)[:1]
    for row in rows:
        trace = row["match"]["drawing_intent_ranking"]
        assert trace["lookup"] is False
        assert trace["bonus"] == 0.0


def test_approval_order_unchanged_vs_flag_off(backend, monkeypatch):
    state, embeddings = backend
    monkeypatch.setattr(ai_search, "DRAWING_INTENT_RANKING_ENABLED", False)
    off = ai_search.search(
        APPROVAL_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8,
        is_question=True,
    )
    monkeypatch.setattr(ai_search, "DRAWING_INTENT_RANKING_ENABLED", True)
    on = ai_search.search(
        APPROVAL_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8,
        is_question=True,
    )
    assert _docs(off) == _docs(on)
    assert all(row["match"]["drawing_intent_ranking"]["bonus"] == 0.0 for row in on)


def test_flag_off_has_no_trace_key(backend, monkeypatch):
    state, embeddings = backend
    monkeypatch.setattr(ai_search, "DRAWING_INTENT_RANKING_ENABLED", False)
    rows = ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings,
    )
    assert rows
    assert "drawing_intent_ranking" not in rows[0]["match"]


def test_dca_drawing_match_stays_neutral():
    detail = dca.compute_class_affinity(LOOKUP_Q, DRAWING_NAME, "")
    assert detail.document_class is dca.DocumentClass.DRAWING
    assert detail.bonus == 0.0
    assert detail.reason == "drawing_match_neutral"


def test_module_has_no_project_hardcodes():
    src = inspect.getsource(dirank)
    blob = dirank.fold(src)
    for forbidden in (
        "nds", "smichov", "smíchov", "3.pp", "d.1.2.02", "tvar_stropu",
    ):
        assert forbidden not in blob, f"unexpected hardcoded {forbidden!r}"
