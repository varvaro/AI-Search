"""PR9.8.6 — drawing-lookup admission from live document metadata.

The acceptance gap this channel closes is Phase-1: a sheet whose body is OCR
noise never enters the BM25/vector pool, so no Phase-3 bonus can reach it.
These tests lock the admission semantics, the intent gate, the DRAWING class
guard, the one-chunk-per-document bound, the knowledge-table isolation, and the
flag-OFF identity of search().
"""
from __future__ import annotations

import ast
import hashlib
import re
import sqlite3
from pathlib import Path

import pytest

import ai_search
import ai_search_config
import document_class_affinity as dca
import drawing_intent_ranking as dirank
import drawing_metadata_admission as dma
import query_expansion

LOOKUP_Q = "najdi výkres monolitu 3.PP"
SIBLING_SHAPE_Q = "najdi výkres tvaru stropu 3.PP"
SIBLING_STROP_Q = "najdi výkres stropu 3.PP"
PROCESS_Q = "jak probíhalo schválení výkresu tvaru 3.PP"
TARGET = "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
SIBLING_2PP = "D.1.2.03_-_Tvar_stropu_2.PP.pdf"
# No floor token and no query subject token: only reachable via monolit→tvar.
INVISIBLE = "D.9.9.99_-_Tvar_desky.pdf"
NOISE_PDF = "D.1.4.b.2_Pudorys_VZT_3.PP.pdf"
KD_NAME = "260728_KD_zapis_o_monolitu.txt"
TZ_NAME = "Technicka_zprava_stropu_3.PP.txt"
BUDGET_NAME = "ZL_012_rozpocet_vyztuze_stropu_3.PP.xlsx"
CONTRACT_NAME = "Smlouva_monolit_3.PP.pdf"


# --- fixtures ---------------------------------------------------------------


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


class _HashedEmbeddings:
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


def _seed_documents_db(path: Path, documents: list[tuple]) -> Path:
    """Minimal documents+chunks schema for collect_metadata_candidates.

    Each entry is (name, relative_path, chunks) where chunks is a list of
    body strings in ordinal order. No FTS, no Lance, no knowledge tables.
    """
    connection = sqlite3.connect(path)
    connection.executescript(
        """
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
            extraction TEXT NOT NULL
        );
        CREATE TABLE chunks(
            id TEXT PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL,
            heading TEXT NOT NULL,
            text TEXT NOT NULL
        );
        """
    )
    for index, (name, relative_path, bodies) in enumerate(documents, start=1):
        digest = hashlib.sha256(f"{index}:{name}".encode()).hexdigest()
        connection.execute(
            "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?)",
            (index, f"/proj/{relative_path}", relative_path, name, "proj",
             digest, 100, 0, index, "text"),
        )
        for ordinal, body in enumerate(bodies):
            connection.execute(
                "INSERT INTO chunks VALUES(?,?,?,?,?)",
                (f"{digest}:{ordinal}", index, ordinal, "", body),
            )
    connection.commit()
    connection.close()
    return path


@pytest.fixture
def metadata_db(tmp_path):
    """Corpus that isolates admission from body retrieval.

    TARGET has OCR-noise chunks (short), so body FTS cannot help. KD / TZ /
    budget / contract carry the query's body vocabulary but are not DRAWINGS
    (or do not match the subject+floor rule). Sibling 2.PP exists for the
    floor gate. A bare půdorys sheet exists so a sheet-type-only match must
    not flood the pool when a subject is also present.
    """
    return _seed_documents_db(tmp_path / "meta.sqlite3", [
        (TARGET, f"Statika/{TARGET}", ["<", "Ma", "x" * 200]),
        (SIBLING_2PP, f"Statika/{SIBLING_2PP}", ["noise", "y" * 180]),
        ("D.1.2.02 - TVAR 3.PP.pdf", "Statika/D.1.2.02 - TVAR 3.PP.pdf",
         ["a", "z" * 150]),
        (NOISE_PDF, f"VZT/{NOISE_PDF}", ["vzt", "w" * 160]),
        (KD_NAME, f"KD/{KD_NAME}", [
            "výkres monolitu 3.PP monolit tvar stropu schválení " * 20]),
        (TZ_NAME, f"TZ/{TZ_NAME}", ["technická zpráva stropu 3.PP monolit"]),
        (BUDGET_NAME, f"ZL/{BUDGET_NAME}", ["rozpočet výztuže stropu 3.PP"]),
        (CONTRACT_NAME, f"Smlouvy/{CONTRACT_NAME}",
         ["smlouva monolit 3.PP výkres"]),
        ("Nabidka_vykres_prilohy.pdf", "Nabidky/Nabidka_vykres_prilohy.pdf",
         ["nabídka vč. výkres přílohy"]),
        ("BOZP_schema_stavby.pdf", "BOZP/BOZP_schema_stavby.pdf",
         ["BOZP schéma stavby"]),
        ("Tabulka_vykazu_vymer_stropu.xlsx",
         "Vykazy/Tabulka_vykazu_vymer_stropu.xlsx",
         ["výkaz výměr stropu"]),
    ])


@pytest.fixture
def search_backend(tmp_path):
    """Indexed project: OCR-noise drawings + KD body competitor + noise filler.

    INVISIBLE has no floor / no query subject token in the filename, so with
    expand_query=False BM25 cannot reach it; the metadata channel still can,
    because it applies the existing monolit→tvar expansion itself.
    """
    root = tmp_path / "Projekt"
    root.mkdir()
    (root / TARGET).write_bytes(_text_pdf("x"))
    (root / SIBLING_2PP).write_bytes(_text_pdf("y"))
    (root / INVISIBLE).write_bytes(_text_pdf("z"))
    (root / KD_NAME).write_text(
        "Zápis KD. Schválení výkresu monolitu 3.PP. "
        "monolit výkres tvar stropu 3.PP schválení " * 40
    )
    for i in range(200):
        (root / f"noise_{i:03d}.txt").write_text(
            f"běžný stavební zápis číslo {i} beton výztuž monolit výkres 3.PP"
        )
    embeddings = _HashedEmbeddings()
    db = tmp_path / "index.sqlite3"
    lance = tmp_path / "lance"
    ai_search.sync(root, db, lance, embeddings)
    return tmp_path, embeddings


# --- 1. feature flag default ------------------------------------------------


def test_flag_is_on_by_default_since_pr987():
    assert ai_search_config.DRAWING_METADATA_ADMISSION_ENABLED is True
    assert ai_search.DRAWING_METADATA_ADMISSION_ENABLED is True


def test_flag_off_monkeypatch_still_disables_the_channel(search_backend, monkeypatch):
    """Activation is reversible by configuration alone."""
    state, embeddings = search_backend
    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", False)
    called = {"n": 0}
    real = dma.collect_metadata_candidates

    def spy(*args, **kwargs):
        called["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(
        ai_search.drawing_metadata_admission, "collect_metadata_candidates", spy)
    ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8)
    assert called["n"] == 0
    assert ai_search_config.DRAWING_METADATA_ADMISSION_ENABLED is True


# --- 2. intent gating -------------------------------------------------------


@pytest.mark.parametrize("query", [
    LOOKUP_Q,
    SIBLING_SHAPE_Q,
    SIBLING_STROP_Q,
    "najdi Tvar stropu 3.PP",
    "najdi výkres monolitu 2.PP",
])
def test_lookup_queries_activate_the_channel(metadata_db, query):
    result = dma.collect_metadata_candidates(metadata_db, query)
    assert result.activated is True
    assert result.reason in {"ok", "no_new_documents"}


@pytest.mark.parametrize("query", [
    PROCESS_Q,
    "kdo schválil výkres tvaru 3.PP",
    "kdy byl vydán výkres tvaru 3.PP",
    "jaké jsou požadavky na betonáž",
])
def test_process_queries_leave_the_channel_off(metadata_db, query):
    result = dma.collect_metadata_candidates(metadata_db, query)
    assert result.activated is False
    assert result.reason == "no_drawing_lookup_intent"
    assert result.candidates == ()
    assert result.added_ids == ()


def test_intent_gate_reuses_drawing_intent_helper():
    assert dirank.is_drawing_lookup_intent(LOOKUP_Q) is True
    assert dirank.is_drawing_lookup_intent(PROCESS_Q) is False


# --- 3. terms / floors / underscore tokenization ----------------------------


def test_admission_terms_reuse_existing_monolit_expansion():
    selection = dma.admission_terms(LOOKUP_Q)
    assert "tvar" in selection.ordered
    assert "tvar" in selection.subject
    # Existing QE for monolit under drawing intent; no new synonym here.
    expansion = query_expansion.expand_query(LOOKUP_Q)
    assert "tvar" in expansion.terms


def test_letter_words_see_through_underscore_joined_filenames():
    words = set(dma._letter_words("D.1.2.02_-_Tvar_stropu_3.PP.pdf"))
    assert "tvar" in words
    assert "stropu" in words


def test_query_floor_normalisation():
    assert dma.query_floor_values(LOOKUP_Q) == ("3.pp",)
    assert dma.query_floor_values("najdi výkres monolitu 2PP") == ("2.pp",)


# --- 4. admission match / ranking / class guard -----------------------------


def test_q1_admits_target_and_not_kd_or_budget(metadata_db):
    result = dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    assert result.activated is True
    assert result.reason == "ok"
    names = [c.document_name for c in result.candidates]
    assert TARGET in names
    assert KD_NAME not in names
    assert TZ_NAME not in names
    assert BUDGET_NAME not in names
    assert CONTRACT_NAME not in names
    assert all(c.document_class == "DRAWING" for c in result.candidates)
    target = next(c for c in result.candidates if c.document_name == TARGET)
    assert "tvar" in target.matched_terms
    assert target.floor_in_name is True
    assert target.leading_term == "tvar"


def test_floor_gate_keeps_2pp_out_of_3pp_query(metadata_db):
    result = dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    names = [c.document_name for c in result.candidates]
    assert SIBLING_2PP not in names


def test_sibling_2pp_query_admits_2pp_sheet(metadata_db):
    result = dma.collect_metadata_candidates(
        metadata_db, "najdi výkres monolitu 2.PP")
    names = [c.document_name for c in result.candidates]
    assert SIBLING_2PP in names
    assert TARGET not in names


def test_sheet_type_alone_does_not_admit_when_subject_is_present(metadata_db):
    """'půdorys' next to 'retenční nádrže' must not admit every půdorys sheet."""
    result = dma.collect_metadata_candidates(
        metadata_db, "najdi výkres půdorys retenční nádrže")
    names = [c.document_name for c in result.candidates]
    assert NOISE_PDF not in names
    assert result.reason in {"ok", "no_new_documents"}


def test_path_only_match_is_not_enough(metadata_db):
    """A subject word only in the folder must not admit the document."""
    # Seed a DRAWING whose subject lives only in the path, not the filename.
    path = metadata_db.parent / "path_only.sqlite3"
    _seed_documents_db(path, [
        ("D.1.4.99_Rez_AA.pdf", "Statika/Tvar_stropu/D.1.4.99_Rez_AA.pdf",
         ["long enough body for a representative chunk"]),
    ])
    result = dma.collect_metadata_candidates(path, SIBLING_SHAPE_Q)
    assert result.candidates == ()


# --- 5. document dedup, top-K, representative chunk -------------------------


def test_one_candidate_per_document(metadata_db):
    result = dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    document_ids = [c.document_id for c in result.candidates]
    assert len(document_ids) == len(set(document_ids))


def test_top_k_is_bounded(metadata_db):
    result = dma.collect_metadata_candidates(
        metadata_db, LOOKUP_Q, max_documents=1)
    assert len(result.candidates) <= 1
    assert dma.MAX_ADMITTED_DOCUMENTS == 20


def test_representative_chunk_is_the_longest_real_chunk(metadata_db):
    result = dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    target = next(c for c in result.candidates if c.document_name == TARGET)
    connection = sqlite3.connect(f"file:{metadata_db}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT id,ordinal,length(text) FROM chunks WHERE document_id=?"
            " ORDER BY length(text) DESC, ordinal",
            (target.document_id,),
        ).fetchall()
        assert rows
        assert target.chunk_id == rows[0][0]
        assert target.chunk_id.endswith(":2")  # longest body is ordinal 2
        # The admitted id must already exist in chunks — never synthetic.
        assert connection.execute(
            "SELECT 1 FROM chunks WHERE id=?", (target.chunk_id,)
        ).fetchone() is not None
    finally:
        connection.close()


def test_exclude_ids_skips_already_pooled_chunks(metadata_db):
    first = dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    assert first.candidates
    excluded = {c.chunk_id for c in first.candidates}
    again = dma.collect_metadata_candidates(
        metadata_db, LOOKUP_Q, exclude_ids=excluded)
    assert again.added_ids == ()
    assert again.reason == "no_new_documents"


# --- 6. no body scoring / no knowledge dependency ---------------------------


def test_module_source_never_reads_chunk_body_for_scoring():
    """Representative-chunk SQL may ask for length(text), never the body."""
    sql = dma._REPRESENTATIVE_CHUNK_SQL
    assert "length(text)" in sql
    assert re.search(r"\bSELECT\s+text\b", sql, re.IGNORECASE) is None
    assert "chunks_fts" not in sql.casefold()
    assert "bm25" not in sql.casefold()
    # No other executable SQL string may select chunk body either.
    source = Path(dma.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)):
        tree.body[0].value.value = ""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        value = node.value
        if "SELECT" not in value.upper():
            continue
        assert re.search(r"\bSELECT\s+text\b", value, re.IGNORECASE) is None
        assert "chunks_fts" not in value.casefold()
        assert "bm25" not in value.casefold()


def test_module_has_no_knowledge_dependency():
    source = Path(dma.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
    assert imported_modules.isdisjoint({
        "construction_knowledge",
        "construction_knowledge_backfill",
    })
    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)):
        tree.body[0].value.value = ""
    code_literals = "\n".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    for name in (
        "concept_evidence", "document_concepts", "construction_terms",
        "construction_knowledge_backfill",
    ):
        assert name not in code_literals, name


def test_collect_never_queries_knowledge_tables(metadata_db, monkeypatch):
    """Structural runtime guard: the SQL the channel issues must stay on
    documents/chunks only."""
    seen: list[str] = []
    real_connect = dma._connect_ro

    def wrapping(db_path):
        connection = real_connect(db_path)
        original = connection.execute

        def execute(sql, *args, **kwargs):
            seen.append(sql if isinstance(sql, str) else str(sql))
            return original(sql, *args, **kwargs)

        connection.execute = execute  # type: ignore[method-assign]
        return connection

    monkeypatch.setattr(dma, "_connect_ro", wrapping)
    dma.collect_metadata_candidates(metadata_db, LOOKUP_Q)
    joined = "\n".join(seen).casefold()
    for forbidden in (
        "concept_evidence", "document_concepts", "construction_terms",
        "construction_knowledge",
    ):
        assert forbidden not in joined


# --- 7. RRF / search integration + flag OFF identity ------------------------


def test_flag_off_search_does_not_call_metadata_channel(
        search_backend, monkeypatch):
    state, embeddings = search_backend
    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", False)
    called = {"n": 0}
    real = dma.collect_metadata_candidates

    def spy(*args, **kwargs):
        called["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(
        ai_search.drawing_metadata_admission, "collect_metadata_candidates", spy)
    ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8)
    assert called["n"] == 0


def test_flag_off_search_is_identical_across_two_runs(
        search_backend, monkeypatch):
    state, embeddings = search_backend
    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", False)
    a = ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8)
    b = ai_search.search(
        LOOKUP_Q, state / "index.sqlite3", state / "lance", embeddings, limit=8)
    assert [(r["document"], r["chunk_id"], round(r["score"], 12)) for r in a] == [
        (r["document"], r["chunk_id"], round(r["score"], 12)) for r in b
    ]
    assert all(r["match"].get("metadata_admission") is None for r in a)


def test_flag_on_appends_collect_results_into_phase3_pool(
        search_backend, monkeypatch):
    """Wiring test: whatever collect_metadata_candidates returns is pooled.

    Matching semantics are covered by the metadata_db unit tests. This test
    only proves search() appends the channel's chunk ids into Phase-3 and
    records the match key — without depending on BM25/vector accidentally
    already containing the same sheet.
    """
    state, embeddings = search_backend
    query = "najdi výkres monolitu"

    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", False)
    before_trace = ai_search.SearchTrace()
    ai_search.search(
        query, state / "index.sqlite3", state / "lance", embeddings, limit=20,
        expand_query=False, trace=before_trace,
    )
    before_pool = {c["chunk_id"] for c in before_trace.candidates_before_precision}

    connection = sqlite3.connect(f"file:{state / 'index.sqlite3'}?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT c.id,d.id,d.name FROM chunks c "
            "JOIN documents d ON d.id=c.document_id WHERE d.name=?",
            (INVISIBLE,),
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    chunk_id, document_id, document_name = row
    if chunk_id in before_pool:
        connection = sqlite3.connect(f"file:{state / 'index.sqlite3'}?mode=ro", uri=True)
        try:
            outsiders = connection.execute(
                "SELECT c.id,d.id,d.name FROM chunks c "
                "JOIN documents d ON d.id=c.document_id"
            ).fetchall()
        finally:
            connection.close()
        row = next(r for r in outsiders if r[0] not in before_pool)
        chunk_id, document_id, document_name = row

    def fake_collect(db_path, query, *, exclude_ids=(), max_documents=20):
        exclude = set(exclude_ids or ())
        if chunk_id in exclude:
            return dma.MetadataAdmissionResult(
                activated=True, reason="no_new_documents", terms=("tvar",),
            )
        return dma.MetadataAdmissionResult(
            activated=True,
            reason="ok",
            terms=("tvar",),
            documents_matched=1,
            candidates=(dma.MetadataCandidate(
                rank=0,
                chunk_id=chunk_id,
                document_id=document_id,
                document_name=document_name,
                document_class="DRAWING",
                matched_terms=("tvar",),
                leading_term="tvar",
                floor_in_name=False,
            ),),
        )

    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", True)
    monkeypatch.setattr(
        ai_search.drawing_metadata_admission, "collect_metadata_candidates", fake_collect)
    after_trace = ai_search.SearchTrace()
    after = ai_search.search(
        query, state / "index.sqlite3", state / "lance", embeddings, limit=20,
        expand_query=False, trace=after_trace,
    )
    admission = after_trace.metadata.get("drawing_metadata_admission") or {}
    assert admission.get("activated") is True
    assert admission.get("added_count") == 1
    assert admission.get("added_ids") == [chunk_id]
    after_pool = {c["chunk_id"] for c in after_trace.candidates_before_precision}
    assert chunk_id in after_pool
    assert chunk_id not in before_pool
    hit = [r for r in after if r["chunk_id"] == chunk_id]
    if hit:
        assert hit[0]["match"]["metadata_admission"]["leading_term"] == "tvar"


def test_flag_on_process_query_does_not_admit(search_backend, monkeypatch):
    state, embeddings = search_backend
    monkeypatch.setattr(ai_search, "DRAWING_METADATA_ADMISSION_ENABLED", True)
    rows = ai_search.search(
        PROCESS_Q, state / "index.sqlite3", state / "lance", embeddings,
        limit=8, is_question=True,
    )
    for row in rows:
        assert row["match"].get("metadata_admission") is None


def test_no_hardcoded_target_special_case_in_module():
    """No executable special-case for the acceptance sheet / document id."""
    source = Path(dma.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)):
        tree.body[0].value.value = ""
    code = ast.unparse(tree)
    assert "D.1.2.02" not in code
    assert "Tvar_stropu" not in code
    assert "3266" not in code
