"""Lifecycle of an empty extract: status PRÁZDNÝ, row kept, not a success.

Does not change parsers, OCR, chunker, embedding, or retrieval. The fixtures
only produce extract text that is already empty under the current extractors.
"""
import sqlite3
import zipfile
from pathlib import Path

import ai_search
import diagnostics


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return [[0.1, 0.2, 0.3] for _ in texts]


# Minimal 1x1 PNG. Present so the fixture is image-only, not text-only.
_PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
    "0000000c49444154789c63f80f00000101000518d84e0000000049454e44ae426082"
)

_IMAGE_ONLY_DOCUMENT_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body><w:p><w:r><w:drawing/></w:r></w:p></w:body></w:document>"
)


def write_image_only_docx(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        archive.writestr("word/document.xml", _IMAGE_ONLY_DOCUMENT_XML)
        archive.writestr("word/media/image1.png", _PNG_1X1)
    return path


def _status(db: Path, name: str) -> str:
    con = sqlite3.connect(db)
    try:
        row = con.execute(
            "SELECT s.status FROM index_status s JOIN documents d ON d.path=s.path WHERE d.name=?",
            (name,),
        ).fetchone()
        return row[0] if row else ""
    finally:
        con.close()


def _doc_chunk_count(db: Path, name: str) -> tuple[int, int]:
    con = sqlite3.connect(db)
    try:
        docs = con.execute("SELECT count(*) FROM documents WHERE name=?", (name,)).fetchone()[0]
        chunks = con.execute(
            "SELECT count(*) FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.name=?",
            (name,),
        ).fetchone()[0]
        return docs, chunks
    finally:
        con.close()


def _runtime(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    base = tmp_path / "AI Search"
    db = base / "database/project.sqlite3"
    lance = base / "lance/project"
    db.parent.mkdir(parents=True)
    lance.mkdir(parents=True)
    return root, base, db, lance


def test_empty_txt_is_prazdny_not_processed(tmp_path):
    root, base, db, lance = _runtime(tmp_path)
    (root / "empty.txt").write_text("")
    (root / "kept.txt").write_text("indexovaný obsah")
    embeddings = FakeEmbeddings()

    text, _ = ai_search.extract(root / "empty.txt")
    assert text == ""
    assert ai_search.chunks(text) == []

    result = ai_search.sync(root, db, lance, embeddings)
    assert result["empty"] == 1
    assert result["added"] == 1
    assert result["unchanged"] == 0
    assert result["errors"] == 0
    assert result["skipped"] == 0
    assert _status(db, "empty.txt") == "PRÁZDNÝ"
    assert _doc_chunk_count(db, "empty.txt") == (1, 0)
    assert _status(db, "kept.txt") == "NOVÝ"
    assert embeddings.calls == 1

    data = diagnostics.collect_diagnostics(str(root), base)
    txt = data["extensions"]["TXT"]
    assert txt["empty"] == 1
    assert txt["processed"] == 1
    assert txt["unchanged"] == 0
    assert txt["errors"] == 0


def test_image_only_docx_fixture_is_prazdny(tmp_path):
    root, base, db, lance = _runtime(tmp_path)
    docx = write_image_only_docx(root / "scan.docx")
    (root / "kept.txt").write_text("indexovaný obsah")

    text, method = ai_search.extract(docx)
    assert method == "office_xml"
    assert text.strip() == ""
    assert ai_search.chunks(text) == []

    result = ai_search.sync(root, db, lance, FakeEmbeddings())
    assert result["empty"] == 1
    assert result["added"] == 1
    assert result["errors"] == 0
    assert _status(db, "scan.docx") == "PRÁZDNÝ"
    assert _doc_chunk_count(db, "scan.docx") == (1, 0)

    data = diagnostics.collect_diagnostics(str(root), base)
    assert data["extensions"]["DOCX"]["empty"] == 1
    assert data["extensions"]["DOCX"]["processed"] == 0
    assert data["extensions"]["TXT"]["processed"] == 1


def test_existing_nonempty_document_stays_unchanged(tmp_path):
    root, base, db, lance = _runtime(tmp_path)
    (root / "kept.txt").write_text("indexovaný obsah")
    (root / "empty.txt").write_text("")
    embeddings = FakeEmbeddings()

    first = ai_search.sync(root, db, lance, embeddings)
    assert first["added"] == 1
    assert first["empty"] == 1

    second = ai_search.sync(root, db, lance, embeddings)
    assert second["unchanged"] == 1
    assert second["empty"] == 1
    assert second["added"] == 0
    assert second["changed"] == 0
    assert second["errors"] == 0
    assert _status(db, "kept.txt") == "NEZMĚNĚNÝ"
    assert _status(db, "empty.txt") == "PRÁZDNÝ"
    assert _doc_chunk_count(db, "kept.txt")[1] >= 1
    assert _doc_chunk_count(db, "empty.txt") == (1, 0)

    data = diagnostics.collect_diagnostics(str(root), base)
    txt = data["extensions"]["TXT"]
    assert txt["unchanged"] == 1
    assert txt["empty"] == 1
    assert txt["processed"] == 0


def test_empty_extract_does_not_break_index_integrity(tmp_path):
    root, base, db, lance = _runtime(tmp_path)
    (root / "kept.txt").write_text("indexovaný obsah")
    (root / "empty.txt").write_text("")
    write_image_only_docx(root / "scan.docx")
    lock = base / "database/.index.lock"

    ai_search.sync(root, db, lance, FakeEmbeddings())
    check = diagnostics.verify_index(db, lance, lock)
    assert check["ok"], check
    assert check["documents"] == 3
    assert check["chunks"] >= 1
    assert check["missing_embeddings"] == 0
    assert check["orphan_embeddings"] == 0
    assert _doc_chunk_count(db, "empty.txt") == (1, 0)
    assert _doc_chunk_count(db, "scan.docx") == (1, 0)


def test_legacy_zero_chunk_row_counts_as_empty_in_diagnostics(tmp_path):
    """Production leftover: documents row, 0 chunks, stale NEZMĚNĚNÝ status."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "photo.png").write_bytes(b"not-used")
    base = tmp_path / "AI Search"
    db = base / "database/project.sqlite3"
    lance = base / "lance/project"
    db.parent.mkdir(parents=True)
    lance.mkdir(parents=True)
    con = ai_search.connect(db)
    con.execute(
        "INSERT INTO documents(path,relative_path,name,project,content_hash,size,mtime_ns,inode,extraction) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (str(root / "photo.png"), "photo.png", "photo.png", "P", "a" * 64, 1, 1, 1, "stav_skenu_ocr"),
    )
    con.execute(
        "INSERT INTO index_status(path,content_hash,status) VALUES(?,?,?)",
        (str(root / "photo.png"), "a" * 64, "NEZMĚNĚNÝ"),
    )
    con.commit()
    con.close()
    data = diagnostics.collect_diagnostics(str(root), base)
    other = data["extensions"]["OSTATNÍ"]
    assert other["empty"] == 1
    assert other["unchanged"] == 0
    assert other["processed"] == 0
    assert other["errors"] == 0
