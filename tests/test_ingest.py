"""ingest.py için birim testleri (chromadb/pypdf gerektirmez)."""
from pathlib import Path

import pytest

from ingest import (
    SUPPORTED_SUFFIXES,
    build_records,
    chunk_text,
    ingest,
    load_document,
    make_chunk_id,
)


def test_chunk_text_covers_whole_text_with_overlap():
    text = "".join(chr(ord("a") + i % 26) for i in range(1200))
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    assert all(len(c) <= 500 for c in chunks)
    # ardışık parçalar 50 karakter örtüşmeli
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-50:] == nxt[:50]
    # örtüşme çıkarılınca orijinal metin geri elde edilmeli
    rebuilt = chunks[0] + "".join(c[50:] for c in chunks[1:])
    assert rebuilt == text


def test_chunk_text_short_and_empty_input():
    assert chunk_text("merhaba", chunk_size=500, overlap=50) == ["merhaba"]
    assert chunk_text("", chunk_size=500, overlap=50) == []
    assert chunk_text("   \n\t  ", chunk_size=500, overlap=50) == []


@pytest.mark.parametrize("chunk_size, overlap", [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_chunk_text_rejects_invalid_params(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc" * 100, chunk_size=chunk_size, overlap=overlap)


def test_make_chunk_id_is_deterministic_and_path_aware(tmp_path: Path):
    a = tmp_path / "hafta1" / "notlar.md"
    b = tmp_path / "hafta2" / "notlar.md"

    assert make_chunk_id(a, tmp_path, 0) == make_chunk_id(a, tmp_path, 0)
    assert make_chunk_id(a, tmp_path, 0) != make_chunk_id(b, tmp_path, 0)
    assert make_chunk_id(a, tmp_path, 3) == "hafta1/notlar.md::3"


def test_load_document_reads_text_files(tmp_path: Path):
    f = tmp_path / "ornek.py"
    f.write_text("print('liste comprehension')\n", encoding="utf-8")
    assert "liste comprehension" in load_document(f)
    assert ".py" in SUPPORTED_SUFFIXES


def test_build_records_keeps_chunks_within_pages(tmp_path: Path):
    pdf = tmp_path / "ders4.pdf"
    pages = [(1, "a" * 600), (2, "ikinci sayfa"), (3, "   ")]
    ids, docs, metas = build_records(pages, pdf, tmp_path)

    assert ids == ["ders4.pdf::0", "ders4.pdf::1", "ders4.pdf::2"]
    assert [m["page"] for m in metas] == [1, 1, 2]
    assert docs[2] == "ikinci sayfa"
    assert all(m["path"] == "ders4.pdf" and m["source"] == "ders4.pdf" for m in metas)


def test_build_records_text_file_has_no_page(tmp_path: Path):
    f = tmp_path / "hafta1" / "notlar.md"
    _, _, metas = build_records([(None, "kısa not")], f, tmp_path)
    assert metas == [{"source": "notlar.md", "path": "hafta1/notlar.md", "chunk_index": 0}]


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def delete(self, where):
        self.rows = {k: v for k, v in self.rows.items() if v[1].get("path") != where["path"]}

    def upsert(self, ids, documents, metadatas):
        for i, d, m in zip(ids, documents, metadatas):
            self.rows[i] = (d, m)


def test_reingest_removes_stale_chunks_when_file_shrinks(tmp_path: Path):
    f = tmp_path / "notlar.txt"
    f.write_text("x" * 1200, encoding="utf-8")
    col = FakeCollection()
    assert ingest(str(tmp_path), collection=col) == 3

    f.write_text("kısa", encoding="utf-8")
    assert ingest(str(tmp_path), collection=col) == 1
    assert list(col.rows) == ["notlar.txt::0"]
