"""ingest.py için birim testleri (chromadb/pypdf gerektirmez)."""
from pathlib import Path

import pytest

from ingest import SUPPORTED_SUFFIXES, chunk_text, load_document, make_chunk_id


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
