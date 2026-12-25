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

    def delete(self, where=None, ids=None):
        if ids is not None:
            self.rows = {k: v for k, v in self.rows.items() if k not in ids}
        else:
            self.rows = {k: v for k, v in self.rows.items() if v[1].get("path") != where["path"]}

    def get(self, include):
        return {"ids": list(self.rows), "metadatas": [m for _, m in self.rows.values()]}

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


def test_build_records_respects_custom_chunk_size(tmp_path: Path):
    pdf = tmp_path / "ders4.pdf"
    _, docs, metas = build_records([(1, "a" * 250)], pdf, tmp_path, chunk_size=100, overlap=10)
    assert [len(d) for d in docs] == [100, 100, 70]
    assert [m["chunk_index"] for m in metas] == [0, 1, 2]


def test_ingest_uses_chunk_params(tmp_path: Path):
    (tmp_path / "notlar.txt").write_text("x" * 1200, encoding="utf-8")
    col = FakeCollection()
    assert ingest(str(tmp_path), collection=col, chunk_size=300, chunk_overlap=0) == 4


def test_ingest_rejects_invalid_chunk_params_before_touching_db(tmp_path: Path):
    (tmp_path / "notlar.txt").write_text("x" * 1200, encoding="utf-8")
    col = FakeCollection()
    with pytest.raises(ValueError):
        ingest(str(tmp_path), collection=col, chunk_size=100, chunk_overlap=100)
    assert col.rows == {}


@pytest.mark.parametrize("extra", [["--chunk-size", "0"], ["--chunk-size", "100", "--chunk-overlap", "100"]])
def test_cli_rejects_invalid_chunk_params(tmp_path: Path, monkeypatch, extra):
    import ingest as ingest_module

    monkeypatch.setattr(ingest_module, "ingest", lambda *a, **k: pytest.fail("ingest çağrılmamalı"))
    monkeypatch.setattr("sys.argv", ["ingest.py", "--source", str(tmp_path), *extra])
    with pytest.raises(SystemExit) as exc:
        ingest_module.main()
    assert exc.value.code == 2


def test_cli_passes_chunk_params(tmp_path: Path, monkeypatch):
    import ingest as ingest_module

    calls = {}
    monkeypatch.setattr(ingest_module, "ingest", lambda *a, **k: calls.update(k))
    monkeypatch.setattr("sys.argv", ["ingest.py", "--source", str(tmp_path),
                                     "--chunk-size", "300", "--chunk-overlap", "30"])
    ingest_module.main()
    assert calls["chunk_size"] == 300 and calls["chunk_overlap"] == 30
    assert calls["prune"] is False


def test_prune_removes_chunks_of_deleted_files(tmp_path: Path):
    (tmp_path / "alt").mkdir()
    keep = tmp_path / "alt" / "kalan.md"
    gone = tmp_path / "silinecek.txt"
    keep.write_text("kalan içerik", encoding="utf-8")
    gone.write_text("x" * 1200, encoding="utf-8")
    col = FakeCollection()
    ingest(str(tmp_path), collection=col)
    col.rows["elle::0"] = ("path alanı yok", {"source": "elle"})

    gone.unlink()
    ingest(str(tmp_path), collection=col)
    assert any(k.startswith("silinecek.txt::") for k in col.rows)  # varsayılan: silmez

    assert ingest(str(tmp_path), collection=col, prune=True) == 1
    assert sorted(col.rows) == ["alt/kalan.md::0", "elle::0"]


def test_cli_passes_prune_flag(tmp_path: Path, monkeypatch):
    import ingest as ingest_module

    calls = {}
    monkeypatch.setattr(ingest_module, "ingest", lambda *a, **k: calls.update(k))
    monkeypatch.setattr("sys.argv", ["ingest.py", "--source", str(tmp_path), "--prune"])
    ingest_module.main()
    assert calls["prune"] is True


def test_chunk_text_does_not_split_words():
    words = [f"kelime{i}" for i in range(300)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)
    # örtüşme yokken her parça yalnızca tam kelimelerden oluşmalı ve hepsi sırayla geri gelmeli
    assert " ".join(chunks).split() == words


def test_chunk_text_prefers_line_breaks_in_code():
    code = "\n".join(f"total = total + values[{i}]  # adim {i}" for i in range(40))
    chunks = chunk_text(code, chunk_size=200, overlap=0)
    lines = code.split("\n")
    for c in chunks:
        assert len(c) <= 200
        assert all(line in lines for line in c.split("\n"))  # hiçbir satır ortadan bölünmemiş


def test_chunk_text_keeps_overlap_after_soft_break():
    text = " ".join(f"w{i:03d}" for i in range(200))  # 4 karakterlik kelimeler
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    for prev, nxt in zip(chunks, chunks[1:]):
        # sonraki parça, önceki parçanın son tam kelimesini yeniden içerir (bağlam kopmaz)
        assert prev.split()[-1] in nxt.split()
    words = text.split()
    assert {w for c in chunks for w in c.split() if w in words} == set(words)


def test_chunk_text_does_not_emit_tail_already_covered_by_overlap():
    # Metin tam bir parça boyundaysa yalnızca örtüşmeden oluşan ikinci bir parça üretilmemeli.
    assert chunk_text("a" * 500, chunk_size=500, overlap=50) == ["a" * 500]


def test_chunk_text_hard_cuts_when_no_separator():
    assert [len(c) for c in chunk_text("x" * 250, chunk_size=100, overlap=10)] == [100, 100, 70]
