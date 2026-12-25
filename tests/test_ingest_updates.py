"""Yeniden yükleme davranışı: koleksiyon, ChromaDB'nin kullanılan alt kümesini taklit eder."""
from ingest import ingest


class Collection:
    def __init__(self):
        self.rows, self.batch_sizes = {}, []

    def delete(self, where):
        self.rows = {i: m for i, m in self.rows.items() if m["path"] != where["path"]}

    def upsert(self, ids, documents, metadatas):
        self.batch_sizes.append(len(ids))
        self.rows.update(zip(ids, metadatas))


def test_emptied_file_loses_its_old_chunks(tmp_path):
    notes, collection = tmp_path / "ders.md", Collection()
    notes.write_text("Döngüler", encoding="utf-8")
    ingest(str(tmp_path), collection=collection)
    assert len(collection.rows) == 1
    notes.write_text("", encoding="utf-8")
    ingest(str(tmp_path), collection=collection)
    assert collection.rows == {}


def test_large_file_is_written_in_batches(tmp_path):
    (tmp_path / "kitap.txt").write_text("kelime " * 4000, encoding="utf-8")
    collection = Collection()
    total = ingest(str(tmp_path), collection=collection, chunk_size=12, chunk_overlap=0)
    assert total == len(collection.rows) > 2000
    assert max(collection.batch_sizes) <= 1000
