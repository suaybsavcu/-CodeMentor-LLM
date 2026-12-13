"""retriever.py için birim testleri (sahte koleksiyon; chromadb gerektirmez)."""
import pytest

from retriever import Retriever, format_chunks, results_to_chunks


class FakeCollection:
    def __init__(self):
        self.calls = []

    def query(self, query_texts, n_results):
        self.calls.append((query_texts, n_results))
        return {
            "documents": [["liste comprehension örneği", "for döngüsü"]],
            "metadatas": [[{"source": "ders4.pdf"}, None]],
            "distances": [[0.12, 0.85]],
        }


def test_results_to_chunks_keeps_order_and_handles_missing_meta():
    chunks = results_to_chunks(FakeCollection().query(["q"], 2))
    assert [c["source"] for c in chunks] == ["ders4.pdf", "bilinmiyor"]
    assert [c["distance"] for c in chunks] == [0.12, 0.85]


def test_format_chunks_labels_sources():
    out = format_chunks([{"text": "a", "source": "x.md"}, {"text": "b", "source": "y.py"}])
    assert out == "[Kaynak 1: x.md]\na\n\n---\n\n[Kaynak 2: y.py]\nb"
    assert format_chunks([]) == ""


def test_retriever_passes_top_k_to_collection():
    fake = FakeCollection()
    ctx = Retriever(collection=fake).format_context("liste comprehension nedir?", top_k=2)
    assert fake.calls == [(["liste comprehension nedir?"], 2)]
    assert ctx.startswith("[Kaynak 1: ders4.pdf]")


@pytest.mark.parametrize("question, top_k", [("", 3), ("   ", 3), ("soru", 0), ("soru", -1)])
def test_retriever_rejects_invalid_input(question, top_k):
    with pytest.raises(ValueError):
        Retriever(collection=FakeCollection()).query(question, top_k)


def test_page_number_is_carried_into_source_label():
    results = {
        "documents": [["liste örneği", "notlar"]],
        "metadatas": [[{"source": "ders4.pdf", "page": 3}, {"source": "hafta1.md"}]],
        "distances": [[0.1, 0.2]],
    }
    chunks = results_to_chunks(results)
    assert [c["page"] for c in chunks] == [3, None]
    assert format_chunks(chunks).startswith("[Kaynak 1: ders4.pdf, sayfa 3]\nliste örneği")
    assert "[Kaynak 2: hafta1.md]" in format_chunks(chunks)
