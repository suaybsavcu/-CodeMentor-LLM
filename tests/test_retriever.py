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


from retriever import mmr_select  # noqa: E402


def test_mmr_lambda_one_keeps_distance_order():
    emb = [[1, 0], [1, 0], [0, 1]]
    assert mmr_select([0.1, 0.2, 0.3], emb, top_k=3, lambda_mult=1.0) == [0, 1, 2]


def test_mmr_skips_near_duplicate_chunk():
    # Chunk 1 is an exact copy of chunk 0; chunk 2 is slightly farther but different.
    emb = [[1, 0], [1, 0], [0, 1]]
    assert mmr_select([0.10, 0.11, 0.30], emb, top_k=2, lambda_mult=0.5) == [0, 2]


def test_mmr_handles_small_pools_and_bad_lambda():
    assert mmr_select([], [], top_k=3, lambda_mult=0.5) == []
    assert mmr_select([0.4], [[0, 0]], top_k=3, lambda_mult=0.5) == [0]  # zero vector, single item
    with pytest.raises(ValueError):
        mmr_select([0.1], [[1, 0]], top_k=1, lambda_mult=1.5)
    with pytest.raises(ValueError):
        mmr_select([0.1, 0.2], [[1, 0]], top_k=1, lambda_mult=0.5)


class FakeEmbeddingCollection:
    def __init__(self):
        self.calls = []

    def query(self, query_texts, n_results, include=None):
        self.calls.append((n_results, include))
        return {
            "documents": [["for döngüsü", "for döngüsü (kopya)", "while döngüsü", "fonksiyonlar"]],
            "metadatas": [[{"source": "a.md"}, {"source": "a.md"}, {"source": "b.md"}, {"source": "c.md"}]],
            "distances": [[0.10, 0.11, 0.30, 0.90]],
            "embeddings": [[[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]],
        }


def test_retriever_mmr_fetches_more_candidates_and_diversifies():
    fake = FakeEmbeddingCollection()
    chunks = Retriever(collection=fake, mmr_lambda=0.5, fetch_factor=2).query("döngüler", top_k=2)
    assert fake.calls[0][0] == 4 and "embeddings" in fake.calls[0][1]
    assert [c["text"] for c in chunks] == ["for döngüsü", "while döngüsü"]


@pytest.mark.parametrize("kwargs", [{"mmr_lambda": -0.1}, {"mmr_lambda": 2}, {"fetch_factor": 0}])
def test_retriever_rejects_invalid_mmr_settings(kwargs):
    with pytest.raises(ValueError):
        Retriever(collection=FakeCollection(), **kwargs)
