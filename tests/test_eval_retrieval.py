"""eval_retrieval.py için birim testleri (sahte koleksiyon; chromadb gerektirmez)."""
import json

import pytest

from eval_retrieval import evaluate, first_hit_rank, load_testset
from retriever import Retriever


class KeywordCollection:
    """Soru metnine göre sabit kaynak sıralaması döndüren sahte koleksiyon."""

    RANKINGS = {
        "liste": ["ders4.pdf", "ders3.md", "ders1.txt"],
        "döngü": ["ders1.txt", "ders3.md", "ders4.pdf"],
        "sınıf": ["ders1.txt", "ders3.md", "ders4.pdf"],
    }

    def query(self, query_texts, n_results):
        key = next(k for k in self.RANKINGS if k in query_texts[0])
        sources = self.RANKINGS[key][:n_results]
        return {
            "documents": [[f"parça {s}" for s in sources]],
            "metadatas": [[{"source": s} for s in sources]],
            "distances": [[0.1 * i for i in range(len(sources))]],
        }


def test_first_hit_rank():
    assert first_hit_rank(["a", "b", "b"], "b") == 2
    assert first_hit_rank(["a"], "z") is None
    assert first_hit_rank([], "a") is None


def test_evaluate_hit_at_k_and_mrr():
    testset = [
        {"question": "liste nedir", "expected_source": "ders4.pdf"},    # rank 1
        {"question": "döngü nedir", "expected_source": "ders3.md"},     # rank 2
        {"question": "sınıf nedir", "expected_source": "ders9.pdf"},    # yok
    ]
    r = evaluate(Retriever(collection=KeywordCollection()), testset, top_k=3)
    assert r["n"] == 3
    assert r["hit_at_k"] == pytest.approx(2 / 3)
    assert r["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert [q["rank"] for q in r["per_question"]] == [1, 2, None]


def test_evaluate_respects_top_k():
    testset = [{"question": "döngü nedir", "expected_source": "ders3.md"}]
    assert evaluate(Retriever(collection=KeywordCollection()), testset, top_k=1)["hit_at_k"] == 0.0


def test_load_testset_validates_fields(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"question": "q", "expected_source": "a.md"}]), encoding="utf-8")
    assert load_testset(str(good))[0]["expected_source"] == "a.md"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"question": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_testset(str(bad))

    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_testset(str(empty))
