"""eval_retrieval.py için birim testleri (sahte koleksiyon; chromadb gerektirmez)."""
import json

import pytest

from eval_retrieval import (distance_stats, distinct_ratio, evaluate, first_hit_rank, hit_curve, load_testset, unknown_sources,
                            per_source_breakdown)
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


class PagedCollection:
    """Aynı PDF'in farklı sayfalarını döndüren sahte koleksiyon."""

    def query(self, query_texts, n_results):
        metas = [{"source": "ders4.pdf", "page": 2}, {"source": "ders4.pdf", "page": 3}, {"source": "ders3.md"}]
        metas = metas[:n_results]
        return {
            "documents": [["parça"] * len(metas)],
            "metadatas": [metas],
            "distances": [[0.1 * i for i in range(len(metas))]],
        }


def test_first_hit_rank_with_page():
    sources, pages = ["a.pdf", "a.pdf", "b.md"], [2, 3, None]
    assert first_hit_rank(sources, "a.pdf", pages, expected_page=3) == 2
    assert first_hit_rank(sources, "a.pdf", pages, expected_page=9) is None
    assert first_hit_rank(sources, "a.pdf", pages) == 1
    with pytest.raises(ValueError):
        first_hit_rank(sources, "a.pdf", expected_page=3)


def test_evaluate_page_level_hits():
    testset = [
        {"question": "q1", "expected_source": "ders4.pdf", "expected_page": 3},  # rank 2
        {"question": "q2", "expected_source": "ders4.pdf"},                      # rank 1 (sayfa önemsiz)
        {"question": "q3", "expected_source": "ders4.pdf", "expected_page": 7},  # yok
    ]
    r = evaluate(Retriever(collection=PagedCollection()), testset, top_k=3)
    assert [q["rank"] for q in r["per_question"]] == [2, 1, None]
    assert r["mrr"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert r["per_question"][0]["retrieved"][0] == "ders4.pdf, sayfa 2"


def test_load_testset_validates_expected_page(tmp_path):
    for bad_page in (0, -1, "3", 2.5, True):
        path = tmp_path / "bad_page.json"
        path.write_text(json.dumps([{"question": "q", "expected_source": "a.pdf", "expected_page": bad_page}]),
                        encoding="utf-8")
        with pytest.raises(ValueError):
            load_testset(str(path))


def test_distance_stats():
    assert distance_stats([]) is None
    assert distance_stats([0.3, 0.1, 0.2]) == pytest.approx({"min": 0.1, "median": 0.2, "max": 0.3})


def test_evaluate_reports_hit_distances():
    testset = [
        {"question": "liste nedir", "expected_source": "ders4.pdf"},    # rank 1 -> 0.0
        {"question": "döngü nedir", "expected_source": "ders3.md"},     # rank 2 -> 0.1
        {"question": "sınıf nedir", "expected_source": "ders9.pdf"},    # yok
    ]
    r = evaluate(Retriever(collection=KeywordCollection()), testset, top_k=3)
    assert [q["hit_distance"] for q in r["per_question"]] == pytest.approx([0.0, 0.1, None])
    assert r["hit_distance_stats"] == pytest.approx({"min": 0.0, "median": 0.05, "max": 0.1})


def test_hit_curve_is_cumulative_over_k():
    curve = hit_curve([1, 3, None, 2], top_k=3)
    assert curve == {1: 0.25, 2: 0.5, 3: 0.75}
    assert hit_curve([], top_k=2) == {1: 0.0, 2: 0.0}
    with pytest.raises(ValueError):
        hit_curve([1], top_k=0)


def test_evaluate_reports_hit_curve_matching_hit_at_k():
    testset = [
        {"question": "liste nedir", "expected_source": "ders4.pdf"},  # rank 1
        {"question": "döngü nasıl", "expected_source": "ders3.md"},  # rank 2
    ]
    result = evaluate(Retriever(collection=KeywordCollection()), testset, top_k=3)
    assert result["hit_curve"] == {1: 0.5, 2: 1.0, 3: 1.0}
    assert result["hit_curve"][3] == result["hit_at_k"]


def test_per_source_breakdown_sorted_weakest_first():
    rows = [
        {"expected_source": "a.pdf", "rank": 1},
        {"expected_source": "a.pdf", "rank": None},
        {"expected_source": "b.md", "rank": 2},
        {"expected_source": "c.txt", "rank": None},
    ]
    out = per_source_breakdown(rows)
    assert list(out) == ["c.txt", "a.pdf", "b.md"]
    assert out["a.pdf"] == {"n": 2, "hits": 1, "hit_at_k": 0.5, "mrr": 0.5}
    assert out["b.md"]["mrr"] == pytest.approx(0.5)
    assert per_source_breakdown([]) == {}


def test_evaluate_reports_per_source():
    testset = [
        {"question": "liste nedir", "expected_source": "ders4.pdf"},    # rank 1
        {"question": "döngü nedir", "expected_source": "ders3.md"},     # rank 2
        {"question": "sınıf nedir", "expected_source": "ders3.md"},     # rank 2
    ]
    r = evaluate(Retriever(collection=KeywordCollection()), testset, top_k=3)
    assert r["per_source"]["ders3.md"] == {"n": 2, "hits": 2, "hit_at_k": 1.0, "mrr": 0.5}
    assert list(r["per_source"]) == ["ders3.md", "ders4.pdf"]


def test_unknown_sources_lists_expected_files_missing_from_index():
    testset = [
        {"question": "liste?", "expected_source": "ders4.pdf"},
        {"question": "döngü?", "expected_source": "ders_3.md"},
        {"question": "sınıf?", "expected_source": "ders_3.md"},
        {"question": "sınıf 2?", "expected_source": "ders9.pdf"},
    ]
    assert unknown_sources(testset, {"ders4.pdf", "ders3.md"}) == ["ders9.pdf", "ders_3.md"]
    assert unknown_sources(testset[:1], {"ders4.pdf"}) == []


def test_retriever_indexed_sources_reads_collection_metadata():
    class Collection:
        def get(self, include):
            assert include == ["metadatas"]
            return {"metadatas": [{"source": "a.pdf", "page": 1}, {"source": "a.pdf", "page": 2},
                                  {"source": "b.md"}, None, {}]}

    assert Retriever(collection=Collection()).indexed_sources() == {"a.pdf", "b.md"}


def test_distinct_ratio_counts_repeated_pages():
    assert distinct_ratio(["a.pdf, sayfa 1", "a.pdf, sayfa 1", "b.md"]) == pytest.approx(2 / 3)
    assert distinct_ratio(["a.pdf, sayfa 1", "a.pdf, sayfa 2"]) == 1.0
    assert distinct_ratio([]) is None


def test_evaluate_reports_mean_distinct_ratio():
    retriever = Retriever(collection=KeywordCollection())
    result = evaluate(retriever, [{"question": "liste nedir", "expected_source": "ders4.pdf"}], top_k=3)
    assert result["per_question"][0]["distinct_ratio"] == 1.0
    assert result["mean_distinct_ratio"] == 1.0


def test_bootstrap_ci_brackets_point_estimates_and_is_reproducible():
    from eval_retrieval import bootstrap_ci

    ranks = [1, 2, None, 1, 3, None, 1, 2, 1, None]
    hit, mrr = 7 / 10, (1 + 0.5 + 1 + 1 / 3 + 1 + 0.5 + 1) / 10
    ci = bootstrap_ci(ranks, n_resamples=500, seed=1)
    assert 0.0 <= ci["hit_at_k"]["low"] <= hit <= ci["hit_at_k"]["high"] <= 1.0
    assert 0.0 <= ci["mrr"]["low"] <= mrr <= ci["mrr"]["high"] <= 1.0
    assert bootstrap_ci(ranks, n_resamples=500, seed=1) == ci


def test_bootstrap_ci_edge_cases():
    from eval_retrieval import bootstrap_ci

    assert bootstrap_ci([]) is None
    all_hits = bootstrap_ci([1, 1, 1], n_resamples=50)
    assert all_hits["hit_at_k"] == {"low": 1.0, "high": 1.0}
    assert all_hits["mrr"] == {"low": 1.0, "high": 1.0}
    with pytest.raises(ValueError):
        bootstrap_ci([1], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1], confidence=1.0)
