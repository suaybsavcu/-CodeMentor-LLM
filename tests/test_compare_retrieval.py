"""compare_retrieval.py için birim testleri."""
import json

import pytest

from compare_retrieval import compare, format_table, load_result, summarize


def _result(mrr, hit, n=3, curve=None, model="all-MiniLM-L6-v2"):
    return {"top_k": 2, "n": n, "hit_at_k": hit, "mrr": mrr, "embedding_model": model,
            "hit_curve": curve if curve is not None else {"1": mrr, "2": hit}}


def test_load_result_rejects_non_eval_json(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"foo": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="eksik alanlar"):
        load_result(str(path))


def test_summarize_converts_curve_keys_to_int():
    row = summarize("e5", _result(0.5, 0.8))
    assert row["hit_curve"] == {1: 0.5, 2: 0.8}
    assert row["label"] == "e5"


def test_compare_sorts_by_mrr_and_warns_on_different_n():
    rows = [summarize("a", _result(0.4, 0.9)), summarize("b", _result(0.7, 0.8, n=5))]
    ranked, warnings = compare(rows)
    assert [r["label"] for r in ranked] == ["b", "a"]
    assert len(warnings) == 1


def test_compare_no_warning_for_same_testset():
    rows = [summarize("a", _result(0.4, 0.9)), summarize("b", _result(0.7, 0.8))]
    assert compare(rows)[1] == []


def test_format_table_handles_missing_curve():
    rows = [summarize("yeni", _result(0.5, 0.8)), summarize("eski", _result(0.3, 0.6, curve={}))]
    table = format_table(rows)
    assert "hit@2" in table
    eski_line = next(line for line in table.splitlines() if line.startswith("eski"))
    assert eski_line.split()[-1] == "-"


def test_format_table_shows_diversity_when_present():
    res = _result(0.5, 0.8)
    res["mean_distinct_ratio"] = 0.75
    table = format_table([summarize("mmr", res), summarize("eski", _result(0.3, 0.6))])
    assert "çeşitlilik" in table
    assert "0.750" in next(line for line in table.splitlines() if line.startswith("mmr"))
    assert next(line for line in table.splitlines() if line.startswith("eski")).split()[4] == "-"
