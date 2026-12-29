"""eval_answers.py için birim testleri (sahte retriever ve LLM; ağ/API gerektirmez)."""
import pytest

from eval_answers import evaluate_answers, latency_summary
from llm_chain import answer_question

CHUNKS = [
    {"text": "liste comprehension", "source": "ders4.pdf", "page": 3, "distance": 0.2},
    {"text": "for döngüsü", "source": "ders3.md", "page": None, "distance": 0.4},
    {"text": "sınıflar", "source": "ders7.md", "page": None, "distance": 1.5},
]


class FakeRetriever:
    def query(self, question, top_k):
        return CHUNKS[:top_k]


class ScriptedLLM:
    """Her soruya sırayla verilen cevabı döndürür."""

    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, prompt):
        return self.replies.pop(0)


def test_answer_reports_cited_sources_in_order_without_duplicates():
    llm = ScriptedLLM(["[Kaynak 2] ve [Kaynak 1, 2] ile [Kaynak 9]"])
    answer = answer_question("q", FakeRetriever(), llm, top_k=3)
    assert answer.cited == [1, 2]
    assert answer.cited_sources == ["ders4.pdf", "ders3.md"]
    assert answer.invalid_citations == [9]


def test_evaluate_answers_computes_citation_metrics():
    testset = [
        {"question": "a", "expected_source": "ders4.pdf"},  # beklenen kaynağa atıf
        {"question": "b", "expected_source": "ders7.md"},   # başka kaynağa atıf
        {"question": "c", "expected_source": "ders4.pdf"},  # atıf yok + uydurma atıf
    ]
    llm = ScriptedLLM(["x [Kaynak 1]", "y [Kaynak 2]", "z [Kaynak 5]"])
    result = evaluate_answers(FakeRetriever(), llm, testset, top_k=3)
    assert result["n"] == 3
    assert result["answered_rate"] == pytest.approx(1.0)
    assert result["citation_rate"] == pytest.approx(2 / 3)
    assert result["invalid_citation_rate"] == pytest.approx(1 / 3)
    assert result["grounded_rate"] == pytest.approx(1 / 3)
    assert [r["grounded"] for r in result["per_question"]] == [True, False, False]


def test_unanswered_questions_count_against_grounded_but_not_citation_rate():
    testset = [{"question": "a", "expected_source": "ders4.pdf"}, {"question": "b", "expected_source": "ders4.pdf"}]
    llm = ScriptedLLM(["x [Kaynak 1]"])
    # max_distance tüm parçaları elerse LLM çağrılmaz; sadece ilk soru için cevap var.
    class OneShotRetriever:
        def __init__(self):
            self.calls = 0

        def query(self, question, top_k):
            self.calls += 1
            return CHUNKS[:1] if self.calls == 1 else CHUNKS[2:]

    result = evaluate_answers(OneShotRetriever(), llm, testset, top_k=1, max_distance=1.0)
    assert result["answered_rate"] == pytest.approx(0.5)
    assert result["citation_rate"] == pytest.approx(1.0)
    assert result["grounded_rate"] == pytest.approx(0.5)
    assert result["per_question"][1]["answered"] is False


def test_empty_testset_returns_zero_rates():
    result = evaluate_answers(FakeRetriever(), ScriptedLLM([]), [], top_k=2)
    assert result["n"] == 0
    assert result["citation_rate"] == 0.0 and result["grounded_rate"] == 0.0


def test_context_hit_separates_retrieval_misses_from_citation_misses():
    testset = [
        {"question": "a", "expected_source": "ders4.pdf"},   # bağlamda, atıf var
        {"question": "b", "expected_source": "ders3.md"},    # bağlamda, atıf yok -> üretim hatası
        {"question": "c", "expected_source": "ders9.md"},    # bağlamda değil -> retrieval hatası
    ]
    llm = ScriptedLLM(["x [Kaynak 1]", "y [Kaynak 1]", "z [Kaynak 1]"])
    result = evaluate_answers(FakeRetriever(), llm, testset, top_k=2)
    assert [r["context_hit"] for r in result["per_question"]] == [True, True, False]
    assert result["context_hit_rate"] == pytest.approx(2 / 3)
    assert result["grounded_given_context_rate"] == pytest.approx(1 / 2)


def test_answer_lists_context_sources_without_duplicates():
    class DupRetriever:
        def query(self, question, top_k):
            return [CHUNKS[0], dict(CHUNKS[0], page=4), CHUNKS[1]]

    answer = answer_question("q", DupRetriever(), ScriptedLLM(["[Kaynak 1]"]), top_k=3)
    assert answer.context_sources == ["ders4.pdf", "ders3.md"]


def test_latency_summary_uses_nearest_rank_p95():
    assert latency_summary([]) is None
    values = [float(i) for i in range(1, 21)]  # 1..20 s
    assert latency_summary(values) == {"mean": 10.5, "median": 10.5, "p95": 19.0}
    assert latency_summary([2.0]) == {"mean": 2.0, "median": 2.0, "p95": 2.0}


def test_evaluate_answers_reports_latency_of_answered_questions_only():
    ticks = iter([0.0, 1.5, 10.0, 10.0])  # q1 takes 1.5 s, q2 is not answered (0 s)

    class EmptyRetriever:
        def __init__(self):
            self.calls = 0

        def query(self, question, top_k):
            self.calls += 1
            return CHUNKS[:top_k] if self.calls == 1 else []

    result = evaluate_answers(EmptyRetriever(), ScriptedLLM(["[Kaynak 1]"]),
                              [{"question": "a", "expected_source": "ders4.pdf"},
                               {"question": "b", "expected_source": "ders4.pdf"}],
                              top_k=2, clock=lambda: next(ticks))
    assert [r["latency_s"] for r in result["per_question"]] == [1.5, 0.0]
    assert result["latency"] == {"mean": 1.5, "median": 1.5, "p95": 1.5}
