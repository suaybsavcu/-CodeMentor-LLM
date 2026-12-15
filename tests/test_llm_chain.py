"""llm_chain.py için birim testleri (sahte retriever ve LLM; ağ/API gerektirmez)."""
import pytest

import llm_chain
from llm_chain import (
    NO_CONTEXT_ANSWER,
    answer_question,
    build_prompt,
    check_citations,
    filter_chunks,
    unique_sources,
)

CHUNKS = [
    {"text": "liste comprehension: [x*2 for x in xs]", "source": "ders4.pdf", "page": 3, "distance": 0.2},
    {"text": "for döngüsü örneği", "source": "ders4.pdf", "page": 3, "distance": 0.4},
    {"text": "sınıflar", "source": "ders7.md", "page": None, "distance": 1.5},
]


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def query(self, question, top_k):
        return self.chunks[:top_k]


class FakeLLM:
    def __init__(self, reply="Cevap [Kaynak 1]"):
        self.reply = reply
        self.calls = []

    def complete(self, system, prompt):
        self.calls.append((system, prompt))
        return self.reply


def test_build_prompt_contains_labeled_context_and_question():
    prompt = build_prompt("  Comprehension nedir? ", CHUNKS[:1])
    assert "[Kaynak 1: ders4.pdf, sayfa 3]" in prompt
    assert "Soru: Comprehension nedir?" in prompt


def test_filter_chunks_drops_far_results():
    assert len(filter_chunks(CHUNKS, None)) == 3
    assert [c["distance"] for c in filter_chunks(CHUNKS, 0.5)] == [0.2, 0.4]


def test_unique_sources_dedupes_in_order():
    assert unique_sources(CHUNKS) == ["ders4.pdf, sayfa 3", "ders7.md"]


def test_answer_calls_llm_and_returns_sources():
    llm = FakeLLM("  Cevap [Kaynak 1]  ")
    result = answer_question("soru", FakeRetriever(CHUNKS), llm, top_k=2)
    assert result.text == "Cevap [Kaynak 1]"
    assert result.sources == ["ders4.pdf, sayfa 3"]
    assert result.used_llm
    system, prompt = llm.calls[0]
    assert "[Kaynak N]" in system and "for döngüsü" in prompt


def test_no_relevant_context_skips_llm():
    llm = FakeLLM()
    result = answer_question("soru", FakeRetriever(CHUNKS), llm, max_distance=0.1)
    assert result.text == NO_CONTEXT_ANSWER
    assert result.sources == [] and not result.used_llm
    assert llm.calls == []


def test_anthropic_backend_requires_env_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        llm_chain.AnthropicLLM()


def test_check_citations_splits_valid_and_invalid():
    text = "A [Kaynak 2] B [Kaynak 1: ders4.pdf, sayfa 3] C [Kaynak 2] D [Kaynak 7] E [Kaynak 0]"
    assert check_citations(text, 3) == ([1, 2], [0, 7])
    assert check_citations("atıf yok", 3) == ([], [])


def test_answer_reports_cited_and_invalid_citations():
    llm = FakeLLM(reply="Önce [Kaynak 1], sonra uydurma [Kaynak 5].")
    ans = answer_question("comprehension?", FakeRetriever(CHUNKS), llm, top_k=2)
    assert ans.cited == [1]
    assert ans.invalid_citations == [5]
