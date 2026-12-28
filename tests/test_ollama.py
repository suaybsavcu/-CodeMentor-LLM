"""OllamaLLM / make_llm testleri: ağ çağrısı taklit edilir, sunucu gerekmez."""
import io
import json
import urllib.error

import pytest

import llm_chain
from llm_chain import OllamaLLM, make_llm


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ollama_sends_system_and_user_messages(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(json.dumps({"message": {"content": "Cevap [Kaynak 1]"}}).encode("utf-8"))

    monkeypatch.setattr(llm_chain.urllib.request, "urlopen", fake_urlopen)
    llm = OllamaLLM(model="mistral", base_url="localhost:11434/")
    assert llm.complete("sistem", "soru") == "Cevap [Kaynak 1]"
    assert seen["url"] == "http://localhost:11434/api/chat"
    body = seen["body"]
    assert body["model"] == "mistral" and body["stream"] is False
    assert body["options"]["temperature"] == 0.0
    assert body["messages"] == [{"role": "system", "content": "sistem"}, {"role": "user", "content": "soru"}]


def test_ollama_connection_error_is_explained(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(llm_chain.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="ollama serve"):
        OllamaLLM().complete("s", "p")


def test_make_llm_picks_backend_and_default_model():
    llm = make_llm("ollama")
    assert isinstance(llm, OllamaLLM) and llm.model == llm_chain.DEFAULT_OLLAMA_MODEL
    assert make_llm("ollama", "qwen2.5:7b").model == "qwen2.5:7b"


def test_make_llm_rejects_unknown_backend():
    with pytest.raises(ValueError):
        make_llm("openai")
