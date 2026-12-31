"""CodeMentor-LLM - Retrieval + LLM: kaynak gösteren cevap üretimi.

Akış: soru -> Retriever (ChromaDB) -> bağlam + talimat -> LLM -> cevap + kaynak listesi.

LLM katmanı değiştirilebilir: `complete(system, prompt) -> str` metodu olan her
nesne kullanılabilir. Varsayılan arka uç Anthropic API'dir; anahtar yalnızca
`ANTHROPIC_API_KEY` ortam değişkeninden okunur, koda yazılmaz. `--backend ollama`
ile yerel bir Ollama sunucusundaki açık kaynak model kullanılır.
"""
import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from retriever import DEFAULT_TOP_K, Retriever, format_chunks, format_source

DEFAULT_MODEL = os.environ.get("CODEMENTOR_MODEL", "claude-sonnet-5-5")
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
BACKENDS = ("anthropic", "ollama")
NO_CONTEXT_ANSWER = (
    "Bu soruyu ders materyallerinde bulamadım. Soruyu farklı ifade etmeyi "
    "ya da ilgili notları `ingest.py` ile yüklemeyi deneyebilirsin."
)

SYSTEM_PROMPT = (
    "Sen CodeMentor adında bir programlama mentorusun. Yalnızca verilen ders "
    "materyali parçalarına dayanarak Türkçe cevap ver. Kullandığın her bilgi için "
    "[Kaynak N] biçiminde atıf yap. Cevap parçalarda yoksa bunu açıkça söyle ve "
    "tahmin yürütme."
)


# [Kaynak 1], [Kaynak 1: ders.pdf, sayfa 3], [Kaynak 1, 2], [Kaynak 1 ve Kaynak 2]
CITATION_RE = re.compile(r"\[Kaynak\s+(\d+(?:\s*(?:,|ve)\s*(?:Kaynak\s+)?\d+)*)(?::[^\]]*)?\]")


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    used_llm: bool = True
    # Cevapta geçen geçerli [Kaynak N] numaraları ve bağlamda olmayan (uydurma) numaralar.
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    # Geçerli atıf yapılan parçaların dosya adları (`source`), ilk görülme sırasıyla.
    cited_sources: list[str] = field(default_factory=list)
    # LLM'e bağlam olarak verilen parçaların dosya adları (`source`), tekrarsız.
    context_sources: list[str] = field(default_factory=list)


def check_citations(text: str, n_chunks: int) -> tuple[list[int], list[int]]:
    """Cevaptaki [Kaynak N] atıflarını bağlamdaki parça sayısına göre doğrular.

    Döndürür: (geçerli atıflar, geçersiz atıflar) — ikisi de sıralı ve tekrarsız.
    Geçersiz atıf (ör. 3 parça varken [Kaynak 7]) modelin kaynak uydurduğunun işaretidir;
    hiç atıf olmaması da sadakat açısından kötü bir işarettir.
    """
    numbers = sorted({int(n) for group in CITATION_RE.findall(text) for n in re.findall(r"\d+", group)})
    valid = [n for n in numbers if 1 <= n <= n_chunks]
    invalid = [n for n in numbers if not 1 <= n <= n_chunks]
    return valid, invalid


def build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Kaynak etiketli bağlam ve soruyu tek bir kullanıcı mesajında birleştirir."""
    return (
        "Ders materyali parçaları:\n\n"
        f"{format_chunks(chunks)}\n\n"
        f"Soru: {question.strip()}\n\n"
        "Cevabını yalnızca yukarıdaki parçalara dayandır ve [Kaynak N] ile atıf yap."
    )


def filter_chunks(chunks: list[dict[str, Any]], max_distance: Optional[float]) -> list[dict[str, Any]]:
    """`max_distance` verilirse sorudan çok uzak (alakasız) parçaları eler."""
    if max_distance is None:
        return list(chunks)
    return [c for c in chunks if c.get("distance") is not None and c["distance"] <= max_distance]


def unique_sources(chunks: list[dict[str, Any]]) -> list[str]:
    """Kaynak etiketlerini ilk görülme sırasıyla, tekrarsız döndürür."""
    seen: list[str] = []
    for c in chunks:
        label = format_source(c)
        if label not in seen:
            seen.append(label)
    return seen


def answer_question(
    question: str,
    retriever: Any,
    llm: LLM,
    top_k: int = DEFAULT_TOP_K,
    max_distance: Optional[float] = None,
) -> Answer:
    """Soruyu cevaplar. Uygun bağlam yoksa LLM çağrılmaz (halüsinasyonu önler)."""
    chunks = filter_chunks(retriever.query(question, top_k), max_distance)
    if not chunks:
        return Answer(text=NO_CONTEXT_ANSWER, sources=[], used_llm=False)
    text = llm.complete(SYSTEM_PROMPT, build_prompt(question, chunks)).strip()
    cited, invalid = check_citations(text, len(chunks))
    cited_sources = list(dict.fromkeys(chunks[n - 1]["source"] for n in cited))
    return Answer(text=text, sources=unique_sources(chunks), cited=cited, invalid_citations=invalid,
                  cited_sources=cited_sources,
                  context_sources=list(dict.fromkeys(c["source"] for c in chunks)))


def answer_warnings(answer: Answer) -> list[str]:
    """Cevabın kaynağa sadakatiyle ilgili uyarıları döndürür (CLI ve arayüz ortak kullanır)."""
    warnings = []
    if answer.used_llm and not answer.cited:
        warnings.append("Cevapta hiç [Kaynak N] atfı yok; materyale dayandığı doğrulanamadı.")
    if answer.invalid_citations:
        warnings.append(f"Bağlamda olmayan kaynak numaraları: {answer.invalid_citations}")
    return warnings


def format_answer(answer: Answer, markdown: bool = False) -> str:
    """Cevabı uyarılar ve kaynak listesiyle birlikte tek bir metne dönüştürür.

    ``markdown=True`` Streamlit gibi arayüzler için kaynakları madde listesi ve
    uyarıları alıntı olarak biçimler; aksi halde düz terminal çıktısı üretir.
    """
    parts = [answer.text]
    for w in answer_warnings(answer):
        parts.append(f"> ⚠️ {w}" if markdown else f"[Uyarı] {w}")
    if answer.sources:
        header = "**Kaynaklar:**" if markdown else "Kaynaklar:"
        bullet = "- " if markdown else "  - "
        parts.append(header + "\n" + "\n".join(f"{bullet}{s}" for s in answer.sources))
    return "\n\n".join(parts)


class AnthropicLLM:
    """Anthropic Messages API arka ucu (`pip install anthropic`)."""

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY ortam değişkeni tanımlı değil")
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OllamaLLM:
    """Yerel Ollama sunucusu arka ucu (açık kaynak Llama / Mistral / Qwen; API anahtarı gerekmez).

    Ollama'nın `/api/chat` uç noktasını standart kütüphane ile çağırır, ek paket gerektirmez.
    Model önceden `ollama pull <model>` ile indirilmiş olmalıdır.
    """

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, base_url: str = DEFAULT_OLLAMA_URL,
                 timeout: float = 120.0, temperature: float = 0.0):
        if not base_url.startswith(("http://", "https://")):
            base_url = "http://" + base_url  # OLLAMA_HOST genelde "localhost:11434" biçiminde verilir
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"
        self.timeout = timeout
        # 0 sıcaklık: aynı soru aynı cevabı verir, eval_answers.py sonuçları tekrarlanabilir olur.
        self.temperature = temperature

    def complete(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Ollama hata döndürdü ({exc.code}); model indirildi mi? "
                               f"`ollama pull {self.model}`") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama sunucusuna bağlanılamadı ({self.url}); `ollama serve` çalışıyor mu?") from exc
        return data.get("message", {}).get("content", "")


def make_llm(backend: str = "anthropic", model: Optional[str] = None) -> LLM:
    """Seçilen arka uç için LLM nesnesi döndürür; ``model`` verilmezse arka ucun varsayılanı kullanılır."""
    if backend == "anthropic":
        return AnthropicLLM(model or DEFAULT_MODEL)
    if backend == "ollama":
        return OllamaLLM(model or DEFAULT_OLLAMA_MODEL)
    raise ValueError(f"bilinmeyen arka uç: {backend} (seçenekler: {', '.join(BACKENDS)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ders materyallerine dayalı, kaynak gösteren cevap üretir.")
    parser.add_argument("question", help="Sorulacak soru")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--db-path", default="chroma_db")
    parser.add_argument("--embedding-model", default=None, help="ingest.py'de kullanılan model")
    parser.add_argument("--max-distance", type=float, default=None,
                        help="Bu mesafeden uzak parçaları kullanma (alakasız bağlamı eler)")
    parser.add_argument("--mmr", type=float, default=None, metavar="LAMBDA",
                        help="MMR ile tekrar eden bağlam parçalarını azalt (0-1, ör. 0.5)")
    parser.add_argument("--backend", choices=BACKENDS, default="anthropic",
                        help="LLM arka ucu: anthropic (API) ya da ollama (yerel açık kaynak model)")
    parser.add_argument("--model", default=None,
                        help=f"Model adı (varsayılan: anthropic için {DEFAULT_MODEL}, ollama için {DEFAULT_OLLAMA_MODEL})")
    parser.add_argument("--show-prompt", action="store_true",
                        help="LLM çağırmadan oluşturulan prompt'u yazdır")
    args = parser.parse_args()
    if args.mmr is not None and not 0.0 <= args.mmr <= 1.0:
        parser.error(f"--mmr 0 ile 1 arasında olmalı, verilen: {args.mmr}")

    retriever = Retriever(args.db_path, embedding_model=args.embedding_model, mmr_lambda=args.mmr)
    if args.show_prompt:
        chunks = filter_chunks(retriever.query(args.question, args.top_k), args.max_distance)
        print(build_prompt(args.question, chunks))
        return

    result = answer_question(args.question, retriever, make_llm(args.backend, args.model),
                             top_k=args.top_k, max_distance=args.max_distance)
    print(format_answer(result))


if __name__ == "__main__":
    main()
