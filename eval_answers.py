"""CodeMentor-LLM - Cevap düzeyinde atıf değerlendirmesi.

`eval_retrieval.py` doğru parçanın getirilip getirilmediğini ölçer; bu betik bir
adım ileri gidip LLM cevabının o parçaya atıf yapıp yapmadığını ölçer. Aynı test
seti biçimini kullanır (`question`, `expected_source`).

Metrikler (n = soru sayısı):
- answered_rate: LLM'in çağrıldığı soruların oranı (bağlam bulunamayan sorular hariç).
- citation_rate: cevaplanan sorular içinde en az bir geçerli [Kaynak N] atfı olanlar.
- invalid_citation_rate: cevaplanan sorular içinde bağlamda olmayan numaraya atıf yapanlar
  (modelin kaynak uydurduğunun işareti).
- grounded_rate: tüm sorular içinde cevabın beklenen kaynağa atıf yaptığı oran.
- context_hit_rate: tüm sorular içinde beklenen kaynağın LLM'e verilen bağlamda olduğu oran
  (retrieval + --max-distance filtresi sonrası).
- grounded_given_context_rate: beklenen kaynak bağlamdayken cevabın ona atıf yaptığı oran.

- latency: LLM'in çağrıldığı sorularda cevap süresi (saniye; retrieval dahil): mean / median / p95.
  Claude API ile yerel Ollama modelini atıf kalitesinin yanında hız açısından da karşılaştırmak için.

Son ikisi hatanın nerede olduğunu ayırır: context_hit_rate düşükse sorun retrieval'da,
context_hit_rate yüksek ama grounded_given_context_rate düşükse sorun cevap üretiminde.

Bu metrikler atıfları kontrol eder; cümlelerin kaynakla anlamca örtüşmesini
(tam faithfulness) ölçmez.

Kullanım (ANTHROPIC_API_KEY gerekir, her soru bir API çağrısıdır):
    python eval_answers.py --testset data/retrieval_testset.json --top-k 4 --output-json answers.json
"""
import argparse
import json
import math
import statistics
import time
from typing import Any, Callable, Optional

from eval_retrieval import load_testset
from llm_chain import BACKENDS, LLM, answer_question, make_llm
from retriever import DEFAULT_TOP_K, Retriever


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def latency_summary(seconds: list[float]) -> Optional[dict[str, float]]:
    """Süre listesinin mean / median / p95 özeti (p95: nearest-rank yöntemi); liste boşsa None."""
    if not seconds:
        return None
    ordered = sorted(seconds)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {"mean": round(statistics.fmean(ordered), 3), "median": round(statistics.median(ordered), 3),
            "p95": round(p95, 3)}


def evaluate_answers(retriever: Any, llm: LLM, testset: list[dict[str, Any]], top_k: int = DEFAULT_TOP_K,
                     max_distance: Optional[float] = None,
                     clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """Her soruyu cevaplatır ve atıf metriklerini (bkz. modül açıklaması) döndürür.

    ``clock`` cevap süresini ölçmek için kullanılır (testlerde sahte saat verilebilir).
    """
    rows = []
    for item in testset:
        start = clock()
        answer = answer_question(item["question"], retriever, llm, top_k=top_k, max_distance=max_distance)
        elapsed = clock() - start
        rows.append({
            "question": item["question"],
            "expected_source": item["expected_source"],
            "answered": answer.used_llm,
            "cited": answer.cited,
            "invalid_citations": answer.invalid_citations,
            "cited_sources": answer.cited_sources,
            "grounded": item["expected_source"] in answer.cited_sources,
            "context_hit": item["expected_source"] in answer.context_sources,
            "latency_s": round(elapsed, 3),
        })
    n = len(rows)
    answered = [r for r in rows if r["answered"]]
    in_context = [r for r in rows if r["context_hit"]]
    return {
        "top_k": top_k,
        "max_distance": max_distance,
        "n": n,
        "answered_rate": _rate(len(answered), n),
        "citation_rate": _rate(sum(bool(r["cited"]) for r in answered), len(answered)),
        "invalid_citation_rate": _rate(sum(bool(r["invalid_citations"]) for r in answered), len(answered)),
        "grounded_rate": _rate(sum(r["grounded"] for r in rows), n),
        "context_hit_rate": _rate(len(in_context), n),
        "grounded_given_context_rate": _rate(sum(r["grounded"] for r in in_context), len(in_context)),
        "latency": latency_summary([r["latency_s"] for r in answered]),
        "per_question": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM cevaplarının atıf oranlarını test setinde ölçer.")
    parser.add_argument("--testset", required=True, help="Soru / beklenen kaynak JSON dosyası")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-distance", type=float, default=None,
                        help="llm_chain.py ile aynı: bu mesafeden uzak parçaları kullanma")
    parser.add_argument("--db-path", default="chroma_db")
    parser.add_argument("--embedding-model", default=None, help="ingest.py'de kullanılan model")
    parser.add_argument("--backend", choices=BACKENDS, default="anthropic",
                        help="LLM arka ucu: anthropic (API) ya da ollama (yerel açık kaynak model)")
    parser.add_argument("--model", default=None, help="Model adı (verilmezse arka ucun varsayılanı)")
    parser.add_argument("--output-json", default=None, help="Sonuçları JSON olarak kaydet")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error(f"--top-k pozitif olmalı, verilen: {args.top_k}")

    testset = load_testset(args.testset)
    retriever = Retriever(args.db_path, embedding_model=args.embedding_model)
    result = evaluate_answers(retriever, make_llm(args.backend, args.model), testset, args.top_k, args.max_distance)
    result["model"] = args.model

    for r in result["per_question"]:
        mark = "OK " if r["grounded"] else ("---" if not r["answered"] else "YOK")
        print(f"[{mark}] {r['question']}  (beklenen: {r['expected_source']}, atıf: {r['cited_sources'] or '-'})")
    print(f"\nn={result['n']}  answered={result['answered_rate']:.3f}  citation={result['citation_rate']:.3f}  "
          f"invalid_citation={result['invalid_citation_rate']:.3f}  grounded={result['grounded_rate']:.3f}")
    print(f"context_hit={result['context_hit_rate']:.3f}  "
          f"grounded_given_context={result['grounded_given_context_rate']:.3f}  "
          "(context_hit düşükse sorun retrieval'da, değilse cevap üretiminde)")
    if result["latency"]:
        lat = result["latency"]
        print(f"latency (s): mean={lat['mean']:.2f}  median={lat['median']:.2f}  p95={lat['p95']:.2f}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Sonuçlar kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
