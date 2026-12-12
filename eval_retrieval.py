"""CodeMentor-LLM - Retrieval değerlendirmesi (hit@k ve MRR).

README'deki "manuel test seti ile top-k accuracy" metriğini ölçer.

Test seti JSON dosyası, her soru için beklenen kaynak dosya adını içerir
(ingest.py metadata'daki `source` alanı = dosya adı):

    [
      {"question": "Liste comprehension nedir?", "expected_source": "ders4_listeler.pdf"},
      {"question": "for döngüsü nasıl yazılır?", "expected_source": "ders3_donguler.md"}
    ]

Kullanım:
    python eval_retrieval.py --testset data/retrieval_testset.json --top-k 3
"""
import argparse
import json
from typing import Any, Optional

from retriever import DEFAULT_TOP_K, Retriever


def first_hit_rank(sources: list[str], expected: str) -> Optional[int]:
    """Beklenen kaynağın ilk göründüğü sıra (1'den başlar); hiç yoksa None."""
    for rank, source in enumerate(sources, 1):
        if source == expected:
            return rank
    return None


def load_testset(path: str) -> list[dict[str, str]]:
    """Test setini okur ve her örnekte `question` ile `expected_source` olduğunu doğrular."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Test seti boş olmayan bir liste olmalı")
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not item.get("question") or not item.get("expected_source"):
            raise ValueError(f"{i}. örnekte 'question' ve 'expected_source' zorunlu")
    return data


def evaluate(retriever: Retriever, testset: list[dict[str, str]], top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Her soru için retrieval yapar; hit@k, MRR@k ve soru bazlı sonuçları döndürür.

    hit@k: beklenen kaynak ilk k parçada en az bir kez geçiyorsa 1.
    MRR@k: 1 / (ilk isabet sırası), isabet yoksa 0; sorular üzerinden ortalama.
    """
    rows = []
    for item in testset:
        chunks = retriever.query(item["question"], top_k=top_k)
        rank = first_hit_rank([c["source"] for c in chunks], item["expected_source"])
        rows.append({
            "question": item["question"],
            "expected_source": item["expected_source"],
            "rank": rank,
            "retrieved": [c["source"] for c in chunks],
        })
    n = len(rows)
    hits = sum(r["rank"] is not None for r in rows)
    mrr = sum(1.0 / r["rank"] for r in rows if r["rank"] is not None) / n if n else 0.0
    return {"top_k": top_k, "n": n, "hit_at_k": hits / n if n else 0.0, "mrr": mrr, "per_question": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval kalitesini hit@k ve MRR ile ölçer.")
    parser.add_argument("--testset", required=True, help="Soru / beklenen kaynak JSON dosyası")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--db-path", default="chroma_db")
    parser.add_argument("--output-json", default=None, help="Sonuçları JSON olarak kaydet")
    args = parser.parse_args()

    result = evaluate(Retriever(args.db_path), load_testset(args.testset), args.top_k)
    for r in result["per_question"]:
        mark = f"#{r['rank']}" if r["rank"] else "YOK"
        print(f"[{mark:>3}] {r['question']}  (beklenen: {r['expected_source']})")
    print(f"\nn={result['n']}  hit@{args.top_k}={result['hit_at_k']:.3f}  MRR@{args.top_k}={result['mrr']:.3f}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Sonuçlar kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
