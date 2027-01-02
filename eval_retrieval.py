"""CodeMentor-LLM - Retrieval değerlendirmesi (hit@k ve MRR).

README'deki "manuel test seti ile top-k accuracy" metriğini ölçer.

Test seti JSON dosyası, her soru için beklenen kaynak dosya adını içerir
(ingest.py metadata'daki `source` alanı = dosya adı):

    [
      {"question": "Liste comprehension nedir?", "expected_source": "ders4_listeler.pdf"},
      {"question": "for döngüsü nasıl yazılır?", "expected_source": "ders3_donguler.md"}
    ]

PDF kaynaklarında isteğe bağlı `expected_page` (1'den başlayan sayfa numarası)
verilirse isabet sayfa düzeyinde aranır: hem dosya hem sayfa eşleşmeli.

    {"question": "Liste comprehension nedir?", "expected_source": "ders4_listeler.pdf", "expected_page": 3}

Kullanım:
    python eval_retrieval.py --testset data/retrieval_testset.json --top-k 3
    python eval_retrieval.py --testset data/retrieval_testset.json --bootstrap 1000   # %95 güven aralığı
"""
import argparse
import json
import statistics
from typing import Any, Optional

from embeddings import resolve_embed_model
from retriever import DEFAULT_TOP_K, Retriever, format_source


def first_hit_rank(sources: list[str], expected: str, pages: Optional[list[Optional[int]]] = None,
                   expected_page: Optional[int] = None) -> Optional[int]:
    """Beklenen kaynağın ilk göründüğü sıra (1'den başlar); hiç yoksa None.

    `expected_page` verilirse parça sayfası da eşleşmeli (`pages`, `sources` ile aynı sırada).
    """
    if expected_page is not None and pages is None:
        raise ValueError("expected_page verildiğinde pages listesi de gerekli")
    for rank, source in enumerate(sources, 1):
        if source != expected:
            continue
        if expected_page is None or pages[rank - 1] == expected_page:
            return rank
    return None


def distance_stats(distances: list[float]) -> Optional[dict[str, float]]:
    """İsabet eden parçaların mesafe özeti (min / medyan / max); liste boşsa None.

    `llm_chain.py --max-distance` için veriye dayalı bir eşik seçmeye yarar: eşik
    isabet mesafelerinin max'ından küçük seçilirse doğru parçalar da elenir.
    """
    if not distances:
        return None
    return {"min": min(distances), "median": statistics.median(distances), "max": max(distances)}


def hit_curve(ranks: list[Optional[int]], top_k: int) -> dict[int, float]:
    """Tek retrieval çalıştırmasından k = 1..top_k için hit@k oranları.

    İlk isabet sırası r olan bir soru, k >= r olan her k için isabettir. Böylece
    `--top-k` değerini seçmek için ayrı ayrı çalıştırmaya gerek kalmaz.
    """
    if top_k <= 0:
        raise ValueError(f"top_k pozitif olmalı, verilen: {top_k}")
    n = len(ranks)
    if n == 0:
        return {k: 0.0 for k in range(1, top_k + 1)}
    return {k: sum(r is not None and r <= k for r in ranks) / n for k in range(1, top_k + 1)}


def per_source_breakdown(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Beklenen kaynağa göre gruplanmış hit@k ve MRR (hata analizi için).

    Hangi dokümanın retrieval'da zayıf kaldığını gösterir: örneğin bir PDF'in
    hit oranı düşükse parçalama ya da metin çıkarma sorunlu olabilir.
    Dönüş: {kaynak: {"n", "hits", "hit_at_k", "mrr"}}, hit_at_k'ya göre artan sırada.
    """
    groups: dict[str, list[Optional[int]]] = {}
    for r in rows:
        groups.setdefault(r["expected_source"], []).append(r["rank"])
    out = {}
    for source, ranks in groups.items():
        n = len(ranks)
        hits = sum(rank is not None for rank in ranks)
        out[source] = {"n": n, "hits": hits, "hit_at_k": hits / n,
                       "mrr": sum(1.0 / rank for rank in ranks if rank is not None) / n}
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["hit_at_k"], kv[1]["mrr"], kv[0])))


def unknown_sources(testset: list[dict[str, Any]], indexed: set[str]) -> list[str]:
    """Test setinde beklenen ama veritabanında hiç parçası olmayan kaynaklar (sıralı).

    Dosya adındaki bir yazım hatası ya da yüklenmemiş bir doküman, o sorularda
    retrieval'ı sessizce 0 gösterir; bu liste metrikleri okumadan önce bunu yakalar.
    """
    return sorted({item["expected_source"] for item in testset} - set(indexed))


def distinct_ratio(retrieved: list[str]) -> Optional[float]:
    """Getirilen parçalar içinde farklı konumların (dosya + sayfa) oranı; liste boşsa None.

    1.0: her parça farklı bir dosya/sayfadan; düşük değer bağlamın aynı sayfanın
    tekrarlarıyla dolduğunu gösterir. `--mmr` etkisini hit@k'nın yanında ölçmeye yarar.
    """
    if not retrieved:
        return None
    return len(set(retrieved)) / len(retrieved)


def bootstrap_ci(ranks: list[Optional[int]], n_resamples: int = 1000, confidence: float = 0.95,
                 seed: int = 0) -> Optional[dict[str, dict[str, float]]]:
    """hit@k ve MRR@k için soru bazlı bootstrap güven aralığı (yüzdelik yöntemi).

    Sorular yerine koyarak `n_resamples` kez yeniden örneklenir ve her örnekte metrikler
    yeniden hesaplanır. 20-30 soruluk küçük bir test setinde iki embedding modeli
    arasındaki 0.05'lik MRR farkının gürültü olup olmadığını gösterir. Liste boşsa None.
    Dönüş: {"hit_at_k": {"low", "high"}, "mrr": {"low", "high"}}.
    """
    if n_resamples <= 0:
        raise ValueError(f"n_resamples pozitif olmalı, verilen: {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence (0, 1) aralığında olmalı, verilen: {confidence}")
    if not ranks:
        return None
    import random

    rng = random.Random(seed)
    n = len(ranks)
    hit_samples, mrr_samples = [], []
    for _ in range(n_resamples):
        sample = [ranks[rng.randrange(n)] for _ in range(n)]
        hit_samples.append(sum(r is not None for r in sample) / n)
        mrr_samples.append(sum(1.0 / r for r in sample if r is not None) / n)

    def interval(values: list[float]) -> dict[str, float]:
        values = sorted(values)
        alpha = (1.0 - confidence) / 2.0
        lo = values[int(alpha * (len(values) - 1))]
        hi = values[int(round((1.0 - alpha) * (len(values) - 1)))]
        return {"low": lo, "high": hi}

    return {"hit_at_k": interval(hit_samples), "mrr": interval(mrr_samples)}


def load_testset(path: str) -> list[dict[str, Any]]:
    """Test setini okur; her örnekte `question` ile `expected_source` olduğunu ve
    `expected_page` varsa pozitif bir tam sayı olduğunu doğrular."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Test seti boş olmayan bir liste olmalı")
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not item.get("question") or not item.get("expected_source"):
            raise ValueError(f"{i}. örnekte 'question' ve 'expected_source' zorunlu")
        page = item.get("expected_page")
        if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
            raise ValueError(f"{i}. örnekte 'expected_page' pozitif tam sayı olmalı, verilen: {page!r}")
    return data


def evaluate(retriever: Retriever, testset: list[dict[str, Any]], top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Her soru için retrieval yapar; hit@k, MRR@k ve soru bazlı sonuçları döndürür.

    hit@k: beklenen kaynak (ve varsa `expected_page`) ilk k parçada en az bir kez geçiyorsa 1.
    MRR@k: 1 / (ilk isabet sırası), isabet yoksa 0; sorular üzerinden ortalama.
    hit_distance_stats: ilk isabet eden parçaların mesafe özeti (bkz. `distance_stats`).
    hit_curve: k = 1..top_k için hit@k (bkz. `hit_curve`).
    per_source: beklenen kaynağa göre hit@k ve MRR (bkz. `per_source_breakdown`).
    mean_distinct_ratio: sorular üzerinden ortalama `distinct_ratio` (bağlam çeşitliliği).
    """
    rows = []
    for item in testset:
        chunks = retriever.query(item["question"], top_k=top_k)
        expected_page = item.get("expected_page")
        rank = first_hit_rank([c["source"] for c in chunks], item["expected_source"],
                              pages=[c.get("page") for c in chunks], expected_page=expected_page)
        rows.append({
            "question": item["question"],
            "expected_source": item["expected_source"],
            "expected_page": expected_page,
            "rank": rank,
            "hit_distance": chunks[rank - 1].get("distance") if rank else None,
            "retrieved": [format_source(c) for c in chunks],
        })
        rows[-1]["distinct_ratio"] = distinct_ratio(rows[-1]["retrieved"])
    n = len(rows)
    hits = sum(r["rank"] is not None for r in rows)
    mrr = sum(1.0 / r["rank"] for r in rows if r["rank"] is not None) / n if n else 0.0
    hit_distances = [r["hit_distance"] for r in rows if r["hit_distance"] is not None]
    ratios = [r["distinct_ratio"] for r in rows if r["distinct_ratio"] is not None]
    return {"top_k": top_k, "n": n, "hit_at_k": hits / n if n else 0.0, "mrr": mrr,
            "hit_distance_stats": distance_stats(hit_distances),
            "mean_distinct_ratio": statistics.mean(ratios) if ratios else None,
            "hit_curve": hit_curve([r["rank"] for r in rows], top_k),
            "per_source": per_source_breakdown(rows), "per_question": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval kalitesini hit@k ve MRR ile ölçer.")
    parser.add_argument("--testset", required=True, help="Soru / beklenen kaynak JSON dosyası")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--db-path", default="chroma_db")
    parser.add_argument("--embedding-model", default=None,
                        help="ingest.py'de kullanılan model (modelleri karşılaştırmak için)")
    parser.add_argument("--mmr", type=float, default=None, metavar="LAMBDA",
                        help="MMR ile çeşitlendirilmiş retrieval'ı ölç (0-1); verilmezse normal sıralama")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="hit@k ve MRR için N yeniden örneklemeyle %%95 güven aralığı (0 = kapalı)")
    parser.add_argument("--output-json", default=None, help="Sonuçları JSON olarak kaydet")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error(f"--bootstrap negatif olamaz, verilen: {args.bootstrap}")
    if args.top_k <= 0:
        parser.error(f"--top-k pozitif olmalı, verilen: {args.top_k}")
    if args.mmr is not None and not 0.0 <= args.mmr <= 1.0:
        parser.error(f"--mmr 0 ile 1 arasında olmalı, verilen: {args.mmr}")

    model_name = resolve_embed_model(args.embedding_model)
    retriever = Retriever(args.db_path, embedding_model=model_name, mmr_lambda=args.mmr)
    testset = load_testset(args.testset)
    result = evaluate(retriever, testset, args.top_k)
    result["embedding_model"] = model_name
    result["mmr_lambda"] = args.mmr
    result["unknown_sources"] = unknown_sources(testset, retriever.indexed_sources())
    print(f"embedding modeli: {model_name}" + (f"  MMR lambda={args.mmr}" if args.mmr is not None else ""))
    if result["unknown_sources"]:
        print("UYARI: şu beklenen kaynakların veritabanında hiç parçası yok (dosya adı yazımı ya da "
              f"ingest eksik olabilir; bu sorular her zaman YOK sayılır): {', '.join(result['unknown_sources'])}")
    for r in result["per_question"]:
        mark = f"#{r['rank']}" if r["rank"] else "YOK"
        expected = format_source({"source": r["expected_source"], "page": r["expected_page"]})
        print(f"[{mark:>3}] {r['question']}  (beklenen: {expected})")
    print(f"\nn={result['n']}  hit@{args.top_k}={result['hit_at_k']:.3f}  MRR@{args.top_k}={result['mrr']:.3f}")
    if args.bootstrap:
        ci = bootstrap_ci([r["rank"] for r in result["per_question"]], args.bootstrap)
        result["bootstrap"] = None if ci is None else dict(ci, n_resamples=args.bootstrap, confidence=0.95)
        if ci is not None:
            print(f"%95 güven aralığı ({args.bootstrap} bootstrap, soru bazlı): "
                  f"hit@{args.top_k}=[{ci['hit_at_k']['low']:.3f}, {ci['hit_at_k']['high']:.3f}]  "
                  f"MRR@{args.top_k}=[{ci['mrr']['low']:.3f}, {ci['mrr']['high']:.3f}]")
    curve = "  ".join(f"@{k}={v:.3f}" for k, v in result["hit_curve"].items())
    print(f"hit@k eğrisi: {curve}")
    if result["mean_distinct_ratio"] is not None:
        print(f"bağlam çeşitliliği (farklı dosya/sayfa oranı): {result['mean_distinct_ratio']:.3f}")
    print("\nkaynak bazında (en zayıftan güçlüye):")
    for source, s in result["per_source"].items():
        print(f"  {source}: {s['hits']}/{s['n']}  hit@{args.top_k}={s['hit_at_k']:.3f}  MRR={s['mrr']:.3f}")
    stats = result["hit_distance_stats"]
    if stats:
        print(f"isabet mesafeleri: min={stats['min']:.3f}  medyan={stats['median']:.3f}  max={stats['max']:.3f}"
              "  (llm_chain.py --max-distance için referans)")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Sonuçlar kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
