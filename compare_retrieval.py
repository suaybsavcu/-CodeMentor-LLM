"""CodeMentor-LLM - Birden fazla retrieval değerlendirmesini yan yana karşılaştırma.

`eval_retrieval.py --output-json` ile farklı ayarlarda (embedding modeli, parça
boyutu, ...) üretilen sonuç dosyalarını okur ve tek tabloda gösterir (varsa bağlam çeşitliliği `mean_distinct_ratio` dahil):

    python compare_retrieval.py minilm.json e5.json c300.json

Her satır bir çalıştırmadır; hit@1..hit@K sütunları dosyalardaki `hit_curve`
alanından gelir. Satırlar MRR'ye göre büyükten küçüğe sıralanır. Farklı test
setleriyle (farklı `n`) üretilmiş dosyalar karşılaştırılırsa uyarı verilir,
çünkü sayılar o zaman doğrudan karşılaştırılamaz.
"""
import argparse
import json
import os
from typing import Any


def load_result(path: str) -> dict[str, Any]:
    """`eval_retrieval.py` JSON çıktısını okur ve gerekli alanları doğrular."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: JSON nesnesi bekleniyordu")
    missing = [k for k in ("top_k", "n", "hit_at_k", "mrr") if k not in data]
    if missing:
        raise ValueError(f"{path}: eval_retrieval çıktısı değil, eksik alanlar: {', '.join(missing)}")
    return data


def summarize(label: str, result: dict[str, Any]) -> dict[str, Any]:
    """Tek bir sonucu tablo satırına çevirir. JSON anahtarları metin olduğundan
    `hit_curve` anahtarları int'e çevrilir; eski çıktılarda eğri yoksa boş kalır."""
    curve = {int(k): float(v) for k, v in (result.get("hit_curve") or {}).items()}
    return {
        "label": label,
        "embedding_model": result.get("embedding_model", "?"),
        "n": result["n"],
        "top_k": result["top_k"],
        "hit_at_k": float(result["hit_at_k"]),
        "mrr": float(result["mrr"]),
        "hit_curve": curve,
        "distinct": result.get("mean_distinct_ratio"),
    }


def compare(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Satırları MRR'ye (eşitlikte hit@k'ya) göre sıralar ve uyarıları döndürür."""
    warnings = []
    if len({r["n"] for r in rows}) > 1:
        warnings.append("Uyarı: dosyalar farklı soru sayılarıyla (n) üretilmiş; "
                        "aynı test setiyle çalıştırılmamış olabilirler.")
    ranked = sorted(rows, key=lambda r: (r["mrr"], r["hit_at_k"]), reverse=True)
    return ranked, warnings


def format_table(rows: list[dict[str, Any]]) -> str:
    """Karşılaştırma tablosunu düz metin olarak üretir."""
    max_k = max((max(r["hit_curve"], default=0) for r in rows), default=0)
    headers = ["çalıştırma", "embedding modeli", "n", "MRR", "çeşitlilik"] + [f"hit@{k}" for k in range(1, max_k + 1)]
    table = []
    for r in rows:
        distinct = r.get("distinct")
        cells = [r["label"], r["embedding_model"], str(r["n"]), f"{r['mrr']:.3f}",
                 f"{distinct:.3f}" if distinct is not None else "-"]
        cells += [f"{r['hit_curve'][k]:.3f}" if k in r["hit_curve"] else "-" for k in range(1, max_k + 1)]
        table.append(cells)
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in table]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="eval_retrieval.py JSON sonuçlarını karşılaştırır.")
    parser.add_argument("results", nargs="+", help="eval_retrieval.py --output-json dosyaları")
    args = parser.parse_args()

    rows = [summarize(os.path.splitext(os.path.basename(p))[0], load_result(p)) for p in args.results]
    ranked, warnings = compare(rows)
    print(format_table(ranked))
    for w in warnings:
        print(w)


if __name__ == "__main__":
    main()
