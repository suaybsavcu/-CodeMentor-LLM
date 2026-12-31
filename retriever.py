"""CodeMentor-LLM - Vektör veritabanından ilgili parçaları getirme (retrieval)."""
import argparse
from typing import Any, Optional

from embeddings import open_collection

DEFAULT_TOP_K = 4
DEFAULT_FETCH_FACTOR = 4  # MMR: aday havuzu = top_k * bu çarpan


def mmr_select(distances: list[float], embeddings: Any, top_k: int, lambda_mult: float) -> list[int]:
    """Maximal Marginal Relevance ile aday indekslerinden `top_k` tanesini seçer.

    Her adımda ``lambda * alaka - (1 - lambda) * benzerlik`` skoru en yüksek aday
    seçilir. Alaka, ChromaDB mesafesinin adaylar arasında 0-1'e ölçeklenmiş tersidir
    (en yakın = 1, en uzak = 0); benzerlik, adayın şimdiye kadar seçilenlere en
    yüksek kosinüs benzerliğidir. ``lambda_mult=1`` sadece alakaya bakar (normal
    sıralama), küçüldükçe birbirinin tekrarı olan parçalar (aynı slaytın kopyaları,
    örtüşen chunk'lar) yerine farklı bilgi taşıyan parçalar seçilir.
    """
    import numpy as np  # yalnızca MMR kullanılırken gerekir; normal retrieval numpy'siz çalışır

    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError(f"lambda_mult 0 ile 1 arasında olmalı, verilen: {lambda_mult}")
    n = len(distances)
    if n == 0 or top_k <= 0:
        return []
    emb = np.asarray(embeddings, dtype=float)
    if emb.shape[0] != n:
        raise ValueError(f"{n} mesafe için {emb.shape[0]} embedding verildi")
    d = np.asarray(distances, dtype=float)
    span = d.max() - d.min()
    relevance = 1.0 - (d - d.min()) / span if span > 0 else np.ones(n)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    unit = emb / np.where(norms == 0, 1.0, norms)
    sim = unit @ unit.T

    selected = [int(np.argmax(relevance))]
    while len(selected) < min(top_k, n):
        rest = [i for i in range(n) if i not in selected]
        redundancy = sim[np.ix_(rest, selected)].max(axis=1)
        scores = lambda_mult * relevance[rest] - (1.0 - lambda_mult) * redundancy
        selected.append(rest[int(np.argmax(scores))])
    return selected


def results_to_chunks(results: dict[str, Any]) -> list[dict[str, Any]]:
    """ChromaDB `query` çıktısını (tek soru) düz bir parça listesine çevirir.

    Her parça: {"text", "source", "page", "distance"}. `page` yalnızca PDF
    parçalarında dolu, diğerlerinde None. `distance` koleksiyonun mesafe
    metriğidir (varsayılan L2); küçük değer = soruya daha yakın.
    """
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]
    return [
        {
            "text": doc,
            "source": (meta or {}).get("source", "bilinmiyor"),
            "page": (meta or {}).get("page"),
            "distance": dist,
        }
        for doc, meta, dist in zip(docs, metas, distances)
    ]


def format_source(chunk: dict[str, Any]) -> str:
    """Kaynak etiketini üretir: "ders4.pdf, sayfa 3" ya da sadece dosya adı."""
    page = chunk.get("page")
    return f"{chunk['source']}, sayfa {page}" if page is not None else chunk["source"]


def format_chunks(chunks: list[dict[str, Any]]) -> str:
    """Parçaları LLM'e bağlam olarak verilecek, kaynak etiketli metne çevirir."""
    return "\n\n---\n\n".join(
        f"[Kaynak {i}: {format_source(c)}]\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


class Retriever:
    def __init__(
        self,
        db_path: str = "chroma_db",
        collection=None,
        embedding_model: Optional[str] = None,
        mmr_lambda: Optional[float] = None,
        fetch_factor: int = DEFAULT_FETCH_FACTOR,
    ):
        """`collection` verilirse onu kullanır (testler için); yoksa ChromaDB'ye bağlanır.

        `embedding_model`, koleksiyonun oluşturulduğu modelle aynı olmalıdır
        (bkz. embeddings.py); farklıysa ValueError fırlatılır.

        `mmr_lambda` verilirse (0-1) `query`, `top_k * fetch_factor` aday getirip
        `mmr_select` ile çeşitlendirilmiş `top_k` parça döndürür; None ise normal
        en-yakın-k sıralaması kullanılır.
        """
        if mmr_lambda is not None and not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError(f"mmr_lambda 0 ile 1 arasında olmalı, verilen: {mmr_lambda}")
        if fetch_factor < 1:
            raise ValueError(f"fetch_factor en az 1 olmalı, verilen: {fetch_factor}")
        if collection is None:
            collection = open_collection(db_path, embedding_model)
        self.collection = collection
        self.mmr_lambda = mmr_lambda
        self.fetch_factor = fetch_factor

    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Soruya en yakın `top_k` parçayı kaynaklarıyla döndürür."""
        if not question.strip():
            raise ValueError("Soru boş olamaz")
        if top_k <= 0:
            raise ValueError(f"top_k pozitif olmalı, verilen: {top_k}")
        if self.mmr_lambda is None:
            results = self.collection.query(query_texts=[question], n_results=top_k)
            return results_to_chunks(results)
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k * self.fetch_factor,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        chunks = results_to_chunks(results)
        order = mmr_select([c["distance"] for c in chunks], results["embeddings"][0], top_k, self.mmr_lambda)
        return [chunks[i] for i in order]

    def indexed_sources(self) -> set[str]:
        """Koleksiyondaki tüm parçaların `source` adları (tekrarsız)."""
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return {m["source"] for m in metas if m and m.get("source")}

    def format_context(self, question: str, top_k: int = DEFAULT_TOP_K) -> str:
        return format_chunks(self.query(question, top_k))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ders materyallerinde soruya en yakın parçaları getirir.")
    parser.add_argument("question", help="Aranacak soru")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Getirilecek parça sayısı")
    parser.add_argument("--db-path", default="chroma_db", help="ChromaDB klasörü")
    parser.add_argument("--embedding-model", default=None, help="ingest.py'de kullanılan model")
    parser.add_argument("--mmr", type=float, default=None, metavar="LAMBDA",
                        help="MMR ile tekrar eden parçaları azalt (0-1; 1 = sadece alaka, ör. 0.5)")
    args = parser.parse_args()

    retriever = Retriever(args.db_path, embedding_model=args.embedding_model, mmr_lambda=args.mmr)
    print(retriever.format_context(args.question, args.top_k))


if __name__ == "__main__":
    main()
