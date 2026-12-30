"""CodeMentor-LLM - Vektör veritabanından ilgili parçaları getirme (retrieval)."""
import argparse
from typing import Any, Optional

from embeddings import open_collection

DEFAULT_TOP_K = 4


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
    ):
        """`collection` verilirse onu kullanır (testler için); yoksa ChromaDB'ye bağlanır.

        `embedding_model`, koleksiyonun oluşturulduğu modelle aynı olmalıdır
        (bkz. embeddings.py); farklıysa ValueError fırlatılır.
        """
        if collection is None:
            collection = open_collection(db_path, embedding_model)
        self.collection = collection

    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Soruya en yakın `top_k` parçayı kaynaklarıyla döndürür."""
        if not question.strip():
            raise ValueError("Soru boş olamaz")
        if top_k <= 0:
            raise ValueError(f"top_k pozitif olmalı, verilen: {top_k}")
        results = self.collection.query(query_texts=[question], n_results=top_k)
        return results_to_chunks(results)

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
    args = parser.parse_args()

    retriever = Retriever(args.db_path, embedding_model=args.embedding_model)
    print(retriever.format_context(args.question, args.top_k))


if __name__ == "__main__":
    main()
