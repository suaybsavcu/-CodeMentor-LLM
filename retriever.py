"""CodeMentor-LLM - Vektör veritabanından ilgili parçaları getirme (retrieval)."""
import chromadb
from chromadb.utils import embedding_functions

COLLECTION_NAME = "course_materials"


class Retriever:
    def __init__(self, db_path: str = "chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=self.embed_fn
        )

    def query(self, question: str, top_k: int = 4):
        results = self.collection.query(query_texts=[question], n_results=top_k)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        return [
            {"text": doc, "source": meta.get("source", "bilinmiyor"), "score": 1 - dist}
            for doc, meta, dist in zip(docs, metas, distances)
        ]

    def format_context(self, question: str, top_k: int = 4) -> str:
        chunks = self.query(question, top_k)
        formatted = []
        for i, c in enumerate(chunks, 1):
            formatted.append(f"[Kaynak {i}: {c['source']}]\n{c['text']}")
        return "\n\n---\n\n".join(formatted)


if __name__ == "__main__":
    retriever = Retriever()
    context = retriever.format_context("Python'da liste comprehension nedir?")
    print(context)
