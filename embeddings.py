"""CodeMentor-LLM - Embedding modeli seçimi ve ChromaDB koleksiyonunu açma.

`ingest.py`, `retriever.py`, `eval_retrieval.py`, `llm_chain.py` ve `app.py` aynı
koleksiyonu bu modül üzerinden açar. Embedding modeli şu sırayla seçilir:
    1. açık parametre (`--embedding-model`),
    2. `CODEMENTOR_EMBED_MODEL` ortam değişkeni,
    3. varsayılan `all-MiniLM-L6-v2`.

Koleksiyon oluşturulurken kullanılan model adı koleksiyon metadata'sına yazılır.
Sorgu başka bir modelle yapılmaya çalışılırsa (vektörler karşılaştırılamaz olduğu için)
hata verilir; farklı modelleri karşılaştırmak için her model ayrı bir `--db-path`
klasörüne yüklenmelidir.
"""
import os
from typing import Optional

COLLECTION_NAME = "course_materials"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
ENV_VAR = "CODEMENTOR_EMBED_MODEL"
META_KEY = "embedding_model"


def resolve_embed_model(explicit: Optional[str] = None) -> str:
    """Kullanılacak embedding modelinin adını döndürür (öncelik: parametre > ortam > varsayılan)."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_value = os.environ.get(ENV_VAR, "").strip()
    return env_value or DEFAULT_EMBED_MODEL


def check_embedding_model(stored: Optional[str], requested: str) -> None:
    """Koleksiyondaki model ile istenen model uyuşmuyorsa ValueError fırlatır.

    `stored` None ise koleksiyon bu özellikten önce, varsayılan modelle oluşturulmuştur.
    """
    effective = stored or DEFAULT_EMBED_MODEL
    if effective != requested:
        raise ValueError(
            f"Koleksiyon '{effective}' ile oluşturulmuş, ama '{requested}' istendi. "
            "Embedding'ler farklı modellerde karşılaştırılamaz: aynı modeli kullanın "
            "ya da bu model için ayrı bir --db-path ile ingest.py çalıştırın."
        )


def open_collection(db_path: str, model_name: Optional[str] = None):
    """ChromaDB koleksiyonunu seçilen embedding modeliyle açar (yoksa oluşturur)."""
    import chromadb
    from chromadb.utils import embedding_functions

    model_name = resolve_embed_model(model_name)
    client = chromadb.PersistentClient(path=db_path)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    # Chroma < 0.6 Collection nesneleri, >= 0.6 sadece isimleri döndürür.
    existing = {c if isinstance(c, str) else c.name for c in client.list_collections()}
    if COLLECTION_NAME not in existing:
        return client.create_collection(
            name=COLLECTION_NAME, embedding_function=embed_fn, metadata={META_KEY: model_name}
        )
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embed_fn)
    check_embedding_model((collection.metadata or {}).get(META_KEY), model_name)
    return collection
