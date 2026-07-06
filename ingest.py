"""CodeMentor-LLM - Ders materyallerini vektör veritabanına yükleme."""
import argparse
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

CHUNK_SIZE = 500       # karakter
CHUNK_OVERLAP = 50
COLLECTION_NAME = "course_materials"


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_text_like(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    return read_text_like(path)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def ingest(source_dir: str, db_path: str = "chroma_db"):
    source = Path(source_dir)
    supported = [".pdf", ".md", ".txt", ".py"]

    client = chromadb.PersistentClient(path=db_path)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=embed_fn
    )

    doc_id = 0
    files = [f for f in source.rglob("*") if f.suffix.lower() in supported]
    print(f"{len(files)} dosya bulundu.")

    for f in files:
        try:
            text = load_document(f)
        except Exception as e:
            print(f"  Atlandı ({f.name}): {e}")
            continue

        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            collection.add(
                ids=[f"{f.stem}_{doc_id}"],
                documents=[chunk],
                metadatas=[{"source": f.name, "chunk_index": i}],
            )
            doc_id += 1

        print(f"  Eklendi: {f.name} ({len(chunks)} parça)")

    print(f"Tamamlandı. Toplam {doc_id} parça vektör veritabanına eklendi -> {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True, help="Ders materyallerinin bulunduğu klasör")
    parser.add_argument("--db-path", type=str, default="chroma_db")
    args = parser.parse_args()
    ingest(args.source, args.db_path)
