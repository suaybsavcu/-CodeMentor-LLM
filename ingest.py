"""CodeMentor-LLM - Ders materyallerini vektör veritabanına yükleme."""
import argparse
from pathlib import Path

CHUNK_SIZE = 500       # karakter
CHUNK_OVERLAP = 50
COLLECTION_NAME = "course_materials"
SUPPORTED_SUFFIXES = (".pdf", ".md", ".txt", ".py")


def read_pdf(path: Path) -> str:
    """PDF dosyasındaki tüm sayfaların metnini birleştirir."""
    from pypdf import PdfReader  # ağır bağımlılık: sadece gerektiğinde yükle

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_text_like(path: Path) -> str:
    """.md/.txt/.py gibi düz metin dosyalarını okur."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    """Dosya uzantısına göre uygun okuyucuyu seçer."""
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    return read_text_like(path)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Metni `overlap` karakter örtüşen, en fazla `chunk_size` uzunluğunda parçalara böler.

    Boş/sadece boşluk içeren parçalar atılır.

    Raises:
        ValueError: chunk_size <= 0 ya da overlap, [0, chunk_size) aralığında değilse
            (aksi halde döngü ilerlemez ve sonsuza kadar çalışır).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size pozitif olmalı, verilen: {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap 0 <= overlap < chunk_size olmalı, verilen: {overlap}")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def make_chunk_id(path: Path, source_root: Path, chunk_index: int) -> str:
    """Dosyanın kaynak klasöre göre yolundan deterministik bir parça id'si üretir.

    Aynı dosya tekrar yüklendiğinde aynı id'ler oluşur, böylece `upsert` kopya
    oluşturmadan günceller. Farklı klasörlerdeki aynı isimli dosyalar çakışmaz.
    """
    rel = path.relative_to(source_root).as_posix()
    return f"{rel}::{chunk_index}"


def ingest(source_dir: str, db_path: str = "chroma_db") -> int:
    """Klasördeki desteklenen dosyaları parçalayıp ChromaDB'ye yükler.

    Returns:
        Yüklenen toplam parça sayısı.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Kaynak klasör bulunamadı: {source}")

    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=db_path)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=embed_fn
    )

    total_chunks = 0
    files = sorted(
        f for f in source.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
    )
    print(f"{len(files)} dosya bulundu.")

    for f in files:
        try:
            text = load_document(f)
        except Exception as e:
            print(f"  Atlandı ({f.name}): {e}")
            continue

        chunks = chunk_text(text)
        if not chunks:
            print(f"  Atlandı ({f.name}): metin çıkarılamadı")
            continue

        collection.upsert(
            ids=[make_chunk_id(f, source, i) for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": f.name, "chunk_index": i} for i in range(len(chunks))],
        )
        total_chunks += len(chunks)

        print(f"  Eklendi: {f.name} ({len(chunks)} parça)")

    print(f"Tamamlandı. Toplam {total_chunks} parça vektör veritabanına yazıldı -> {db_path}")
    return total_chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True, help="Ders materyallerinin bulunduğu klasör")
    parser.add_argument("--db-path", type=str, default="chroma_db")
    args = parser.parse_args()
    ingest(args.source, args.db_path)
