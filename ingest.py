"""CodeMentor-LLM - Ders materyallerini vektör veritabanına yükleme."""
import argparse
from pathlib import Path
from typing import Any, Optional

from embeddings import open_collection

CHUNK_SIZE = 500       # karakter
CHUNK_OVERLAP = 50
UPSERT_BATCH = 1000    # ChromaDB tek çağrıda sınırlı sayıda (yaklaşık 5400) kayıt kabul eder
SUPPORTED_SUFFIXES = (".pdf", ".md", ".txt", ".py")


def read_pdf_pages(path: Path) -> list[str]:
    """PDF dosyasındaki her sayfanın metnini ayrı ayrı döndürür."""
    from pypdf import PdfReader  # ağır bağımlılık: sadece gerektiğinde yükle

    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def read_pdf(path: Path) -> str:
    """PDF dosyasındaki tüm sayfaların metnini birleştirir."""
    return "\n".join(read_pdf_pages(path))


def read_text_like(path: Path) -> str:
    """.md/.txt/.py gibi düz metin dosyalarını okur."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    """Dosya uzantısına göre uygun okuyucuyu seçer."""
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    return read_text_like(path)


def load_pages(path: Path) -> list[tuple[Optional[int], str]]:
    """Dosyayı (sayfa_no, metin) çiftleri olarak okur.

    PDF'lerde sayfa numarası 1'den başlar; düz metin dosyaları tek parça
    olarak ve sayfa numarası `None` ile döner.
    """
    if path.suffix.lower() == ".pdf":
        return [(i, text) for i, text in enumerate(read_pdf_pages(path), 1)]
    return [(None, read_text_like(path))]


def _find_break(text: str, lo: int, hi: int) -> int:
    """`text[lo:hi]` içinde parçayı bitirmek için en iyi konumu döndürür (yoksa `hi`).

    Öncelik: son boş satır (paragraf / kod bloğu sonu), son satır sonu, son boşluk.
    Dönen konum ayırıcının hemen sonrasıdır, böylece ayırıcı önceki parçada kalır.
    """
    for sep in ("\n\n", "\n", " ", "\t"):
        idx = text.rfind(sep, lo, hi)
        if idx != -1:
            return idx + len(sep)
    return hi


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Metni `overlap` karakter örtüşen, en fazla `chunk_size` uzunluğunda parçalara böler.

    Parça sonu, mümkünse parçanın ikinci yarısındaki son paragraf / satır sonuna,
    yoksa son boşluğa çekilir; böylece kelimeler ve kod satırları ortadan
    bölünmez (ör. `for x in lis` | `te:`). Uygun ayırıcı yoksa (çok uzun satır)
    tam `chunk_size` karakterde kesilir. Boş/sadece boşluk içeren parçalar atılır.

    Raises:
        ValueError: chunk_size <= 0 ya da overlap, [0, chunk_size) aralığında değilse
            (aksi halde döngü ilerlemez ve sonsuza kadar çalışır).
    """
    validate_chunk_params(chunk_size, overlap)

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # Ayırıcı yalnızca parçanın ikinci yarısında aranır (parçalar çok küçülmesin) ve
            # `end - overlap > start` korunur (döngü her adımda ilerlesin).
            lo = start + max(chunk_size // 2, overlap + 1)
            if lo < end:
                end = _find_break(text, lo, end)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def make_chunk_id(path: Path, source_root: Path, chunk_index: int) -> str:
    """Dosyanın kaynak klasöre göre yolundan deterministik bir parça id'si üretir.

    Aynı dosya tekrar yüklendiğinde aynı id'ler oluşur, böylece `upsert` kopya
    oluşturmadan günceller. Farklı klasörlerdeki aynı isimli dosyalar çakışmaz.
    """
    rel = path.relative_to(source_root).as_posix()
    return f"{rel}::{chunk_index}"


def validate_chunk_params(chunk_size: int, overlap: int) -> None:
    """chunk_size > 0 ve 0 <= overlap < chunk_size değilse ValueError fırlatır.

    Aksi halde `chunk_text` döngüsü ilerlemez ve sonsuza kadar çalışır.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size pozitif olmalı, verilen: {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap 0 <= overlap < chunk_size olmalı, verilen: {overlap}")


def build_records(
    pages: list[tuple[Optional[int], str]],
    path: Path,
    source_root: Path,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Sayfaları parçalayıp ChromaDB'ye yazılacak (ids, documents, metadatas) üretir.

    Parçalar sayfa sınırını aşmaz; böylece her parça tek bir sayfaya atfedilebilir.
    PDF parçalarının metadata'sında `page` alanı bulunur. `path` alanı dosyanın
    kaynak klasöre göre yoludur ve yeniden yüklemede eski parçaları silmek için kullanılır.
    """
    rel = path.relative_to(source_root).as_posix()
    ids, docs, metas = [], [], []
    for page_no, text in pages:
        for chunk in chunk_text(text, chunk_size, overlap):
            meta: dict[str, Any] = {"source": path.name, "path": rel, "chunk_index": len(ids)}
            if page_no is not None:
                meta["page"] = page_no
            ids.append(make_chunk_id(path, source_root, len(ids)))
            docs.append(chunk)
            metas.append(meta)
    return ids, docs, metas


def prune_missing(collection, keep_paths: set[str]) -> int:
    """Kaynak klasörde artık bulunmayan dosyaların parçalarını koleksiyondan siler.

    `keep_paths`, kaynak klasöre göre göreli dosya yollarıdır (metadata `path`).
    `path` alanı olmayan parçalara dokunulmaz.

    Returns:
        Silinen parça sayısı.
    """
    existing = collection.get(include=["metadatas"])
    stale = [
        chunk_id
        for chunk_id, meta in zip(existing["ids"], existing["metadatas"])
        if (meta or {}).get("path") is not None and meta["path"] not in keep_paths
    ]
    if stale:
        collection.delete(ids=stale)
    return len(stale)


def ingest(
    source_dir: str,
    db_path: str = "chroma_db",
    collection=None,
    embedding_model: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    prune: bool = False,
) -> int:
    """Klasördeki desteklenen dosyaları parçalayıp ChromaDB'ye yükler.

    `collection` verilirse onu kullanır (testler için); yoksa ChromaDB'ye
    `embedding_model` ile bağlanır (bkz. embeddings.py). `chunk_size` ve
    `chunk_overlap` (karakter) parçalama ayarlarıdır; geçersizse veritabanı
    açılmadan ValueError fırlatılır. `prune=True` ise kaynak klasörden silinmiş
    dosyaların eski parçaları da koleksiyondan kaldırılır (bkz. `prune_missing`).

    Returns:
        Yüklenen toplam parça sayısı.
    """
    validate_chunk_params(chunk_size, chunk_overlap)
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Kaynak klasör bulunamadı: {source}")

    if collection is None:
        collection = open_collection(db_path, embedding_model)

    total_chunks = 0
    files = sorted(
        f for f in source.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
    )
    print(f"{len(files)} dosya bulundu.")

    for f in files:
        try:
            pages = load_pages(f)
        except Exception as e:
            print(f"  Atlandı ({f.name}): {e}")
            continue

        ids, docs, metas = build_records(pages, f, source, chunk_size, chunk_overlap)
        # Dosya kısaldıysa ya da boşaldıysa eski parçalar kalmasın: önce bu dosyanın parçalarını sil.
        collection.delete(where={"path": f.relative_to(source).as_posix()})
        if not ids:
            print(f"  Atlandı ({f.name}): metin çıkarılamadı")
            continue

        for i in range(0, len(ids), UPSERT_BATCH):
            part = slice(i, i + UPSERT_BATCH)
            collection.upsert(ids=ids[part], documents=docs[part], metadatas=metas[part])
        total_chunks += len(ids)

        print(f"  Eklendi: {f.name} ({len(ids)} parça)")

    if prune:
        removed = prune_missing(collection, {f.relative_to(source).as_posix() for f in files})
        print(f"Silinmiş dosyalara ait {removed} eski parça kaldırıldı.")

    print(f"Tamamlandı. Toplam {total_chunks} parça vektör veritabanına yazıldı -> {db_path}")
    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ders materyallerini parçalayıp ChromaDB'ye yükler.")
    parser.add_argument("--source", type=str, required=True, help="Ders materyallerinin bulunduğu klasör")
    parser.add_argument("--db-path", type=str, default="chroma_db")
    parser.add_argument("--embedding-model", default=None,
                        help="sentence-transformers modeli (varsayılan: $CODEMENTOR_EMBED_MODEL "
                             "ya da all-MiniLM-L6-v2)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help=f"Parça uzunluğu, karakter (varsayılan: {CHUNK_SIZE})")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP,
                        help=f"Ardışık parçaların örtüşmesi, karakter (varsayılan: {CHUNK_OVERLAP})")
    parser.add_argument("--prune", action="store_true",
                        help="Kaynak klasörde artık olmayan dosyaların parçalarını veritabanından sil")
    args = parser.parse_args()
    try:
        validate_chunk_params(args.chunk_size, args.chunk_overlap)
    except ValueError as e:
        parser.error(str(e))
    ingest(args.source, args.db_path, embedding_model=args.embedding_model,
           chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap, prune=args.prune)


if __name__ == "__main__":
    main()
