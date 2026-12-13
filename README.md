# CodeMentor-LLM 🤖📚

Ders notları ve kod örnekleri üzerinde çalışan bir **RAG (Retrieval-Augmented Generation) tabanlı kodlama mentoru**.

> **Durum:** Erken aşama. Doküman yükleme (`ingest.py`), arama (`retriever.py`) ve retrieval değerlendirmesi (`eval_retrieval.py`) çalışıyor. LLM bağlantısı ve chat arayüzü yol haritasında.

## 🎯 Amaç
Öğrencilerin kendi ders materyallerine dayalı, halüsinasyonu azaltılmış, kaynak gösteren bir AI öğretmen yardımcısı.

## 🧠 Mimari
```
Kullanıcı Sorusu
      │
      ▼
Embedding Modeli (bge-small / all-MiniLM)
      │
      ▼
Vektör Veritabanı (ChromaDB) ─── Ders notları, kod örnekleri, PDF'ler
      │
      ▼
En alakalı 3-5 parça getirilir (retrieval)
      │
      ▼
LLM (Claude API veya açık kaynak Llama/Mistral) + bağlam → Cevap + kaynak referansı
```

## 🛠 Teknoloji Yığını
| Katman | Araç |
|---|---|
| Embedding | sentence-transformers |
| Vektör DB | ChromaDB |
| LLM (planlanan) | Anthropic API (Claude) veya Ollama (yerel) |
| Doküman işleme | pypdf |

## 📁 Proje Yapısı
```
├── ingest.py        # PDF/.md/.txt/.py dosyalarını parçalayıp ChromaDB'ye ekler
├── retriever.py     # soruya en yakın parçaları kaynaklarıyla getirir
├── eval_retrieval.py # test setinde hit@k ve MRR ölçümü
├── tests/           # pytest birim testleri (parçalama, id üretimi, retrieval)
└── requirements.txt
```

## 🚀 Kurulum
```bash
pip install -r requirements.txt

# Ders materyallerini vektör veritabanına yükle
python ingest.py --source data/course_materials/

# Soruya en yakın parçaları getir (kaynaklarıyla)
python retriever.py "Python'da liste comprehension nedir?" --top-k 4

# Retrieval değerlendirmesi (soru + beklenen kaynak dosyası içeren JSON test seti)
python eval_retrieval.py --testset data/retrieval_testset.json --top-k 3

# Birim testleri
pip install pytest
pytest -q
```

> `ingest.py` tekrar çalıştırıldığında parçalar dosya yoluna göre `upsert` edilir; aynı dosya iki kez yüklenmez, değişen içerik güncellenir ve dosya kısaldıysa eski fazladan parçalar silinir.
>
> PDF'ler sayfa sayfa parçalanır (parçalar sayfa sınırını aşmaz) ve sayfa numarası metadata'ya yazılır; `retriever.py` kaynağı `ders4_listeler.pdf, sayfa 3` biçiminde gösterir.

## 💡 Örnek Senaryo
> **Öğrenci:** "Python'da liste comprehension nasıl çalışır?"
> **CodeMentor:** *(ders notlarından alıntı yaparak)* "Ders 4'teki örneğe göre..." + kod örneği + kaynak: `ders4_listeler.pdf, sayfa 3`

## 📊 Değerlendirme
- Retrieval doğruluğu: `eval_retrieval.py` manuel test setinde hit@k ve MRR hesaplar. Test seti biçimi: `[{"question": "...", "expected_source": "ders4_listeler.pdf"}]` (`expected_source` = yüklenen dosyanın adı)
- Cevapların kaynağa sadakati (faithfulness) — halüsinasyon oranı ölçümü

## 🗺 Yol Haritası
- [ ] LLM bağlantısı (`llm_chain.py`)
- [ ] Streamlit chat arayüzü
- [ ] Türkçe embedding modeli ile karşılaştırma
- [ ] Kod çalıştırma sandbox'ı entegrasyonu (öğrenci kodunu test edebilsin)
- [ ] Öğrenci ilerleme takibi / zayıf konu tespiti

## 📄 Lisans
MIT
