# CodeMentor-LLM 🤖📚

Öğrencilere özel, kendi ders notların/kod örneklerin üzerinde çalışan bir **RAG (Retrieval-Augmented Generation) tabanlı kodlama mentoru**. Rocex Technology'nin Instagram için ürettiğin Python eğitim içeriklerini ve öğrenci sitendeki materyalleri "besleyerek" kişiselleştirilmiş bir öğretim asistanına dönüştürebilirsin.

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
| LLM | Anthropic API (Claude) veya Ollama (yerel) |
| Backend | FastAPI |
| Frontend | Streamlit / basit chat arayüzü |
| Doküman işleme | PyPDF2, python-docx |

## 📁 Proje Yapısı
```
codementor-llm/
├── data/
│   └── course_materials/      # PDF, .md, .py ders içerikleri
├── src/
│   ├── ingest.py               # dökümanları parçalayıp vektör DB'ye ekler
│   ├── retriever.py
│   ├── llm_chain.py
│   └── app.py                  # Streamlit chat arayüzü
├── requirements.txt
└── README.md
```

## 🚀 Kurulum
```bash
git clone https://github.com/<kullanici-adi>/codementor-llm.git
cd codementor-llm
pip install -r requirements.txt

# Ders materyallerini vektör veritabanına yükle
python src/ingest.py --source data/course_materials/

# Uygulamayı başlat
streamlit run src/app.py
```

## 💡 Örnek Senaryo
> **Öğrenci:** "Python'da liste comprehension nasıl çalışır?"
> **CodeMentor:** *(senin ders notlarından alıntı yaparak)* "Ders 4'teki örneğe göre..." + kod örneği + kaynak: `ders4_listeler.pdf, sayfa 3`

## 📊 Değerlendirme
- Retrieval doğruluğu (manuel test seti ile top-3 accuracy)
- Cevapların kaynağa sadakati (faithfulness) — halüsinasyon oranı ölçümü

## 🗺 Yol Haritası
- [ ] Türkçe embedding modeli ile karşılaştırma
- [ ] Kod çalıştırma sandbox'ı entegrasyonu (öğrenci kodunu test edebilsin)
- [ ] Öğrenci ilerleme takibi / zayıf konu tespiti

## 📄 Lisans
MIT
