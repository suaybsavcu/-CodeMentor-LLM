# CodeMentor-LLM 🤖📚

Ders notları ve kod örnekleri üzerinde çalışan bir **RAG (Retrieval-Augmented Generation) tabanlı kodlama mentoru**.

> **Durum:** Erken aşama. Doküman yükleme (`ingest.py`), arama (`retriever.py`), retrieval değerlendirmesi (`eval_retrieval.py`), kaynak gösteren cevap üretimi (`llm_chain.py`, Anthropic API) ve Streamlit chat arayüzü (`app.py`) çalışıyor.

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
| LLM | Anthropic API (Claude) ya da yerel Ollama (Llama / Mistral / Qwen, `--backend ollama`); `complete(system, prompt)` arayüzüyle başka arka uç eklenebilir |
| Doküman işleme | pypdf |

## 📁 Proje Yapısı
```
├── embeddings.py    # embedding modeli seçimi + koleksiyonu açma (model uyuşmazlığı kontrolü)
├── ingest.py        # PDF/.md/.txt/.py dosyalarını parçalayıp ChromaDB'ye ekler
├── retriever.py     # soruya en yakın parçaları kaynaklarıyla getirir
├── eval_retrieval.py # test setinde hit@k (k=1..top_k eğrisi) ve MRR ölçümü
├── compare_retrieval.py # birden fazla eval JSON'unu MRR'ye göre sıralı tabloda karşılaştırır
├── llm_chain.py     # retrieval + LLM (Anthropic ya da Ollama): [Kaynak N] atıflı cevap
├── eval_answers.py  # test setinde cevapların atıf oranları (citation / invalid / grounded)
├── app.py           # Streamlit chat arayüzü (llm_chain akışını kullanır)
├── tests/           # pytest birim testleri (parçalama, id üretimi, retrieval)
└── requirements.txt
```

## 🚀 Kurulum
```bash
pip install -r requirements.txt

# Ders materyallerini vektör veritabanına yükle
python ingest.py --source data/course_materials/

# Klasörden silinen dosyaların eski parçalarını da veritabanından kaldır
python ingest.py --source data/course_materials/ --prune

# Soruya en yakın parçaları getir (kaynaklarıyla)
python retriever.py "Python'da liste comprehension nedir?" --top-k 4

# Retrieval değerlendirmesi (soru + beklenen kaynak dosyası içeren JSON test seti)
python eval_retrieval.py --testset data/retrieval_testset.json --top-k 3
# küçük test setinde skorların ne kadar oynak olduğunu gör: hit@k ve MRR için %95 bootstrap aralığı
python eval_retrieval.py --testset data/retrieval_testset.json --top-k 3 --bootstrap 1000

# Farklı bir embedding modeliyle ayrı bir veritabanına yükleyip karşılaştır
python ingest.py --source data/course_materials/ --db-path chroma_e5 --embedding-model intfloat/multilingual-e5-small
python eval_retrieval.py --testset data/retrieval_testset.json --db-path chroma_e5 --embedding-model intfloat/multilingual-e5-small --output-json e5.json

# Parça boyutunu değiştirip retrieval'a etkisini ölç (varsayılan: 500 karakter, 50 örtüşme)
python ingest.py --source data/course_materials/ --db-path chroma_c300 --chunk-size 300 --chunk-overlap 30
python eval_retrieval.py --testset data/retrieval_testset.json --db-path chroma_c300 --output-json c300.json

# Varsayılan ayarı da kaydedip tüm çalıştırmaları tek tabloda karşılaştır (MRR'ye göre sıralı)
python eval_retrieval.py --testset data/retrieval_testset.json --output-json minilm.json
python compare_retrieval.py minilm.json e5.json c300.json

# MMR ile çeşitlendirilmiş retrieval: tekrar eden parçalar yerine farklı bilgi taşıyanları seç
python eval_retrieval.py --testset data/retrieval_testset.json --mmr 0.5 --output-json mmr05.json
python retriever.py "for ve while farkı nedir?" --top-k 4 --mmr 0.5

# Kaynak gösteren cevap (anahtar sadece ortam değişkeninden okunur)
export ANTHROPIC_API_KEY=...
python llm_chain.py "Python'da liste comprehension nedir?" --top-k 4 --max-distance 1.0

# API anahtarı olmadan yerel açık kaynak modelle (Ollama: `ollama pull llama3.1:8b` ve `ollama serve`)
python llm_chain.py "Python'da liste comprehension nedir?" --backend ollama --model llama3.1:8b
python eval_answers.py --testset data/retrieval_testset.json --backend ollama --output-json answers_llama.json

# Test setindeki her soruyu cevaplatıp atıf oranlarını ölç (her soru bir API çağrısı)
python eval_answers.py --testset data/retrieval_testset.json --top-k 4 --output-json answers.json

# API çağırmadan LLM'e gidecek prompt'u görmek için
python llm_chain.py "liste comprehension" --show-prompt

# Streamlit chat arayüzü (top-k, max distance ve model kenar çubuğundan seçilir)
streamlit run app.py

# Birim testleri
pip install pytest
pytest -q
```

> `ingest.py` parçaları en fazla `--chunk-size` karakter uzunluğunda, `--chunk-overlap` karakter örtüşmeyle üretir; parça sonu mümkünse parçanın ikinci yarısındaki son paragraf / satır sonuna, yoksa son boşluğa çekilir, böylece kelimeler ve kod satırları ortadan bölünmez (uygun ayırıcı yoksa tam sınırda kesilir); geçersiz değerler (ör. örtüşme ≥ parça boyutu) veritabanı açılmadan reddedilir. Farklı parça boyutlarını karşılaştırmak için her ayarı ayrı bir `--db-path` klasörüne yükleyin.
>
> `ingest.py` tekrar çalıştırıldığında parçalar dosya yoluna göre `upsert` edilir; aynı dosya iki kez yüklenmez, değişen içerik güncellenir ve dosya kısaldıysa eski fazladan parçalar silinir. Kaynak klasörden silinen dosyaların parçaları varsayılan olarak veritabanında kalır; `--prune` verilirse bunlar da kaldırılır (aynı `--db-path`'e farklı klasörler yüklüyorsanız `--prune` kullanmayın, diğer klasörlerin parçaları da silinir).
>
> `--mmr LAMBDA` (retriever.py, eval_retrieval.py, llm_chain.py) Maximal Marginal Relevance kullanır: `top_k × 4` aday getirilir ve her adımda `LAMBDA × alaka − (1 − LAMBDA) × seçilenlere en yüksek kosinüs benzerliği` skoru en yüksek parça seçilir (alaka = adaylar arasında 0-1'e ölçeklenmiş mesafe). `1` normal sıralamayla aynıdır; küçüldükçe aynı slaytın kopyaları ya da örtüşen chunk'lar yerine farklı parçalar bağlama girer. Etkisi `eval_retrieval.py --mmr ... --output-json` ve `compare_retrieval.py` ile ölçülebilir (JSON'da `mmr_lambda`).

> `llm_chain.py`, `--max-distance` verildiğinde sorudan uzak parçaları eler; hiç uygun parça kalmazsa LLM'i çağırmadan "materyallerde bulamadım" cevabı döner. Model `--model` ya da `CODEMENTOR_MODEL` ile seçilir. `--backend ollama` verilirse cevap yerel Ollama sunucusundan (`OLLAMA_HOST`, varsayılan `http://localhost:11434`) alınır; varsayılan model `llama3.1:8b`, sıcaklık 0 (aynı soruya aynı cevap, `eval_answers.py` sonuçları tekrarlanabilir). Böylece Claude ile açık kaynak bir modelin atıf oranları aynı test setinde karşılaştırılabilir.
>
> `llm_chain.py`, cevaptaki `[Kaynak N]` atıflarını bağlamdaki parça sayısına göre kontrol eder (`check_citations`): hiç atıf yoksa ya da bağlamda olmayan bir kaynak numarası uydurulmuşsa uyarı yazdırır.
>
> Embedding modeli `--embedding-model` > `CODEMENTOR_EMBED_MODEL` > `all-MiniLM-L6-v2` sırasıyla seçilir ve koleksiyon oluşturulurken metadata'ya yazılır. Veritabanı başka bir modelle sorgulanmaya çalışılırsa (vektörler karşılaştırılamaz) açıklayıcı bir hata verilir; her model için ayrı `--db-path` kullanın. `eval_retrieval.py --output-json` çıktısı kullanılan modeli de içerir.
>
> PDF'ler sayfa sayfa parçalanır (parçalar sayfa sınırını aşmaz) ve sayfa numarası metadata'ya yazılır; `retriever.py` kaynağı `ders4_listeler.pdf, sayfa 3` biçiminde gösterir.

## 💡 Örnek Senaryo
> **Öğrenci:** "Python'da liste comprehension nasıl çalışır?"
> **CodeMentor:** *(ders notlarından alıntı yaparak)* "Ders 4'teki örneğe göre..." + kod örneği + kaynak: `ders4_listeler.pdf, sayfa 3`

## 📊 Değerlendirme
- Retrieval doğruluğu: `eval_retrieval.py` manuel test setinde hit@k ve MRR hesaplar. Test seti biçimi: `[{"question": "...", "expected_source": "ders4_listeler.pdf", "expected_page": 3}]` (`expected_source` = yüklenen dosyanın adı; `expected_page` isteğe bağlı, verilirse PDF'te sayfa düzeyinde isabet aranır). Tek çalıştırmada k = 1..`--top-k` için hit@k eğrisini de yazdırır (JSON'da `hit_curve`); böylece `--top-k` seçimi için ayrı ayrı çalıştırmaya gerek kalmaz. Ayrıca isabet eden parçaların mesafe özetini (min / medyan / max) yazdırır; `llm_chain.py --max-distance` eşiğini seçerken referans olarak kullanılır. Hata analizi için sonuçları beklenen kaynağa göre de gruplar (kaynak başına hit@k ve MRR, en zayıf kaynak önce; JSON'da `per_source`): düşük skorlu bir doküman, parçalama ya da metin çıkarma sorununa işaret edebilir. Test setinde beklenen ama veritabanında hiç parçası olmayan kaynaklar (dosya adında yazım hatası ya da yüklenmemiş doküman) metriklerden önce uyarı olarak yazdırılır (JSON'da `unknown_sources`); bu sorular her zaman isabetsiz sayılır. Bağlam çeşitliliği de raporlanır: soru başına getirilen parçalardaki farklı dosya/sayfa oranı (`distinct_ratio`) ve ortalaması (JSON'da `mean_distinct_ratio`); `--mmr` ile bu oranın artması ve hit@k'nın düşmemesi beklenir. `--bootstrap N` soruları N kez yerine koyarak yeniden örnekler ve hit@k ile MRR@k için %95 güven aralığı (yüzdelik yöntemi) yazdırır (JSON'da `bootstrap`); iki modelin aralıkları büyük ölçüde örtüşüyorsa aradaki fark test seti küçüklüğünden kaynaklanan gürültü olabilir. `compare_retrieval.py` birden fazla `--output-json` dosyasını (model, n, MRR, çeşitlilik, hit@1..k) tek tabloda gösterir; dosyalar farklı soru sayılarıyla üretildiyse uyarır
- Cevapların kaynağa sadakati (faithfulness) — ilk adım: `check_citations` ile atıfsız ve geçersiz atıflı cevapların tespiti. `eval_answers.py` bunu retrieval test setinde toplu ölçer: `citation_rate` (en az bir geçerli atıf), `invalid_citation_rate` (bağlamda olmayan numaraya atıf) ve `grounded_rate` (cevabın `expected_source` dosyasına atıf yapması). Hatanın nerede olduğunu ayırmak için `context_hit_rate` (beklenen kaynak LLM'e verilen bağlamda mı) ve `grounded_given_context_rate` (bağlamdayken atıf yapılmış mı) da raporlanır: ilki düşükse sorun retrieval'da, ilki yüksek ikincisi düşükse cevap üretiminde. LLM'in çağrıldığı sorularda cevap süresi de ölçülür (`latency`: mean / median / p95 saniye, soru başına `latency_s`); böylece Claude ile yerel Ollama modeli atıf kalitesinin yanında hızda da karşılaştırılabilir. Bu metrikler atıfları kontrol eder, cümlelerin kaynakla anlamca örtüşmesini ölçmez; tam halüsinasyon oranı ölçümü yol haritasında

## 🗺 Yol Haritası
- [x] LLM bağlantısı (`llm_chain.py`)
- [x] Streamlit chat arayüzü (`app.py`)
- [ ] Türkçe embedding modeli ile karşılaştırma (altyapı hazır: `--embedding-model`; gerçek test setinde sonuç bekleniyor)
- [ ] Kod çalıştırma sandbox'ı entegrasyonu (öğrenci kodunu test edebilsin)
- [ ] Öğrenci ilerleme takibi / zayıf konu tespiti

## 📄 Lisans
MIT
