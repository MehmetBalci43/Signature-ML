# Changelog (AI Ajanları İçin Bağlam ve Plan Takip Günlüğü)

> **Kullanım kuralı:** Her milestone veya önemli tasarım değişikliği sonunda bu dosya güncellenir.
> Yeni bir AI ajanı projeyi devraldığında **önce bu dosyayı**, sonra `docs/ARCHITECTURE.md` ve `docs/MLOPS_TRACKING.md` dosyalarını okuyarak tam bağlam kazanır.

---

## [0.1.0] — 2026-12-13 — M0 İskelet, Öğrenme Modülleri ve Veri Araştırması

### Bağlayıcı Proje Kararları
* **Ana veri seti:** BHSig260 (100 Bengalce + 160 Hintçe yazar). CEDAR eğitimde kullanılmaz (yalnızca smoke-test + sıfır-atış Latin dış test).
* **Eğitim ortamı:** Google Colab (Google AI Pro — T4/L4). Yerel geliştirme: `venv + pip` (CPU torch).
* **Demo arayüzü:** Streamlit (`src/app.py`), Faz 2'de görsel şüpheli bölge işaretlemeye (`src/explain.py`) hazır.
* **Deney takibi:** Varsayılan TensorBoard + `summary.json` (tradeoff'lar M3 öncesi gözden geçirilebilir).
* **Çift-hat stratejisi:** Modüler `src/` mimarisine ek olarak yazılım bilgisi düşük ekip için tek dosyalı `mvp/signature_mvp.py` eklendi.

### Eklenenler
* **M0 İskelet ve Sözleşmeler:** `configs/base.yaml`, `configs/smoke_test.yaml`, `src/{dataset,preprocess,model,losses,metrics,train,inference,explain,app}.py`, `notebooks/colab_train.ipynb`, `tests/{test_splits_leakage,test_contracts}.py`, `.gitignore`, `pyproject.toml`, `.pre-commit-config.yaml`, `requirements.txt`, `requirements-local.txt`.
* **MVP Hattı:** `mvp/signature_mvp.py` ve `mvp/README.md`.
* **AI Ajan & MLOps Dokümantasyonu:** `docs/ARCHITECTURE.md`, `docs/MLOPS_TRACKING.md`, `docs/CHANGELOG.md`, `docs/DATA_SOURCES.md`.
* **Öğrenme Modülleri (MD + PDF):**
  * `docs/TEKNIK_MIMARI_VE_ML_REHBERI.md` (+ `docs/pdf/TEKNIK_MIMARI_VE_ML_REHBERI.pdf`)
  * `docs/KAVRAM_REHBERI.md` (+ `docs/pdf/KAVRAM_REHBERI.pdf`)
  * `docs/SOZLUK.md` (+ `docs/pdf/SOZLUK.pdf`)
  * `scripts/md_to_pdf.py` (Edge/Chrome headless tabanlı tekrar üretilebilir PDF dönüştürücü)

### Mevcut Milestone Durumu
* [x] **M0 — İskelet, Sözleşmeler & Öğrenme Modülleri**
* [ ] **M1 — Veri İndirme, Doğrulama, Tabakalı Writer Split & Ön İşleme Önbelleği** *(Sonraki adım)*
* [ ] **M2 — Eğitimsiz ResNet18 Baseline & Değerlendirme Protokolü**
* [ ] **M3 — P×K+M Metric Learning Eğitimi (Colab GPU)**
* [ ] **M4 — Referans Merkezi, Shrinkage & Validation Kalibrasyonu**
* [ ] **M5 — BHSig260 -> CEDAR Sıfır-Atış Dış Test & Ablation'lar**
* [ ] **M6 — Fonksiyonel Streamlit Demo & CPU Gecikme Ölçümü**

### Sonraki Ajan İçin Devir Notu (M1 Başlangıcı)
1. `docs/DATA_SOURCES.md` içindeki doğrulanmış kaynaklardan BHSig260 ve CEDAR indirilip `scripts/inspect_dataset.py` ile dosya sayıları/etiket anomalileri doğrulanacak.
2. `src/dataset.py` içinde `BHSig260Dataset` (hem resmi `B-S-1-G-01.tif` hem Kaggle varyantı destekli) ve `CEDARDataset` yazılacak.
3. `scripts/make_splits.py` ile `splits/` altına tabakalı writer-level split + 5-fold CV üretilip `pytest tests/test_splits_leakage.py` koşulacak.
4. `src/preprocess.py` adımları (illumination norm, maskeli gri ton, connected components, tight crop, 128×256 padding) ve `scripts/build_cache.py` yazılacak.
