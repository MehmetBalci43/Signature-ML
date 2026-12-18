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
* [x] **M1 — Veri İndirme, Doğrulama, Tabakalı Writer Split & Ön İşleme Önbelleği**
* [x] **M2 — Eğitimsiz ResNet18 Baseline & Değerlendirme Protokolü**
* [x] **M3 — P×K+M Metric Learning Eğitimi (Colab L4 GPU — `RUN-002` Tamamlandı)**
* [x] **M4 — Referans Merkezi, Shrinkage & Validation Kalibrasyonu (`RUN-002-CAL`)**
* [ ] **M5 — Ek Ablation'lar (isteğe bağlı)**
* [x] **M6 — Fonksiyonel Streamlit Demo + Görsel Şüpheli Bölge İşaretleme (`src/explain.py`) & CPU Gecikme Ölçümü**

---

## [0.6.0] — 2026-12-18 — M6 Görsel Şüpheli Bölge İşaretleme & Streamlit Karar Destek Arayüzü

### Eklenenler / Güncellenenler
* **Görsel Açıklanabilirlik (`src/explain.py`):**
  * OpenCV ECC (`MOTION_EUCLIDEAN`) hizalama + `SignatureEncoder(return_features=True)` `layer3`/`layer4` uzamsal kosinüs fark haritası + hizalanmış vuruş farkı birleşimi.
  * İmza üzerinde yalnızca şüpheli bölgeleri vurgulayan `overlay_rgb` (ısı haritası + `#1..#3` odak kutuları + Türkçe bölge özetleri) ve referans/test vuruş örtüşmesini gösteren `alignment_overlay_rgb`.
* **Streamlit Arayüzü (`src/app.py`):**
  * İki mod: **Hazır Veri Setinden Hızlı Test** (BHSig260 Test + CEDAR Zero-Shot yazarlarından tek tıkla gerçek/sahte test) ve **Kendi İmzalarını Yükle** (3–5 referans + 1 test).
  * Karar etiketi, benzerlik göstergesi, kalibre skor vs eşik, `d_intra`, CPU süresi (`~163 ms`), 3 görsel analiz sekmesi (Şüpheli Bölge Isı Haritası, Hizalanmış Vuruş Karşılaştırması, Ön İşleme & Referans Kırılımı) ve zorunlu karar destek uyarısı.
* **FastAPI + React/Tailwind Web Uygulaması (`src/api.py` + `web/`):**
  * REST API (`/api/health`, `/api/demo/catalog`, `/api/demo/verify`, `/api/verify`) + production build (`web/dist`) otomatik servis.
  * Modern koyu temalı React + TypeScript + Tailwind CSS karar destek ekranı: canlı ısı haritası opaklık sürgüsü, bölgeye gelince vurgulanan SVG odak kutuları (`#1..#3`), Mavi/Kırmızı vuruş hizalama sekmesi, tek tıkla BHSig260/CEDAR demo ve sürükle-bırak imza yükleme.
* **Testler:** `tests/test_m6_explain.py`, `tests/test_api.py` eklendi ve `tests/test_contracts.py` güncellendi (`27 passed`).

---

## [0.5.0] — 2026-12-18 — M4 Shrinkage Kalibrasyonu & CPU Çıkarım Motoru

### Eklenenler / Güncellenenler
* **Çıkarım Motoru (`src/inference.py`):** `compute_calibrated_score`, `load_calibration_bundle`, `select_calibration_for_k` ve uçtan uca CPU çıkarım sınıfı `SignatureVerifier` (`verify(..., return_features=True)` desteğiyle `src/explain.py` ve `src/app.py`'ye hazır).
* **Validation-Only Kalibrasyon (`scripts/calibrate.py`):** Yalnızca BHSig260 `val` setinde `d_intra_global` ve `alpha` grid search yaparak `runs/m3_resnet18/calibration.json` + `runs/calibration.json` üretti:
  * **`k=3` (`α=0.15`):** BHSig260 Test Skilled EER `9.00% -> 8.06%` (AUC `0.9763`), CEDAR Zero-Shot `15.47% -> 14.94%`.
  * **`k=5` (`α=0.40`):** BHSig260 Test Skilled EER `8.24% -> 6.14%` (AUC `0.9858`, HTER `6.08%`), BHSig260 Random `2.13%`, CEDAR Zero-Shot `14.10% -> 12.69%` (AUC `0.9453`).
  * **CPU Gecikmesi (3 ref + 1 test, ön işleme dahil):** **`162.9 ms`** (hedef `< 1000 ms`).
* **Testler:** `tests/test_m4_inference.py` eklendi (`23 passed`).

---

## [0.4.0] — 2026-12-18 — M3 Metric Learning Eğitim Hattı & Colab Hazırlığı

### Eklenenler / Güncellenenler
* **Kayıp Fonksiyonları (`src/losses.py`):**
  * `BatchSemiHardTripletLoss`: Yalnızca aynı yazarın gerçek imzalarını (anchor, positive) eşleyen, skilled forgery negatiflerine ekstra ağırlık (`skilled_weight=1.5`) veren online semi-hard mining triplet loss.
  * `CosineContrastiveLoss`: M5 ablation için kosinüs mesafesi tabanlı dengeli contrastive loss.
* **Eğitim Döngüsü (`src/train.py`):**
  * `PKBatchSampler`, imza-güvenli hafif veri artırma (`±5°` döndürme, `0.95–1.05` ölçek, `±%4` kaydırma, flip YOK), AMP, AdamW + CosineAnnealingLR, her epoch validation EER ölçümü, `best.pt`/`last.pt` + `--resume`, erken durdurma (*early stopping*), TensorBoard + `summary.json`.
* **Değerlendirme & Colab:**
  * `scripts/eval_checkpoint.py` (eğitilmiş `best.pt` için M2 ile birebir aynı 30 tekrarlı BHSig260 Val/Test + CEDAR Zero-Shot protokolü).
  * `notebooks/colab_train.ipynb` otomatik `--resume` destekli Colab GPU çalıştırıcısına güncellendi.
* **Doğrulama & Testler:**
  * `tests/test_m3_losses_train.py` eklendi (`20 passed`).
  * Yerel CPU duman testi (`configs/smoke_test.yaml`) ve `--resume` ile epoch 2'ye devam etme uçtan uca doğrulandı.

### Sonraki Ajan / Kullanıcı Adımı (M3 Colab GPU Koşusu)
1. Değişiklikleri GitHub'a push et ve `data/BHSig260` + `data/CEDAR` klasörlerini tek bir zip (`signature_datasets.zip`) olarak Google Drive'a yükle.
2. `notebooks/colab_train.ipynb` dosyasını Google Colab (T4/L4 GPU) üzerinde çalıştırarak BHSig260 eğitimini (`RUN-002`) tamamla ve `best.pt` + `eval_summary.json` sonuçlarını kaydet.
3. Eğitim bitince **M4** (`src/inference.py` shrinkage kalibrasyonu) ve **M6 + `src/explain.py`** (görsel şüpheli bölge işaretlemeli Streamlit arayüzü) ile devam et.

---

## [0.3.0] — 2026-12-18 — M2 Eğitimsiz ResNet18 Baseline & Değerlendirme Protokolü

### Eklenenler / Güncellenenler
* **Tam Önbellek:** BHSig260'ın tamamı (`14.040` görüntü, 0 hata) + CEDAR (`2.640` görüntü, 0 hata) `cache/<dataset>/2feac2f8913759ad/` altına önbelleklendi.
* **Model (`src/model.py`):** `SignatureEncoder` (`resnet18` + `convnext_tiny` desteği, L2-normalize embedding, `return_features=True` ile Faz 2 için `layer3`/`layer4` özellik haritaları, `use_projection=False` baseline modu) ve `preprocess_gray_to_tensor` eklendi.
* **Değerlendirme (`src/metrics.py`):** `compute_d_intra`, `compute_dissimilarity_scores` (`centroid`/`min_ref`/`mean_ref`/`hybrid`), `compute_roc_eer`, `evaluate_at_threshold` ve 30 tekrarlı `evaluate_verification_protocol` (skilled/random, global & per-user EER, dil kırılımı) uygulandı.
* **Baseline Koşusu (`scripts/eval_baseline.py` -> `runs/m2_baseline/summary.json`, `RUN-001`):**
  * **BHSig260 Test (Skilled):** `k=3` EER_global `23.21% ± 0.96%` (EER_user `13.80%`, AUC `0.8531`) | `k=5` EER_global `21.32% ± 0.70%` (EER_user `12.19%`, AUC `0.8718`).
  * **BHSig260 Test (Random):** `k=3` EER `7.12%` | `k=5` EER `6.03%`.
  * **CEDAR Zero-Shot (Skilled):** `k=3` EER `19.11%` (AUC `0.8812`) | `k=5` EER `17.88%` (AUC `0.8955`).
* **Testler:** `tests/test_m2_model_metrics.py` eklendi (`16 passed`).

### Sonraki Ajan İçin Devir Notu (M3 Başlangıcı)
1. `src/losses.py` içinde Semi-Hard Triplet Loss (skilled forgery odaklı online mining) ve Contrastive Loss'u implemente et.
2. `src/train.py` içine P×K+M DataLoader, AMP, cosine LR, TensorBoard + `summary.json`, her `N` epoch checkpoint + `--resume` ve en iyi `val_eer` kaydetme mantığını yaz.
3. Önce yerel CPU'da `configs/smoke_test.yaml` ile 1 epoch uçtan uca duman testi yap, sonra `notebooks/colab_train.ipynb` üzerinden Colab T4/L4 GPU'da BHSig260 eğitimini koş.

---

## [0.2.0] — 2026-12-18 — M1 Veri Doğrulama, Tabakalı Splitler ve Ön İşleme Önbelleği

### Önemli Bulgu (Veri Kalitesi)
* `scripts/inspect_dataset.py` doğrulamasında BHSig260'ın bilinen `Hindi/123` anomalisi yakalandı: `Hindi/123` klasöründeki 24 gerçek imza dosya adında yanlışlıkla `H-S-124-G-01..24.tif` olarak geçiyordu. `BHSig260Dataset`, sayısal üst klasör bulunduğunda yazar kimliğini üst klasörden alacak şekilde düzeltildi; sonuç: **260 yazar, tam 14.040 görüntü, 0 anomali**.

### Eklenenler / Güncellenenler
* **Veri Düzeni:** Ham arşiv `data/BHSig260/{Bengali,Hindi}` ve `data/CEDAR/{1..55}` olarak düzenlendi (`configs/base.yaml` ile birebir uyumlu).
* **Dataset & Sampler (`src/dataset.py`):** `BHSig260Dataset`, `CEDARDataset` ve saf Python `PKBatchSampler` (P×(K+M) dengeli batch örnekleyici) uygulandı.
* **Doğrulama & Split Betikleri:** `scripts/inspect_dataset.py` ve `scripts/make_splits.py` eklendi.
* **Üretilen Splitler:** `splits/bhsig260_v1_seed42.json` (182/26/52), `splits/bhsig260_v1_5fold_seed42.json` (5 fold), `splits/cedar_smoke_seed42.json` (4/2/2).
* **Ön İşleme & Önbellek:** `src/preprocess.py` içinde saf NumPy/OpenCV (`torch` bağımlılığı yok) 5 adımlı hat (`ToGrayscale`, `IlluminationNormalize`, `SauvolaMask`, `ConnectedComponentDenoise`, `TightCropAndPad` -> `128×256 uint8`, hash: `2feac2f8913759ad`) ve `scripts/build_cache.py` eklendi.
* **Testler:** `tests/test_splits_leakage.py` 5-fold CV kontrolüyle genişletildi, `tests/test_m1_pipeline.py` eklendi (`11 passed`).

### Sonraki Ajan İçin Devir Notu (M2 Başlangıcı)
1. İsteğe bağlı olarak yerel tüm BHSig260 önbelleğini (`python scripts/build_cache.py --dataset bhsig260 --workers 8`) tamamla.
2. `src/model.py` (`SignatureEncoder`: ResNet18 + L2-norm 128-dim + `layer3`/`layer4` feature hook'ları) ve `src/metrics.py` (validation eşik seçimi, global & per-user EER, ROC-AUC, 30× k-ref örnekleme) modüllerini implemente et.
3. Eğitimsiz (ImageNet pretrained) ResNet18 ile M2 baseline metriklerini ölç ve `docs/MLOPS_TRACKING.md` deney tablosuna `RUN-001` olarak kaydet.
