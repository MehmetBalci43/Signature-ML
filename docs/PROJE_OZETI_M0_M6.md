# Signature-ML — Proje İlerleme ve Mimari Özeti (M0 → M6)

> **Önemli Uyarı:** Bu sistem yalnızca **karar destek** amaçlıdır; adli inceleme veya bilirkişi değerlendirmesinin yerine geçmez.

Bu belge, ekibin ve projeyi inceleyen herkesin **M0'dan M6'ya kadar** kurduğumuz tüm yapıyı, elde ettiğimiz sonuçları, hangi dosyanın ne işe yaradığını ve sonraki iyileştirme planımızı tek yerden net şekilde görebilmesi için hazırlanmıştır.

---

## 1. Ne İnşa Ettik? (Genel Akış)

Bir kişinin **3–5 gerçek referans imzası** ile **1 test imzasını** karşılaştırarak, test imzasının aynı kişiye ait gerçek bir imza mı yoksa ustaca taklit edilmiş bir sahte imza (*skilled forgery*) mı olduğunu **CPU üzerinde ~163 ms** içinde tahmin eden ve **şüpheli bölgeleri imza üzerinde görsel olarak işaretleyen** uçtan uca bir sistem kurduk:

```text
[Ham İmza Görüntüleri]
         │
         ▼
1. Ön İşleme (src/preprocess.py)
   Gölge giderme -> Sauvola mürekkep maskesi -> toz temizliği (gri ton korunur) -> 128×256 ortalama
         │
         ▼
2. Derin Özellik Çıkarımı (src/model.py — ResNet18 Metric Learning)
   Her imzayı 128 boyutlu L2-normalize sayısal "parmak izine" (embedding) çevirir
   + görsel analiz için layer3 / layer4 uzamsal haritalarını üretir
         │
         ▼
3. Referans Merkezi & Shrinkage Kalibrasyonu (src/inference.py)
   Test imzasının referanslara mesafesini, kişinin kendi imzaları arasındaki değişkenliğe (d_intra) göre dengeler
   -> Karar: ACCEPT / REVIEW / REJECT
         │
         ▼
4. Görsel Şüpheli Bölge İşaretleme (src/explain.py)
   ECC hizalama + layer3/layer4 bölgesel fark haritası + odak kutuları (#1..#3)
         │
         ▼
5. Web Karar Destek Arayüzü (src/api.py + web/ — FastAPI + React + Tailwind)
   Canlı ısı haritası sürgüsü, mavi/kırmızı vuruş hizalama, hazır veri seti demosu & imza yükleme
```

---

## 2. Aşama Aşama Yapılanlar (M0 → M6)

### M0 — İskelet, Sözleşmeler & Öğrenme Rehberleri
* Proje klasör yapısı (`src/`, `configs/`, `scripts/`, `splits/`, `tests/`, `notebooks/`, `docs/`) ve temel konfigürasyonlar (`configs/base.yaml`, `configs/smoke_test.yaml`) kuruldu.
* Ekip için Markdown + PDF öğrenme rehberleri (`docs/KAVRAM_REHBERI.md`, `docs/TEKNIK_MIMARI_VE_ML_REHBERI.md`, `docs/SOZLUK.md`) ve MLOps takip kuralları (`docs/ARCHITECTURE.md`, `docs/MLOPS_TRACKING.md`, `docs/CHANGELOG.md`) hazırlandı.

### M1 — Veri Doğrulama, Sızıntısız Yazar Bölmesi & Ön İşleme Önbelleği
* **Veri Düzeni & Doğrulama ([scripts/inspect_dataset.py](file:///d:/dev/projects/Singature-ML/scripts/inspect_dataset.py)):**
  * **BHSig260:** 260 yazar (`100` Bengalce + `160` Hintçe), **14.040 görüntü** (`6.240` gerçek, `7.800` sahte).
  * **CEDAR (Sadece Dış Test):** 55 Latin yazar, **2.640 görüntü** (`1.320` gerçek, `1.320` sahte).
  * **Yakalanan Kritik Veri Hatası:** BHSig260 `Hindi/123` klasöründeki 24 gerçek imza dosya adında yanlışlıkla `H-S-124-G-01..24.tif` olarak adlandırılmıştı. [src/dataset.py](file:///d:/dev/projects/Singature-ML/src/dataset.py) içindeki `BHSig260Dataset`, sayısal üst klasörü esas alacak şekilde düzeltilerek veri karışması önlendi.
* **Sızıntısız Yazar Bölmeleri ([scripts/make_splits.py](file:///d:/dev/projects/Singature-ML/scripts/make_splits.py)):**
  * Modelin kişiyi ezberlememesi (*data leakage* olmaması) için bölme imza değil **yazar bazlı** ve dil-tabakalı (*stratified*) yapıldı:
    * `splits/bhsig260_v1_seed42.json`: **182 train / 26 val / 52 test** (%70 / %10 / %20).
    * `splits/bhsig260_v1_5fold_seed42.json`: 5-fold tabakalı yazar CV.
    * `splits/cedar_smoke_seed42.json`: Yerel CPU duman testi için 8 yazarlık mini bölme.
* **Ön İşleme & Önbellek ([src/preprocess.py](file:///d:/dev/projects/Singature-ML/src/preprocess.py), [scripts/build_cache.py](file:///d:/dev/projects/Singature-ML/scripts/build_cache.py)):**
  * Saf NumPy/OpenCV (`torch` bağımlılığı yok): Gri ton → Gaussian aydınlatma normalizasyonu → Sauvola maske → Connected Components toz temizliği (kalem baskı tonları korunur) → `128×256` oran-koruyan ortalama.
  * SHA-256 `config_hash` (`2feac2f8913759ad`) ile tüm 16.680 görüntü `.npy` olarak 0 hatayla önbelleklendi.

### M2 — Eğitimsiz Baseline & Değerlendirme Protokolü
* [src/model.py](file:///d:/dev/projects/Singature-ML/src/model.py): `SignatureEncoder` (`resnet18` + `convnext_tiny` desteği, L2-normalize embedding, `return_features=True` ile `layer3`/`layer4` çıkışı).
* [src/metrics.py](file:///d:/dev/projects/Singature-ML/src/metrics.py): 30 tekrarlı k-referans (`k=3`, `k=5`) değerlendirme protokolü; karar eşiği yalnızca `validation` setinde seçilir; `skilled` ve `random` forgery, global ve kullanıcı-bazlı EER ayrı raporlanır.
* [scripts/eval_baseline.py](file:///d:/dev/projects/Singature-ML/scripts/eval_baseline.py) ile hiç imza eğitimi almamış ImageNet `ResNet18` taban skoru (`RUN-001`) ölçüldü.

### M3 — P×K+M Metric Learning Eğitimi (Colab L4 GPU)
* [src/losses.py](file:///d:/dev/projects/Singature-ML/src/losses.py): `BatchSemiHardTripletLoss` (yalnızca aynı yazarın gerçek imzaları yakınlaştırılır; ustaca taklitlere `skilled_weight=1.5` uygulanır) ve `CosineContrastiveLoss`.
* [src/train.py](file:///d:/dev/projects/Singature-ML/src/train.py): `PKBatchSampler` (16 yazar × 4 gerçek + 4 sahte = 128 batch), imza-güvenli hafif veri artırma (`±5°` döndürme, `0.95–1.05` ölçek, flip yok), AMP, AdamW + Cosine LR, `--resume` checkpoint, erken durdurma ve TensorBoard/JSON loglama.
* [notebooks/colab_train.ipynb](file:///d:/dev/projects/Singature-ML/notebooks/colab_train.ipynb) üzerinden Google Colab L4 GPU'da ~75 saniyede `RUN-002` eğitimi tamamlandı (en iyi epoch: 3) ve [scripts/eval_checkpoint.py](file:///d:/dev/projects/Singature-ML/scripts/eval_checkpoint.py) ile test edildi.

### M4 — Referans Merkezi & Validation-Only Shrinkage Kalibrasyonu
* [src/inference.py](file:///d:/dev/projects/Singature-ML/src/inference.py) & [scripts/calibrate.py](file:///d:/dev/projects/Singature-ML/scripts/calibrate.py):
  * Her yazarın kendi imzaları arasındaki değişkenliği (`d_intra`) genel ortalama (`d_intra_global`) ile `α * d_intra + (1 - α) * d_intra_global` şeklinde dengeleyerek skoru normalize eder.
  * Parametreler **yalnızca BHSig260 Validation** setinde seçildi (`k=3: α=0.15`, `k=5: α=0.40`) ve `runs/calibration.json` olarak kaydedildi.
  * **CPU Çıkarım Gecikmesi (3 ref + 1 test, tüm ön işleme dahil):** **`162.9 ms`** (hedef `< 1000 ms`).

### M6 — Görsel Şüpheli Bölge İşaretleme & FastAPI + React/Tailwind Arayüzü
* **Görsel Açıklanabilirlik ([src/explain.py](file:///d:/dev/projects/Singature-ML/src/explain.py)):**
  * Klasik Grad-CAM yerine imza karşılaştırma görevine daha uygun olan **ECC Hizalama + `layer3`/`layer4` Uzamsal Özellik Fark Haritası (%70) + Hizalanmış Vuruş Farkı (%30)** birleşimi kullanıldı.
  * En tutarsız 1–3 bölgeyi kutucuk (`#1..#3`) ve Türkçe konum/yoğunluk açıklamasıyla işaretler; ayrıca referans (mavi) / test (kırmızı) vuruş örtüşme görseli üretir.
* **Web Uygulaması ([src/api.py](file:///d:/dev/projects/Singature-ML/src/api.py) + `web/`):**
  * **FastAPI** backend (`/api/health`, `/api/demo/catalog`, `/api/demo/verify`, `/api/verify`) + **React + TypeScript + Tailwind CSS (Vite)** modern koyu temalı karar destek ekranı.
  * Canlı ısı haritası opaklık sürgüsü, bölge kartına gelince vurgulanan SVG odak kutuları, tek tıkla BHSig260/CEDAR demo ve kendi imzalarını yükleme modu.
  * Alternatif saf Python demo olarak [src/app.py](file:///d:/dev/projects/Singature-ML/src/app.py) (Streamlit) de hazır durumdadır.

---

## 3. Deneysel Sonuç Özeti (M2 → M3 → M4)

Tüm metrikler **30 tekrarlı** k-referans protokolü ile ölçülmüş, karar eşiği **yalnızca Validation** setinden belirlenmiştir (**EER = Eşit Hata Oranı**, ne kadar düşükse o kadar iyi):

| Test / Görev | M2 (Eğitimsiz) | M3 (Eğitilmiş) | **M4 (+ Shrinkage Kalibrasyon)** |
| :--- | :---: | :---: | :---: |
| **BHSig260 Test (Skilled, `k=3`)** | `%23.21` | `%9.00` | **`%8.06`** (AUC `0.9763`) |
| **BHSig260 Test (Skilled, `k=5`)** | `%21.32` | `%8.24` | **`%6.14`** (AUC **`0.9858`**, HTER `%6.08`) |
| **BHSig260 Test (Random, `k=5`)** | `%6.03` | `%3.06` | **`%2.13`** (AUC `0.9961`) |
| **CEDAR Zero-Shot (Latin, `k=3`)** | `%19.11` | `%15.47` | **`%14.94`** (AUC `0.9264`) |
| **CEDAR Zero-Shot (Latin, `k=5`)** | `%17.88` | `%14.10` | **`%12.69`** (AUC **`0.9453`**) |

* **Otomatik Testler:** `tests/` altında 6 test dosyasında **27/27 birim ve sızıntı testi** yeşil (`pytest`).

---

## 4. Uygulamayı Yerelde Nasıl Çalıştırırım?

```powershell
# 1. Frontend production build (ilk seferde veya web/ değişince):
cd web
npm install
npm run build
cd ..

# 2. Tek sunucu ile hem API hem React arayüzünü başlat:
.venv\Scripts\uvicorn.exe src.api:app --host 127.0.0.1 --port 8000
# Tarayıcıdan aç: http://127.0.0.1:8000
```

*(Not: `runs/m3_resnet18/best.pt` ve `runs/calibration.json` dosyalarının yerelde bulunması gerekir; ağırlık dosyaları `.gitignore` gereği Git'e koyulmaz.)*

---

## 5. Gerçek Dünya Gözlemleri & Sonraki Adımlar (M5 Backlog)

Gerçek telefon fotoğrafı ve Türkçe/Latin el yazısı imzalarla yapılan canlı testlerde, modelin şu ana kadar yalnızca taranmış Bengalce/Hintçe (BHSig260) gördüğü için **domain farkı** yaşadığı gözlemlendi. Bir sonraki iyileştirme turunda ([docs/MLOPS_TRACKING.md](file:///d:/dev/projects/Singature-ML/docs/MLOPS_TRACKING.md#L48-L55)) planlananlar:

1. **LR & Warmup (`3e-4 → 1e-4`):** Daha yumuşak yakınsama ile BHSig260 EER'ını `%5` altına çekmek.
2. **Gerçek Dünya Veri Artırması:** Kalem kalınlığı (erosion/dilation) + kamera gölgesi/kontrast/perspektif artırmasıyla CEDAR Zero-Shot ve telefon fotoğrafı dayanıklılığını yükseltmek.
3. **3'lü Karar Bandı (`REVIEW`):** Sınır vakalarda (`%50–65` bandı) doğrudan kabul/ret yerine kullanıcıyı **İNCELEME GEREKLİ** uyarısıyla yönlendirmek.
4. **Ablation & 5-Fold CV:** `Triplet vs Contrastive`, `ResNet18 vs ConvNeXt-Tiny` kıyaslamaları ve 5-fold ortalama ± std raporu.
