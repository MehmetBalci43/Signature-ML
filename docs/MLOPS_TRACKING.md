# Signature-ML — MLOps ve Deney Takip Kayıt Defteri (AI Ajanları & Ekip İçin)

> **Amaç:** Klasik yazılım projelerinden farklı olarak ML'de her deneyin yeniden üretilebilir (*reproducible*) olması gerekir.
> Bu dosya, hem ekip üyelerinin hem de sonraki oturumlarda görevi devralan **AI ajanlarının** hangi veri sürümü, hangi split, hangi config ve hangi checkpoint ile hangi sonuca ulaşıldığını tek bakışta görmesi için tutulur.

---

## 1. AI Ajanları İçin MLOps Kuralları (Kırmızı Çizgiler)

1. **Test setine dokunma:** Eşik ve `alpha` (shrinkage) yalnızca `validation` setinde seçilir; `test` seti sadece nihai ölçümde bir kez okunur.
2. **Sızıntı testi zorunludur:** `splits/*.json` dosyalarında değişiklik yapıldığında `pytest tests/test_splits_leakage.py` yeşil olmadan devam edilmez.
3. **Önbellek hash kontrolü:** `preprocess` parametreleri değiştiğinde eski önbellek kullanılmaz; `Preprocessor.config_hash()` yeni klasör açar.
4. **Drive I/O kuralı:** Colab'da eğitim öncesi `.zip` arşivini `/content/data/` yerel diskine aç; Drive'dan binlerce küçük dosya okuma.
5. **Her koşuyu kaydet:** Colab'da tamamlanan her anlamlı koşu aşağıdaki **Deney Kayıt Tablosu**na işlenir.

---

## 2. Veri ve Bölme Envanteri

| Artefakt | Sürüm / Dosya | İçerik Özeti | Doğrulama Durumu |
| :--- | :--- | :--- | :--- |
| BHSig260 Ham Veri | `data/BHSig260/{Bengali,Hindi}` (Kaggle arşivi) | 100 Bengalce + 160 Hintçe = 260 yazar, 14.040 görüntü (6.240 gerçek / 7.800 sahte) | Doğrulandı (`scripts/inspect_dataset.py`; `Hindi/123` içindeki 24 dosya adlandırma hatası `BHSig260Dataset` tarafından üst klasör esas alınarak otomatik düzeltildi) |
| CEDAR Ham Veri | `data/CEDAR/{1..55}` (Kaggle arşivi) | 55 Latin yazar, 2.640 görüntü (1.320 gerçek / 1.320 sahte) | Doğrulandı (`scripts/inspect_dataset.py` — 0 anomali) |
| Ana Split | `splits/bhsig260_v1_seed42.json` | %70/%10/%20 tabakalı yazar bölmesi (182/26/52 yazar; Bengalce 70/10/20, Hintçe 112/16/32) | Üretildi & sızıntı testi geçti (`pytest`) |
| 5-Fold CV | `splits/bhsig260_v1_5fold_seed42.json` | 5-fold tabakalı yazar CV (her fold: 182/26/52) | Üretildi & sızıntı testi geçti (`pytest`) |
| Smoke-Test Split | `splits/cedar_smoke_seed42.json` | 8 CEDAR yazarı (4/2/2) — yalnızca yerel CPU smoke-test | Üretildi & sızıntı testi geçti (`pytest`) |
| Ön İşleme Önbelleği | `cache/<dataset>/2feac2f8913759ad/*.npy` | `128×256` `uint8` maskeli gri ton (`Preprocessor.config_hash()`) | Hazır (`scripts/build_cache.py`) |

---

## 3. Deney Kayıt Tablosu (Experiment Registry)

| Run ID | Tarih | Milestone | Git Commit | Config | Backbone / Boyut | Loss | Val EER (Skilled) | Test EER (Skilled / Random) | CEDAR Zero-Shot EER | Checkpoint / Notlar |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `RUN-000` | 2026-12-13 | M0 | *(init)* | `smoke_test.yaml` | ResNet18 / 128×256 | — | — | — | — | M0 iskelet ve sözleşme testleri |
| `RUN-001` | 2026-12-18 | M2 | `fdabf65` | `base.yaml` | ResNet18 ImageNet Baseline (512-d, eğitimsiz) | — | `k=3`: 23.81% / `k=5`: 22.01% | `k=3`: 23.21% / 7.12% (`k=5`: 21.32% / 6.03%) | `k=3`: 19.11% (`k=5`: 17.88%) | 30 tekrar, `hybrid` skor; per-user EER `k=3`: 13.80%, `k=5`: 12.19%; özet: `runs/m2_baseline/summary.json` |
| `RUN-002` | 2026-12-18 | M3 | `fdabf65` | `base.yaml` | ResNet18 / 128×256 (128-d) | Semi-Hard Triplet (`m=0.2`, `sw=1.5`) | `k=3`: 6.76% / `k=5`: 6.11% | `k=3`: 9.01% / 3.62% (`k=5`: 8.23% / 3.06%) | `k=3`: 15.47% (`k=5`: 14.10%) | Colab L4 GPU, best epoch=3 (early stop 10); BHSig260 Test per-user EER `k=3`: 3.56%, `k=5`: 2.94% (AUC 0.9771); CEDAR AUC 0.9343 |
| `RUN-002-CAL` | 2026-12-18 | M4 | `fdabf65` | `base.yaml` | ResNet18 + Shrinkage Kalibrasyon | — | `k=3`: 6.58% / `k=5`: 5.73% | `k=3`: **8.06%** / 3.13% (`k=5`: **6.14%** / 2.13%) | `k=3`: **14.94%** (`k=5`: **12.69%**) | Validation-only `d_intra` shrinkage (`k=3: α=0.15`, `k=5: α=0.40`); BHSig260 `k=5` AUC **0.9858**, CEDAR `k=5` AUC **0.9453** |

---

## 4. Kalibrasyon ve Model Yayın Kaydı

| Model Sürümü | Kaynak Run ID | `k=3` (`alpha`, eşik) | `k=5` (`alpha`, eşik) | CPU Gecikmesi (ms) | Drive / Artefakt Yolu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v0.1-m4` | `RUN-002` | `α=0.15`, `d_global=0.1490`, `th=1.3255` | `α=0.40`, `d_global=0.1499`, `th=1.1343` | **162.9 ms** | `runs/m3_resnet18/best.pt` + `runs/calibration.json` |

---

## 5. M5 Planlanan İyileştirmeler & Ablation Backlog (Sonra Bakılacak)

1. **LR & Warmup Ayarı:** `lr: 3e-4 -> 1e-4` + kısa warmup (Epoch 3 sonrası salınımı azaltıp BHSig260 `k=5` EER'ını `%5` altına çekmek).
2. **Kalem Kalınlığı Augmentasyonu (Erosion / Dilation):** BHSig260 ile CEDAR arasındaki tarayıcı/kalem kalınlığı farkını azaltarak **CEDAR Zero-Shot EER**'ını `%12.69 -> ~%10` bandına indirmek.
3. **Ablation Kıyaslamaları:**
   * Loss: `BatchSemiHardTripletLoss` vs `CosineContrastiveLoss`
   * Backbone: `resnet18` vs `convnext_tiny`
   * 5-Fold CV (`splits/bhsig260_v1_5fold_seed42.json`) ortalama ± std raporu.
