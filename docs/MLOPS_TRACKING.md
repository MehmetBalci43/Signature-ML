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
| `RUN-001` | 2026-12-18 | M2 | *(local)* | `base.yaml` | ResNet18 ImageNet Baseline (512-d, eğitimsiz) | — | `k=3`: 23.81% / `k=5`: 22.01% | `k=3`: 23.21% / 7.12% (`k=5`: 21.32% / 6.03%) | `k=3`: 19.11% (`k=5`: 17.88%) | 30 tekrar, `hybrid` skor; per-user EER `k=3`: 13.80%, `k=5`: 12.19%; özet: `runs/m2_baseline/summary.json` |

---

## 4. Kalibrasyon ve Model Yayın Kaydı

| Model Sürümü | Kaynak Run ID | `k=3` (`alpha`, eşik) | `k=5` (`alpha`, eşik) | CPU Gecikmesi (ms) | Drive / Artefakt Yolu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(M4/M6'da doldurulacak)* | — | — | — | — | — |
