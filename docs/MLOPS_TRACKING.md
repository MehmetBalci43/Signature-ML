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
| BHSig260 Ham Veri | *(M1'de doldurulacak)* | Hedef: 100 Bengalce + 160 Hintçe yazar (14.040 görüntü) | Bekliyor (`scripts/inspect_dataset.py`) |
| CEDAR Ham Veri | *(M1'de doldurulacak)* | Hedef: 55 Latin yazar (2.640 görüntü) | Bekliyor |
| Ana Split | `splits/bhsig260_v1_seed42.json` | ~%70/%10/%20 tabakalı yazar bölmesi | M1'de üretilecek |
| 5-Fold CV | `splits/bhsig260_v1_5fold_seed42.json` | 5-fold tabakalı yazar CV | M1'de üretilecek |

---

## 3. Deney Kayıt Tablosu (Experiment Registry)

| Run ID | Tarih | Milestone | Git Commit | Config | Backbone / Boyut | Loss | Val EER (Skilled) | Test EER (Skilled / Random) | CEDAR Zero-Shot EER | Checkpoint / Notlar |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `RUN-000` | 2026-12-13 | M0 | *(init)* | `smoke_test.yaml` | ResNet18 / 128×256 | — | — | — | — | M0 iskelet ve sözleşme testleri |
| *(M2'de eklenecek)* | — | M2 | — | `base.yaml` | ImageNet Baseline | — | — | — | — | Eğitimsiz referans ölçümü |

---

## 4. Kalibrasyon ve Model Yayın Kaydı

| Model Sürümü | Kaynak Run ID | `k=3` (`alpha`, eşik) | `k=5` (`alpha`, eşik) | CPU Gecikmesi (ms) | Drive / Artefakt Yolu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(M4/M6'da doldurulacak)* | — | — | — | — | — |
