# Signature-ML — Sistem Mimarisi ve MLOps Tasarımı

> **Hedef kitle:** Geliştirme ekibi ve projede görev alacak **AI ajanları**.
> Bu belge sistemin modül sınırlarını, arayüz sözleşmelerini, çift-hat (MVP vs Modüler) stratejisini ve ML'e özgü operasyon (MLOps) akışını tanımlar.

---

## 1. Problem ve Kapsam Sınırları

* **Görev:** Yazardan bağımsız (*writer-independent*), çevrimdışı (*offline*) imza doğrulama (*skilled forgery* odaklı).
* **Çalışma Ortamları:**
  * **Eğitim:** Google Colab (Google AI Pro — T4/L4 GPU).
  * **Çıkarım / Demo:** Yerel CPU (`< ~1 sn` hedef gecikme), Streamlit arayüzü.
* **Faz Ayrımı:**
  * **Faz 1 (Aktif):** Sağlam veri pipeline'ı, sızıntısız yazar bölmesi, önbellekli maskeli gri-ton ön işleme, ResNet18 metric learning, validation-only shrinkage kalibrasyonu, BHSig260 -> CEDAR dış testi ve fonksiyonel Streamlit demosu.
  * **Faz 2 (Arayüzleri Hazır, Henüz Kodlanmadı):** Kalite kapısı (*quality gate*), 3'lü karar bandı (`REVIEW`), ECC hizalama + `layer3/layer4` özellik haritası tabanlı **görsel şüpheli bölge işaretleme (`src/explain.py`)**, gerçek dünya dayanıklılığı ve ONNX dışa aktarımı.

---

## 2. Çift-Hat Geliştirme Stratejisi (Ekip Dostu Yaklaşım)

Ekibin yazılım mühendisliği deneyimi düşük olduğu için repo **iki paralel katman** sunar:

1. **Hızlı Kavrama ve Sunum Hattı (`mvp/signature_mvp.py`):**
   * Tüm akışı (ön işleme -> embedding -> referans merkezi -> mesafe -> karar) tek bir sade dosyada (~120 satır) gösterir.
   * Ekip üyeleri büyük klasör yapısında kaybolmadan uçtan uca mantığı buradan görüp deneyebilir.
2. **Üretim ve Deney Hattı (`src/` + `configs/` + `scripts/`):**
   * Ekipçe paralel çalışma (modül bazlı git dallanması), 5-fold CV, önbellekleme, Colab `--resume` ve Faz 2 görsel açıklanabilirlik entegrasyonu için modüler yapıdır.

---

## 3. Modüler Mimari Akışı (`src/`)

```text
[Ham Görüntü]
     │
     ▼
src/dataset.py        (BaseSignatureDataset -> BHSig260Dataset, CEDARDataset)
     │                 splits/*.json (sızıntısız yazar bölmesi)
     ▼
src/preprocess.py     (Saf NumPy/OpenCV, torch YOK -> uint8 .npy önbellek + SHA256 hash)
     │                 128x256 dikdörtgen, maskeli normalize gri ton
     ▼
src/model.py          (SignatureEncoder: ResNet18 -> L2-norm 128-dim + layer3/layer4 hook)
     │
     ├──► Eğitim (Colab GPU): src/train.py + src/losses.py (P×K+M, Semi-Hard Triplet / Contrastive)
     │
     └──► Değerlendirme & Çıkarım (CPU):
            src/metrics.py    (Validation eşik seçimi, global & per-user EER, ROC-AUC, 30x k-ref)
            src/inference.py  (Referans merkezi + shrinkage d_intra + ACCEPT/REVIEW/REJECT)
            src/explain.py    (Faz 2: ECC hizalama + şüpheli bölge ısı haritası / kutuları)
            src/app.py        (Fonksiyonel Streamlit demo arayüzü)
```

### Kilitli Arayüz Sözleşmeleri (M0'da Sabitlendi)
* `src/preprocess.py` içinde **`torch` import edilmez**. Eğitim, çıkarım ve ileride ONNX aynı `Preprocessor` fonksiyonunu kullanır.
* `SignatureEncoder.forward(x, return_features=False)` -> `True` iken `(embedding, {"layer3": f3, "layer4": f4})` döndürür.
* `Decision` enum'u baştan 3 değerlidir: `ACCEPT`, `REVIEW`, `REJECT` (Faz 1'de `lower == upper`).
* `explain(ref_imgs, test_img, result) -> ExplanationResult` Faz 2'de doğrudan imza üzerinde şüpheli bölgeleri işaretlemek için hazır bırakılmıştır.

---

## 4. Fonksiyonel Arayüz Tasarımı (`src/app.py` — M6 & Faz 2)

Arayüz sadece skor basan pasif bir ekran değil, kullanıcıya **karar destek** sunan fonksiyonel bir inceleme aracı olarak tasarlanır:
* **Faz 1 (M6):** 3–5 referans + 1 test yükleme, ön işleme öncesi/sonrası görsel önizleme, benzerlik skoru, karar etiketi, referans içi tutarlılık (`d_intra`) ve her referansla ayrı mesafe kırılımı.
* **Faz 2 (Görsel İşaretleme):** `src/explain.py` devreye alındığında, modelin test imzasında **hangi vuruş/bölgeyi referanslarla tutarsız veya şüpheli bulduğu** doğrudan imza görüntüsü üzerine bindirilmiş ısı haritası ve odak kutularıyla gösterilir.
* **Zorunlu Uyarı:** Her ekranda *"Bu çıktı karar destek niteliğindedir; bilirkişi incelemesinin yerine geçmez."* metni görünür kalır.

---

## 5. ML'e Özgü Operasyon ve Takip (MLOps) Mimarisi

Klasik yazılım projelerinden farklı olarak ML projelerinde **kod + veri + bölme + önbellek + hiperparametre + ağırlık** altılısı birlikte izlenmelidir. Bu projenin MLOps kuralları (ayrıntılı kayıt defteri için bkz. [`docs/MLOPS_TRACKING.md`](MLOPS_TRACKING.md)):

| Katman | Nerede Tutulur? | Git'e Girer mi? | Versiyonlama / İzlenebilirlik Kuralı |
| :--- | :--- | :--- | :--- |
| **Kod & Config** | `src/`, `configs/*.yaml` | Evet | Git commit hash her deney koşusuna otomatik kaydedilir |
| **Ham Veri** | Google Drive (`*.zip`) -> Colab `/content/data/` | Hayır | `docs/DATA_SOURCES.md` içinde kaynak, sürüm ve örnek sayısı |
| **Yazar Bölmeleri** | `splits/*.json` | **Evet** | Seed + veri sürümüyle bir kez üretilir; `test_splits_leakage.py` CI'da koşar |
| **Ön İşleme Önbelleği** | `cache/<config_hash>/*.npy` | Hayır | `Preprocessor.config_hash()` değişince önbellek otomatik geçersiz olur |
| **Checkpoint & Ağırlıklar** | Google Drive (`MyDrive/signature-ml/checkpoints/`) | Hayır | Her `N` epoch'ta + en iyi `val_eer`; `--resume` ile kaldığı yerden devam |
| **Deney Logları** | Drive TensorBoard + `runs/<run_id>/summary.json` | Özetler `MLOPS_TRACKING.md`'ye | Her koşu: `git_commit`, `seed`, `config.yaml`, `val/test` metrikleri |
| **Kalibrasyon** | `calibration.json` (Drive / release artefaktı) | Referans kopya | Yalnızca validation'da hesaplanan `alpha`, `d_intra_global`, eşikler |

### Deney Takip Aracı Tradeoff'u (TensorBoard vs W&B)
* **Varsayılan başlangıç: TensorBoard + `summary.json`** — Hesap açma/API key derdi yok, doğrudan Drive'a yazılır, ekip için sürtünmesiz.
* **İsteğe bağlı geçiş: Weights & Biases (W&B)** — M3'te çok sayıda hiperparametre/ablation koşusunu ekipçe web panelinden yan yana kıyaslamak istersek tek config satırıyla (`tracker: "wandb"`) eklenebilir.
