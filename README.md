# Signature-ML — Yazardan Bağımsız Offline İmza Doğrulama

> **Önemli Uyarı:** Bu sistem yalnızca **karar destek** amaçlıdır; adli inceleme veya bilirkişi değerlendirmesinin yerine geçmez.

## Projenin Amacı
3–5 gerçek referans imza ile 1 test imzasını karşılaştırarak, test imzasının aynı kişiye ait gerçek bir imza mı yoksa ustaca taklit edilmiş bir sahte imza (*skilled forgery*) mı olduğunu tahmin eden, yazarlardan bağımsız (*writer-independent*), CPU üzerinde hızlı çalışan çevrimdışı imza doğrulama sistemi.

---

## Öğrenme Modülleri (Önce Buradan Başlayın!)
Ekip olarak projeyi hem kavramsal hem teknik düzeyde birlikte öğrenmek için iki ayrı rehber hazırladık (hem Markdown hem PDF):

| Rehber | Kime / Ne İçin? | Markdown | PDF |
| :--- | :--- | :--- | :--- |
| **Kavram Rehberi** | ML/yazılım bilgisi sıfırdan, günlük hayat benzetmeleriyle akıcı anlatım | [`docs/KAVRAM_REHBERI.md`](docs/KAVRAM_REHBERI.md) | `docs/pdf/KAVRAM_REHBERI.pdf` |
| **Teknik Mimari & ML Rehberi** | Tüm mühendislik kararlarının gerekçeleri ve ML mantığı | [`docs/TEKNIK_MIMARI_VE_ML_REHBERI.md`](docs/TEKNIK_MIMARI_VE_ML_REHBERI.md) | `docs/pdf/TEKNIK_MIMARI_VE_ML_REHBERI.pdf` |
| **Terimler Sözlüğü** | Tüm İngilizce/Türkçe ML terimleri | [`docs/SOZLUK.md`](docs/SOZLUK.md) | `docs/pdf/SOZLUK.pdf` |

---

## Mimari & AI Ajan Dokümantasyonu
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Genel sistem mimarisi, çift-hat (MVP vs Modüler) strateji ve MLOps tasarımı
* [`docs/MLOPS_TRACKING.md`](docs/MLOPS_TRACKING.md) — Veri sürümleri, split envanteri ve deney kayıt defteri
* [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — AI ajanları ve ekip için bağlam/karar günlüğü
* [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — Doğrulanmış veri seti kaynakları (BHSig260, CEDAR ve alternatifler)

---

## Hızlı Kurulum (Yerel — `venv + pip`)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# CPU-only PyTorch + yerel geliştirme paketleri:
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements-local.txt
```

### Hızlı Kontroller (M0)
```bash
# Birim ve sızıntı testleri:
pytest

# Eğitim giriş noktası dry-run:
python -m src.train --config configs/smoke_test.yaml --dry-run

# Tek dosya MVP (ekibin hızlı denemesi için):
python mvp/signature_mvp.py --refs ref1.png ref2.png ref3.png --test test.png

# Streamlit demo iskeleti:
streamlit run src/app.py
```

---

## Veri Setleri ve Lisans Notu
* **BHSig260** (Pal et al., DAS 2016 — Griffith University / ISI Kolkata): Ana eğitim ve değerlendirme veri seti (100 Bengalce + 160 Hintçe yazar). Ticari olmayan akademik araştırma amaçlıdır.
* **CEDAR** (Kalera et al., SUNY Buffalo): Eğitimde kullanılmaz; yalnızca yerel smoke-test ve sıfır-atış (*zero-shot*) Latin dış test içindir.
* Ham veri setleri, önbellekler (`.npy`) ve model ağırlıkları (`.pt`) **Git'e koyulmaz** (`.gitignore`). İndirme ve doğrulama detayları için [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) dosyasına bakın.
