# Offline İmza Doğrulama Veri Seti Kaynakları (`DATA_SOURCES.md`)

Bu doküman, **writer-independent (yazardan bağımsız) ve skilled forgery (nitelikli sahtecilik)** odaklı offline imza doğrulama projemiz için araştırılıp web üzerinden doğrulanan açık veri setlerini, klasör/dosya adı kalıplarını, lisans koşullarını ve Google Colab üzerinde önerilen indirme stratejisini içerir.

> **Doğrulama Notu:** Bu belgedeki bağlantılar, dosya boyutları, Kaggle API referansları ve klasör yapıları web araması ve doğrudan HTTP/API sorguları ile kontrol edilmiştir. Doğrudan indirip açmadan kesinleştirilemeyen alt ayrıntılar açıkça **"Doğrulanmalı"** olarak işaretlenmiştir.

---

## 1. BHSig260 (Ana Eğitim Veri Seti)

### Genel Bilgiler ve Resmi Akademik Kaynak
* **Araştırmacılar / Kurum:** Srikanta Pal, Alireza Alaei, Umapada Pal, Michael Blumenstein — Indian Statistical Institute (ISI Kolkata) ve Griffith University.
* **Referans Makale:** *Pal et al., "Performance of an Off-line Signature Verification Method Based on Texture Features on a Large Indic-script Signature Dataset", 12th IAPR Workshop on Document Analysis Systems (DAS), 2016.*
* **Yazı Türü:** Hint alt kıtası alfabeleri — **Bengalce (Bengali)** ve **Hintçe / Devanagari (Hindi)**.
* **Yazar ve İmza Sayıları:**
  * **BHSig260-Bengali:** **100 yazar** × (24 gerçek + 30 nitelikli sahte) = **5.400** görüntü.
  * **BHSig260-Hindi:** **160 yazar** × (24 gerçek + 30 nitelikli sahte) = **8.640** görüntü.
  * **Toplam:** **260 yazar**, **14.040** imza görüntüsü (`.tif`).
* **Lisans ve Kullanım Koşulu:** Standart bir açık kaynak yazılım lisansı (MIT/Apache vb.) taşımaz; biyometrik davranışsal veri olduğu için **yalnızca ticari olmayan akademik araştırma ve eğitim amaçlı** ücretsiz sunulur ve yayınlarda Pal et al. (2016) atfı gerektirir. Kaggle paketinde `"Other (specified in description)"` olarak etiketlenmiştir.

### Doğrudan İndirilebilir Kaynaklar ve Aynalar
1. **Resmi / SigNet Literatür Arşivi (Google Drive):**
   * Makalelerde (örn. *SigNet*) verilen resmi kısaltma `https://goo.gl/9QfByd` adresi doğrudan `https://drive.google.com/file/d/0B29vNACcjvzVc1RfVkg5dUh2b1E/view` bağlantısına yönlenir (`200 OK`, başlık: `BHSig260.zip - Google Drive`).
2. **Kaggle Birleşik Paketi (Önerilen — BHSig260 + CEDAR bir arada):**
   * URL: `https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets` (`200 OK`)
   * Kaggle API Slug: `ishanikathuria/handwritten-signature-datasets`
   * Boyut: Liste/API meta verisinde sıkıştırılmış yaklaşık **~290 MiB** (`304.495.326` bayt), açılmış halde **~3.88 GiB** (`4.169.903.776` bayt).
   * İçeriği: **BHSig260 Bengali**, **BHSig260 Hindi** ve **CEDAR** veri setlerini tek pakette barındırır.
3. **Kaggle Alternatif Ayna (Yalnızca BHSig260):**
   * URL: `https://www.kaggle.com/datasets/nth2165/bhsig260-hindi-bengali` (`200 OK`, lisans: `Unknown`)
   * Kaggle API Slug: `nth2165/bhsig260-hindi-bengali`
4. **GitHub Referans Reposu (Ön-işleme / Siamese Pipeline):**
   * `https://github.com/hlamba28/Offline-Signature-Verification-using-Siamese-Network` (`200 OK`) — Veri yükleme ve ikili (pair) oluşturma mantığı için referans kod içerir.

### Klasör Yapısı ve Dosya Adı Kalıpları
* **Resmi Dağıtım Yapısı (`BHSig260.zip`):**
  ```text
  BHSig260/
  ├── Bengali/
  │   ├── 001/                  # Yazar ID (001 .. 100)
  │   │   ├── B-S-1-G-01.tif    # Gerçek (01 .. 24)
  │   │   ├── ...
  │   │   └── B-S-1-F-30.tif    # Sahte (01 .. 30)
  │   └── ...
  └── Hindi/
      ├── 001/                  # Yazar ID (001 .. 160)
      │   ├── H-S-1-G-01.tif    # Gerçek (01 .. 24)
      │   └── H-S-1-F-30.tif    # Sahte (01 .. 30)
      └── ...
  ```
* **Dosya Adı Kalıbı:** `<Script>-S-<WriterID>-<Type>-<Index>.tif`
  * `<Script>`: `B` (Bengali) veya `H` (Hindi)
  * `<Type>`: `G` (Genuine / Gerçek) veya `F` (Forged / Sahte)
  * `<Index>`: Gerçekler `01..24`, sahteler `01..30`.
* **Kaggle Varyantı Farkları (Önemli):**
  * `ishanikathuria/handwritten-signature-datasets` içindeki canlı dosya listesinde yolun **`BHSig260-Bengali/BHSig260-Bengali/1/B-S-1-F-01.tif`** biçiminde **çift iç içe klasör** ve sıfır dolgusuz sayısal klasör adı (`1`, `2`, ...) kullandığı doğrulanmıştır. `BHSig260-Hindi` ve `CEDAR` alt klasörlerinin tam iç içe derinliği indirildikten sonra `ls` ile **Doğrulanmalı**.
  * `nth2165/bhsig260-hindi-bengali` varyantında dosyalar yazar klasörüne değil **`BHSig100_Bengali/Forged/B-S-1-F-01.tif`** şeklinde sınıf klasörüne düzleştirilmiştir.

### Colab'da İndirme Adımları
**Seçenek A — Kaggle API (BHSig260 + CEDAR birlikte, önerilen):**
```bash
!pip install -q kaggle
# ~/.kaggle/kaggle.json yüklenip chmod 600 yapıldıktan sonra:
!kaggle datasets download -d ishanikathuria/handwritten-signature-datasets -p /content/data
!unzip -q /content/data/handwritten-signature-datasets.zip -d /content/data/sig_datasets
```
**Seçenek B — `gdown` ile Doğrudan Resmi Google Drive Arşivi (Kaggle token gerekmez):**
```bash
!pip install -q gdown
!gdown 0B29vNACcjvzVc1RfVkg5dUh2b1E -O /content/data/BHSig260.zip
!unzip -q /content/data/BHSig260.zip -d /content/data/BHSig260
```
*(Not: Google Drive yoğun kullanımda geçici kota sınırı uygularsa Seçenek A'ya geçin.)*

---

## 2. CEDAR (Smoke-Test + Sıfır-Atış Latin Dış Test)

### Genel Bilgiler ve Resmi Kaynak
* **Kurum / Kaynak:** Center of Excellence for Document Analysis and Recognition (**CEDAR**), University at Buffalo (SUNY), S. N. Srihari et al. (NIJ destekli adli belge inceleme projesi).
* **Resmi Proje Sayfası:** `https://cedar.buffalo.edu/signature/` (`200 OK`)
* **Resmi Arşiv Bağlantısı:** `https://cedar.buffalo.edu/NIJ/data/signatures.rar` (`253.587.033` bayt / ~241.8 MiB).
  * *Teknik Uyarı:* Canlı kontrolde sunucu `200 OK` döndürse de **SSL/TLS sertifika güven hatası** vermektedir (`curl -k` gerektirir) ve `.rar` formatındadır. Colab'da bu yüzden Kaggle veya GitHub `.zip` aynası daha sorunsuzdur.
* **Yazı Türü:** **Latin alfabesi** (İngilizce / Batı imzaları).
* **Yazar ve İmza Sayıları:** **55 yazar** × (24 gerçek + 24 nitelikli sahte) = **2.640** görüntü (300 dpi gri tonlamalı / binarize PNG).
* **Lisans:** Resmi dağıtım **yalnızca ticari olmayan akademik araştırma ve eğitim amaçlıdır** (Srihari et al. atfı gerektirir). Üçüncü taraf aynalarda lisans alanı çoğunlukla `"Unknown"` veya `"CC0"` görünse de orijinal veri setinin kullanım koşulları geçerlidir.

### Doğrudan İndirilebilir Aynalar ve Klasör/Dosya Kalıpları
1. **GitHub Release `.zip` Aynası (API anahtarsız en hızlı smoke-test):**
   * `https://github.com/nikostsagk/signature-verification/releases/download/cedar/cedar_dataset.zip` (`200 OK` doğrulandı)
   * Colab komutu:
     ```bash
     !curl -L -o /content/data/cedar_dataset.zip https://github.com/nikostsagk/signature-verification/releases/download/cedar/cedar_dataset.zip
     !unzip -q /content/data/cedar_dataset.zip -d /content/data/cedar
     ```
   * *(Arşiv içindeki üst klasör adı açıldıktan sonra kontrol edilmelidir — **Doğrulanmalı**).*
2. **Kaggle — `shreelakshmigp/cedardataset` (~243 MiB):**
   * URL: `https://www.kaggle.com/datasets/shreelakshmigp/cedardataset` (`200 OK`)
   * Doğrulanan klasör ve dosya adı kalıbı:
     ```text
     signatures/
     ├── Readme.txt
     ├── full_org/
     │   ├── original_1_1.png   # original_<YazarID:1..55>_<Örnek:1..24>.png
     │   └── ...                # (İçinde Thumbs.db bulunabilir — filtrelenmeli!)
     └── full_forg/
         ├── forgeries_1_1.png  # forgeries_<YazarID:1..55>_<Örnek:1..24>.png
         └── ...                # (İçinde Thumbs.db bulunabilir — filtrelenmeli!)
     ```
3. **Kaggle — `matteocarnebella/cedar-signatures` (~241 MiB):**
   * URL: `https://www.kaggle.com/datasets/matteocarnebella/cedar-signatures` (`200 OK`)
   * Yazar bazlı klasörlenmiştir: `signatures/signatures_1/forgeries_1_1.png` ...
4. **Kaggle Birleşik Paket:** `ishanikathuria/handwritten-signature-datasets` içinde de yer alır.

---

## 3. Latin Açığını Kapatabilecek Ek / Alternatif Açık Veri Setleri

BHSig260 yalnızca Bengalce ve Hintçe içerdiği için modelin **Latin/Türkçe imzalara genelleme açığını** kapatmak veya sıfır-atış dış test çeşitliliğini artırmak amacıyla aşağıdaki veri setleri değerlendirilmiştir:

### 3.1. ICDAR 2011 SigComp2011 (Dutch + Chinese)
* **Yazı Türü:** **Dutch (Latin alfabesi)** ve **Chinese (Çince)** — projemiz için özellikle **Dutch (Latin)** bölümü kritiktir.
* **Yazar ve Gerçek/Sahte Sayıları (Offline PNG @400 dpi):**
  * **Dutch (Latin):** Eğitim setinde **10 yazar** (362 imza), Test setinde **54 yazar** (1.932 imza; 646 referans + 1.287 sorgu). Toplam **64 Latin yazar**, **2.294** offline imza.
  * **Chinese:** Eğitim setinde **10 yazar** (575 imza), Test setinde **10 yazar** (602 imza).
* **Erişim Kolaylığı:**
  * Resmi IAPR TC11 sayfası (`http://www.iapr-tc11.org/mediawiki/index.php/ICDAR_2011_Signature_Verification_Competition_(SigComp2011)` ve `https://tc11.cvc.uab.es/datasets/SigComp2011_1`) test anında **zaman aşımına (timeout)** uğramaktadır.
  * **Anında indirilebilir Kaggle aynası (Dutch alt kümesi):** `https://www.kaggle.com/datasets/robinreni/signature-verification-dataset` (`200 OK`, API slug: `robinreni/signature-verification-dataset`, sıkıştırılmış ~600 MiB / dosya listesi ~300 MiB).
  * *Klasör/Dosya Kalıbı (doğrulandı):* `sign_data/sign_data/test/049/01_049.png` ve `049_forg/01_0114049.PNG` (yazar klasörü ve `<yazar>_forg` klasörü; uzantıların `.png` ve `.PNG` **büyük/küçük harf karma** olduğuna dikkat edilmelidir!).
  * *Ölü Link Uyarısı:* Bazı kaynaklarda geçen `kaiquanmah/icdar2011-nl-cn-signatures` Kaggle bağlantısı **404** döndürmektedir.
* **Lisans / Koşul:** Kaggle'da `CC0: Public Domain` etiketli; orijinal yarışma verisi akademik benchmark kapsamındadır.
* **Projedeki Önerilen Rolü:**
  * **İkinci bağımsız Latin sıfır-atış dış test seti** (CEDAR'a ek olarak 64 yeni Latin yazarı üzerinde EER ölçümü) **VEYA**
  * **Domain adaptation / çok-dilli eğitim:** BHSig260'a eklenerek modelin Latin vuruş geometrisine adapte edilmesi (bu durumda dış test için CEDAR tamamen dokunulmadan tutulmalıdır).

### 3.2. GPDS-Synthetic (`GPDSsyntheticSignature` / `GPDSsyntheticOnLineOffLineSignature`) ve GPDS-960 / GPDS-150
* **Yazı Türü:** **Latin** (Batı/İspanyol imza dinamiklerinden sentezlenmiş; grubun ayrıca ayrı Bengalce/Devanagari sentetik setleri de vardır).
* **Yazar ve Gerçek/Sahte Sayıları:**
  * **GPDSsyntheticSignature (Offline):** **4.000** sentetik yazar × (24 gerçek + 30 sahte) = **216.000** imza.
  * **GPDSsyntheticOnLineOffLineSignature:** **10.000** sentetik yazar × (24 gerçek + 30 sahte) = **540.000** imza.
  * *(Not: Orijinal gerçek veri seti **GPDS-960**, resmi ULPGC sayfasındaki duyuruya göre **AB GDPR 2016/679** nedeniyle kalıcı olarak **yayından kaldırılmıştır**.)*
* **Erişim Kolaylığı:**
  * **Resmi Kaynak (`https://www.gpds.ulpgc.es/downloadnew/download.htm`, `200 OK`):** Anında indirilemez. Resmi lisans sözleşmesinin doldurulup **öğretim üyesi / yetkili araştırmacı tarafından imzalanması** ve PDF taramasının `gpds@gi.ulpgc.es` adresine e-posta ile gönderilip onay beklenmesi gerekir.
  * **Resmi Olmayan Kaggle Alt Kümesi:** `https://www.kaggle.com/datasets/adeelajmal/gpds-1150` (`200 OK`, ~217 MiB, 150 yazarlık eski GPDS-150 kesiti). Ancak dosya adları `New folder (10)/test/1/forge/cf-001-17 (Copy).jpg` gibi bozuk/kopya etiketlidir ve GDPR nedeniyle kaldırılan orijinal GPDS'in izinsiz aynası olduğundan lisansı `"Unknown"` durumundadır.
* **Lisans / Koşul:** Yalnızca ticari olmayan akademik araştırma (imzalı kurumsal sözleşme şartlı).
* **Projedeki Önerilen Rolü:** Akademik danışman imzasıyla resmi onay alınırsa **büyük ölçekli Latin ön-eğitimi (pre-training) / sentetik veri artırımı** için en güçlü kaynaktır. Kısa sprintlerde onay bekleme süresi nedeniyle başlangıç hattına konulmamalıdır.

### 3.3. MCYT-75 (`MCYT-SignatureOff-75`)
* **Yazı Türü:** **Latin** (İspanyol imza korpusu — BiDA Lab / ATVS, UAM Madrid).
* **Yazar ve Gerçek/Sahte Sayıları:** **75 yazar** × (15 gerçek + 15 nitelikli sahte) = **2.250** görüntü (600 dpi).
* **Erişim Kolaylığı:** **Form + Onay Gerekir.** `https://bidalab.eps.uam.es/` (`200 OK`) üzerinden lisans sözleşmesi indirilip kadrolu öğretim üyesi imzasıyla `atvs@uam.es` adresine gönderilmeli, ardından gelen kullanıcı adı/parola ile indirilmelidir.
* **Lisans / Koşul:** Ticari olmayan akademik araştırma (yazılı lisans anlaşması).
* **Projedeki Önerilen Rolü:** Resmi erişim alınırsa **Latin dış test (benchmark)** seti.

### 3.4. UTSig (University of Tehran Persian Offline Signature Dataset)
* **Yazı Türü:** **Farsça / Arap alfabesi (Persian)** — Latin değildir.
* **Yazar ve Gerçek/Sahte Sayıları:** **115 yazar** × (27 gerçek + 3 ters el + 42 nitelikli/basit sahte) = **8.280** görüntü (8-bit gri TIFF, 600 dpi).
* **Erişim Kolaylığı:**
  * Resmi lab sayfası (`http://mlcm.ut.ac.ir/Datasets.html`) test anında **zaman aşımına** uğramaktadır.
  * **Anında indirilebilir Kaggle aynaları:** `sinjinir1999/utsignature-verification` (~261 MB) ve `ahmedos13/utsig-dataset` (~272 MB) (her ikisi de API'de doğrulandı; örn. `UTSig/Forgery/Opposite Hand/1/1.tif`).
* **Lisans / Koşul:** Akademik/ticari olmayan araştırma (Soleimani et al., arXiv:1603.03235); Kaggle'da lisans `"Unknown"`.
* **Projedeki Önerilen Rolü:** Latin açığını kapatmaz; ancak BHSig260 ile birlikte **çok-alfabeli (cross-script) eğitim veya ters-el/kalın-kalem sağlamlık testi** için ek kaynak olabilir.

### 3.5. Diğer Kaggle ve Açık İmza Veri Setleri
* **COMPTECH2022 / Toloka (`tienen/handwritten-signature-verification`):**
  * **Yazı Türü:** Kitle kaynaklı / karma (büyük olasılıkla Kiril/Latin ağırlıklı — **Doğrulanmalı**).
  * **Sayılar:** Kaggle v8 denetimine göre **2.913 gerçek + 2.735 sahte = 5.648** imza kırpımı (~2.1 GiB), 524 kaynak sayfa klasörü.
  * **Lisans ve Erişim:** Kaggle'dan doğrudan indirilebilir, **CC0: Public Domain**.
  * **Kritik Uyarı:** Yayıncı notuna göre 524 klasör **doğrulanmış benzersiz yazar kimliği değildir** (`assignments_07-02-2022.tsv` eşleştirmesi doğrulanmadan writer-independent çift oluşturma için kullanılmamalıdır).
* **`divyanshrai/handwritten-signatures` (Kaggle):**
  * **Yazı Türü:** Latin (NFI tarzı dosya adlandırması: `NFI-00602023`, `Dataset_Signature_Final/Dataset/dataset1/forge/...`).
  * **Sayılar:** Kaggle açıklamasına göre **30 yazar** × (5 gerçek + 5 sahte) = **300** görüntü (~196–388 MB).
  * **Lisans / Durum:** `"Unknown"` ve kaynak `"Unknown Source"` olarak belirtilmiş; muhtemelen ICDAR 2009 / NFI (SigComp2009: orijinalde 100 gerçek yazar × 12 gerçek + 33 sahteci × 6 sahte/imza) türevidir. Köken belirsizliği nedeniyle ana veri seti olarak **önerilmez**.
* **Brazilian PUC-PR:**
  * **Yazı Türü:** **Latin** (Brezilya, literatürde 60+108 = 168 yazar).
  * **Erişim:** Ham görüntüler için **açık indirme linki yoktur**; PUC-PR'dan doğrudan akademik talep gerekir (yalnızca `luizgh/sigver_wiwd` GitHub reposunda ön-çıkarılmış `.mat` öznitelikleri yer alır).

---

## 4. Özet Karşılaştırma Tablosu

| Veri Seti | Yazı / Alfabe | Yazar Sayısı | Gerçek / Sahte (Yazar Başına) | Toplam Görüntü | Erişim Kolaylığı | Lisans / Koşul | Projedeki Önerilen Rolü |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **BHSig260** (Bengali + Hindi) | Bengalce + Hintçe | 260 (100+160) | 24 gerçek + 30 sahte | 14.040 | **Hemen** (Kaggle / `gdown`) | Akademik / Ticari Olmayan | **Ana eğitim + içiçe test** |
| **CEDAR** | **Latin** | 55 | 24 gerçek + 24 sahte | 2.640 | **Hemen** (GitHub `.zip` / Kaggle) | Akademik / Ticari Olmayan | **Smoke-test + Sıfır-atış Latin dış test** |
| **ICDAR 2011 SigComp** (`robinreni` Dutch) | **Latin** (Hollandaca) | 64 (10+54) | Değişken (toplam 362 + 1.932) | 2.294 (Dutch) | **Hemen** (Kaggle `robinreni`) | CC0 (Kaggle) / Akademik | **2. Latin dış test** veya **Domain Adaptation** |
| **GPDS-Synthetic** | **Latin** (Sentetik) | 4.000 / 10.000 | 24 gerçek + 30 sahte | 216.000 / 540.000 | **Form + Öğretim Üyesi İmzası** | Akademik (Sözleşmeli) | Onay alınırsa **Latin pre-training** |
| **MCYT-75** | **Latin** (İspanyolca) | 75 | 15 gerçek + 15 sahte | 2.250 | **Form + Öğretim Üyesi İmzası** | Akademik (Sözleşmeli) | Onay alınırsa **Latin benchmark** |
| **UTSig** | Farsça | 115 | 27 gerçek + 3 ters el + 42 sahte | 8.280 | **Hemen** (Kaggle aynaları) | Akademik (`Unknown` etiket) | Çok-alfabeli sağlamlık testi |
| **COMPTECH2022** (`tienen`) | Karma (**Doğrulanmalı**) | Belirsiz (524 sayfa) | 2.913 gerçek + 2.735 sahte | 5.648 | **Hemen** (Kaggle) | CC0: Public Domain | Metadata çözülmeden önerilmez |
| **Brazilian PUC-PR** | **Latin** | ~168 | Değişken (gerçek + random/simple/skilled) | — | **Kapalı / E-posta Talebi** | Akademik Talep | Yalnızca ham görsel onayı alınırsa |

---

## 5. Önerilen İndirme ve Colab Hazırlık Stratejisi

Ekibin Colab'da beklemeden, yeniden üretilebilir ve writer-independent sızıntısı (data leakage) olmadan ilerlemesi için **3 aşamalı kurulum** önerilir:

1. **Aşama 1 — Hızlı Smoke-Test (API Anahtarsız, < 1 dk):**
   * `nikostsagk/signature-verification` GitHub Release üzerinden `cedar_dataset.zip` dosyasını `curl -L` ile indirerek veri yükleyici (DataLoader), çift üretimi (genuine-genuine / genuine-forged) ve eğitim döngüsünü doğrulayın.
2. **Aşama 2 — Ana Eğitim Paketi (Kaggle API ile Tek Komut):**
   * `kaggle datasets download -d ishanikathuria/handwritten-signature-datasets` ile **BHSig260 (Bengali + Hindi)** ve **CEDAR**'ı tek seferde indirin (Kaggle token yoksa `gdown 0B29vNACcjvzVc1RfVkg5dUh2b1E` ile resmi `BHSig260.zip` alın).
   * **Yazar Bölünmesi Kuralı:** `writer_id` bazlı katı ayrım yapın (örn. BHSig260'ın 260 yazarının 200'ü train, 30'u val, 30'u test). Aynı yazar hiçbir koşulda train ve val/test'te yer almamalıdır.
3. **Aşama 3 — Latin Genelleme Açığını Kapatma (`robinreni` ICDAR11-Dutch):**
   * `kaggle datasets download -d robinreni/signature-verification-dataset` ile 64 Latin yazarlı ICDAR 2011 Dutch kümesini indirin.
   * **Önerilen Deney Protokolü:**
     * *Baz Çizgi (Zero-Shot):* Yalnızca BHSig260 ile eğitip **CEDAR (55 Latin)** ve **ICDAR11-Dutch (64 Latin)** üzerinde ayrı ayrı EER / ROC-AUC ölçün.
     * *Latin Domain Adaptation:* BHSig260 eğitim setine **ICDAR11-Dutch** yazarlarını (veya yalnız `train` yazarlarını) ekleyip fine-tune edin; ardından **CEDAR'ı %100 dokunulmamış (unseen) Latin dış test** olarak koruyun.
   * *(Uzun Vadeli Opsiyon)*: Proje akademik danışman üzerinden ilerliyorsa ilk hafta `gpds@gi.ulpgc.es` adresine `GPDSsyntheticSignature` (4.000 Latin yazar) lisans formu gönderin; onay gelirse Latin temsil gücü katlanarak artacaktır.

### Colab Örnek Tek-Hücre Kurulum Şablonu
```bash
# 1. Google Drive / Yerel klasöre Kaggle anahtarını kopyalayın
mkdir -p ~/.kaggle
cp /content/drive/MyDrive/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 2. Ana veri setleri (BHSig260 + CEDAR) ve ek Latin (ICDAR 2011 Dutch)
mkdir -p /content/datasets/{bhsig_cedar,icdar11_dutch}
kaggle datasets download -d ishanikathuria/handwritten-signature-datasets -p /content/datasets/bhsig_cedar --unzip
kaggle datasets download -d robinreni/signature-verification-dataset -p /content/datasets/icdar11_dutch --unzip

# 3. Yapıyı doğrula (Thumbs.db ve büyük/küçük harf .PNG uzantılarına dikkat)
ls -la /content/datasets/bhsig_cedar
ls -la /content/datasets/icdar11_dutch/sign_data
```
