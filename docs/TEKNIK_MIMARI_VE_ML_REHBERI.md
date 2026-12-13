# Teknik Mimari ve Makine Öğrenmesi Rehberi

**Proje:** `signature-ml` — Writer-Independent Offline İmza Doğrulama Sistemi (Faz 1 ve Faz 2 Yol Haritası)  
**Hedef Kitle:** Projeye yeni katılan geliştiriciler, ML mühendisleri ve teknik kararların arkasındaki mantığı uçtan uca kavramak isteyen ekip üyeleri  
**Kapsam:** M0 iskeletinden M6 teslimatına kadar Faz 1 mimarisi ve Faz 2 genişleme önizlemesi

---

## Giriş: Bu Belgeyi Nasıl Okumalı?

Bir makine öğrenmesi (ML) sistemini anlamanın en kötü yolu, yalnızca son konfigürasyon dosyasındaki sayıları ezberlemektir: *"Görüntü boyutu `128×256`, çıktı vektörü `128` boyutlu, kayıp fonksiyonu `semi-hard triplet loss`."* Bu sayılar bağlamından koparıldığında keyfî görünür; oysa her birinin arkasında somut bir mühendislik problemi, elenmiş alternatifler ve bilinçli bir ödünleşim (*trade-off*) vardır.

Bu rehberde projenin her yapı taşını aynı akışla inceleyeceğiz:

> **Önce şu problemle karşılaşıyoruz → Şu seçenekler masada → Şu nedenlerle bunu seçtik.**

---

## 1. Yol Haritası: M0'dan M6'ya Büyük Resim

Proje, riskleri en baştan izole eden ve her aşamada ölçülebilir doğrulama üreten **7 kilometre taşı (M0–M6)** ile kurgulanmıştır; ardından üretim sertleştirmesi ve açıklanabilirlik için **Faz 2** gelir:

| Aşama | Odak | Temel Çıktı ve Amaç |
| :--- | :--- | :--- |
| **M0 — İskelet ve Determinizm** | Repo standardı, bağımlılık ayrımı, rastgelelik kontrolü | `pyproject.toml`, `requirements.txt` (Colab/CUDA) ve `requirements-local.txt` (yerel CPU), `ruff` + `pytest` + `pre-commit`, sabit seed altyapısı |
| **M1 — Veri Manifesti ve CV Bölme** | BHSig260 + CEDAR tarama, yazar bazlı tabakalı bölme | Yazar sızıntısı olmayan 5-fold CV manifesti, sıfır-atış dış test seti ve hızlı doğrulama için *smoke-test* alt kümesi |
| **M2 — Ön İşleme ve Önbellek** | Gölge temizleme, maskelenmiş gri ton, dikdörtgen boyutlandırma | `img / blur` tabanlı arka plan düzeltmesi, `128×256` en-boy oranı korumalı çerçeveleme, parametre hash'li önbellek |
| **M3 — Eğitimsiz Baseline ve Değerlendirme Motoru** | Boru hattı doğrulama (*sanity check*) ve alt sınır ölçümü | Pretrained ImageNet `ResNet18` ile sıfır-eğitim EER/ROC-AUC ölçümü, tekrarlı $k$-referans protokolü |
| **M4 — Metric Learning Eğitimi** | Temsil uzayını imza ayırt etmeye uyarlama | `P×K+M` batch örneklemesi, *semi-hard triplet loss* vs *cosine contrastive loss*, AMP ve `--resume` checkpoint mekanizması |
| **M5 — Kalibrasyon ve Karar Motoru** | Kullanıcı profilleme, istatistiksel düzenlileştirme ve eşikleme | $v_{\text{ref}}$, $d_{\text{intra}}$, küçük $k$ için *shrinkage* ($\alpha$), 3'lü karar (`ACCEPT` / `REVIEW` / `REJECT`) ve `calibration.json` |
| **M6 — Uygulama ve Paketleme** | CPU çıkarım arayüzü ve tekrarlanabilir teslimat | Streamlit tabanlı demo/doğrulama arayüzü, uçtan uca testler ve donmuş konfigürasyonlar |
| **Faz 2 — Üretim ve Açıklanabilirlik** | Hizalama, görsel karar destek, kalite kapısı ve hızlandırma | ECC hizalama, *feature-map* fark haritası, *quality gate*, ONNX dışa aktarımı ve *preprocess parity* |

Bu aşamalı yapı tesadüfi değildir. Örneğin M3'te modeli hiç eğitmeden ölçüm almak, M4'teki eğitim döngüsünü yazmadan önce veri bölme, önbellek ve skorlama motorundaki hataları ortaya çıkarır.

---

## 2. Temel Mimari Kararlar: Neden Writer-Independent, Offline ve CPU Çıkarım?

### 2.1 Writer-Dependent vs. Writer-Independent Yaklaşım

**Problem:** Sisteme yeni bir kullanıcı (imza sahibi) eklendiğinde modelin nasıl davranacağı mimarinin kaderini belirler.

**Seçenekler:**
1. **Writer-Dependent (Yazara Bağımlı):** Her kullanıcı için ayrı bir sınıflandırıcı veya özel model başlığı eğitilir. Kullanıcı sayısı $N$ arttıkça $N$ adet model yönetmek gerekir ve yeni kullanıcı kaydında model eğitimi şarttır.
2. **Writer-Independent (Yazardan Bağımsız):** Tek bir evrensel derin metrik öğrenme modeli, tüm yazarlar için geçerli bir *benzerlik uzayı* öğrenir. Yeni bir kullanıcı geldiğinde model yeniden eğitilmez; yalnızca o kullanıcının 3–5 adet referans imzasından vektör özeti çıkarılır.

**Neden Writer-Independent seçildi?**
Gerçek dünyada banka şubesinde, sözleşme onayında veya kurumsal belge akışında yeni kayıt olan bir müşteriden 50 imza toplayıp GPU üzerinde model eğitmek mümkün değildir. Yazardan bağımsız mimari, **tek modelle sınırsız kullanıcıya** ölçeklenir ve yalnızca birkaç referans imzayla *cold-start* (soğuk başlangıç) problemini çözer.

### 2.2 Online vs. Offline İmza Doğrulama

**Problem:** İmza verisini hangi kanaldan alacağız?

**Seçenekler:**
1. **Online (Dinamik):** Grafik tablet veya dijital kalem üzerinden zaman serisi $(x_t, y_t, \text{basınç}_t, \text{hız}_t)$ toplanır.
2. **Offline (Statik):** Kâğıda atılmış, taranmış veya fotoğraflanmış 2 boyutlu imza görüntüsü işlenir.

**Neden Offline seçildi?**
Mevcut belge iş akışlarının (ıslak imzalı sözleşmeler, dekontlar, arşivlenmiş formlar, kimlik belgeleri) ezici çoğunluğu yalnızca statik görüntü sağlar. Offline çözüm hem geçmiş arşivlere hem de tarayıcı/kamera kaynaklı güncel belgelere doğrudan uygulanabilir; üstelik dinamik sinyaller olmadığı için problem algoritmik olarak daha zorlayıcı olsa da gerçek dünya karşılığı çok daha geniştir.

### 2.3 GPU Eğitimi + CPU Çıkarım Ayrımı

**Problem:** Donanım bağımlılığını en aza indirirken eğitim hızından ödün vermemek.

**Seçenekler:**
1. Her ortamda CUDA GPU zorunluluğu.
2. **Asimetrik donanım stratejisi:** Eğitimde (M4) Colab/GPU üzerinde hızlı yineleme, çıkarımda (*inference*) standart sunucu veya masaüstü CPU üzerinde düşük gecikmeli çalışma.

**Neden bu strateji seçildi?**
`requirements.txt` (Colab CUDA ortamıyla uyumlu temel paketler) ve `requirements-local.txt` (yerel CPU PyTorch + `pytest` + `ruff` + `pre-commit` geliştirme araçları) ayrımı bu yüzden yapılmıştır. Eğitim tek seferlik veya seyrek yapılan bir süreçtir; çıkarım ise her imza sorgusunda çalışır. `ResNet18` gibi hafif bir omurga CPU üzerinde tek bir sorguyu milisaniyeler mertebesinde işleyebilir, böylece canlı ortamda pahalı GPU maliyetine gerek kalmaz.

---

## 3. Veri Stratejisi: BHSig260, CEDAR ve Sızıntısız Bölme

### 3.1 Veri Seti Seçimi ve Rolleri

**Problem:** Tek bir küçük veri setiyle hem eğitim hem değerlendirme yapıldığında model, veri setinin tarayıcı gürültüsünü ve kağıt dokusunu ezberleyebilir; dış dünyada karşılaştığı ilk farklı kâğıtta çöker.

**Seçenekler ve Rol Dağılımı:**
- **BHSig260 (Ana Eğitim ve Çapraz Doğrulama Veri Seti):** Bengalce (100 yazar) ve Hintçe (160 yazar) olmak üzere toplam **260 yazardan** oluşur. Her yazar için **24 gerçek** (*genuine*) ve **30 usta taklit** (*skilled forgery*) imza bulunur. Yazar sayısının yüksekliği ve taklitçi çeşitliliği, modelin genel imza geometrisini öğrenmesi için güçlü bir taban sağlar.
- **CEDAR (Sıfır-Atış Dış Test Seti):** 55 yazardan (her yazar için 24 gerçek + 24 usta taklit) oluşan, farklı dönem/tarayıcı/alfabe özelliklerine sahip bağımsız bir veri setidir. Eğitim ve eşik seçimi süreçlerine **hiç sokulmaz**; yalnızca modelin hiç görmediği bir alana (*domain shift*) nasıl genellediğini ölçmek için sıfır-atış (*zero-shot*) dış test olarak kullanılır.
- **Smoke-Test Alt Kümesi:** Tüm veri setini çalıştırmadan önce kod değişikliklerinin uçtan uca kırılmadığını saniyeler içinde doğrulamak için ayrılmış küçük, deterministik alt kümedir.

### 3.2 Yazar Bazlı Tabakalı Bölme ve 5-Fold Çapraz Doğrulama

**Problem:** Görüntüleri rastgele %80 eğitim / %20 test diye bölmek neden ölümcül bir hatadır?

Diyelim ki Ahmet'in 24 gerçek ve 30 taklit imzasının 19 gerçek + 24 taklidi eğitim setine, kalan 5 gerçek + 6 taklidi test setine düştü. Model bu durumda *"iki imza aynı kişiye mi ait?"* sorusunu öğrenmek yerine *"Ahmet'in imzasını tanı, geri kalanı taklittir"* ezberine kayar. Test setinde Ahmet'i görünce harika skor üretir; ancak üretimde sisteme ilk kez giren Ayşe'de başarısız olur.

**Çözüm:** **Yazar bazlı ayrık bölme (*writer-disjoint split*)** ve **5-fold çapraz doğrulama (CV)**.

1. **Katı Yazar İzolasyonu:** Bir yazarın tüm gerçek ve taklit imzaları tek bir atomik birim olarak ele alınır ve **yalnızca tek bir fold'a** atanır. Eğitim kümesindeki hiçbir yazar validation veya test kümesinde yer almaz.
2. **Tabakalı (*Stratified*) Dağılım:** BHSig260 iki farklı alt gruptan (Bengalce: 100 yazar, Hintçe: 160 yazar) oluştuğu için her fold'a bu iki dil/alt küme oranı korunarak yazar dağıtılır. Böylece bir fold tesadüfen sadece Bengalce ağırlıklı kalmaz.
3. **Neden 5-Fold CV?** Tek bir train/val/test bölmesi şansa bağlı iyimser veya kötümser sonuç verebilir. 5-fold CV ile modelin farklı yazar alt kümelerindeki kararlılığı (ortalama ve standart sapma) ölçülür; hiperparametre seçimi tek bir şanslı bölmeye kilitlenmez.

### 3.3 Veri Sızıntısı (*Data Leakage*) Nerelerde Oluşur ve Nasıl Önlenir?

| Sızıntı Kaynağı | Nasıl Oluşur? | Projede Nasıl Önlenir? |
| :--- | :--- | :--- |
| **Görüntü düzeyi bölme** | Aynı yazarın farklı imzalarının train ve val/test'e dağılması | M1 manifestinde yazar ID bazlı deterministik atama |
| **Test setinden eşik ayarı** | ROC/EER eğrisine bakıp eşiği test kümesinde seçmek | Eşik ve kalibrasyon yalnızca validation fold'unda belirlenir |
| **Küresel istatistik sızıntısı** | `d_global` veya normalizasyon istatistiklerini tüm veriyle hesaplamak | Tüm istatistikler yalnızca eğitim/validation alt kümesinden türetilir |
| **Referans–Sorgu karışması** | Doğrulama sırasında sorgulanan gerçek imzanın referans setinde de bulunması | Tekrarlı $k$-referans örneklemesinde referans ve sorgu indeksleri kesin ayrılır |
| **Veri setleri arası tekrar** | Aynı ham dosyanın veya türevinin iki farklı yerde görünmesi | Manifest aşamasında dosya yolu + içerik hash kontrolü; `tests/test_splits_leakage.py` |

---

## 4. Ön İşleme Mimarisi: Görüntüyü Modele Hazırlamak (`src/preprocess.py`)

### 4.1 Neden İkili (Binary) Değil Maskelenmiş Gri Ton (`img / blur`)?

**Problem:** Taranmış imza görüntüleri farklı kağıt renkleri, tarayıcı gölgeleri, kat izleri ve değişken aydınlatma içerir. Bunları temizlerken imzanın özünü kaybetmemek gerekir.

**Seçenekler:**
1. **Sert İkili Eşikleme (*Otsu / Binary Thresholding*):** Her piksel yalnızca `0` (mürekkep) veya `255` (kağıt) yapılır.
2. **Maskelenmiş Gri Ton (*Background Division + Sauvola Maskeli Gri Ton*):** Orijinal gri ton görüntü (`img`), geniş çekirdekli Gaussian bulanıklaştırma (`illumination_blur_sigma: 25`) ile bölünerek aydınlatma eğimi düzeltilir (`img / blur`); ardından arka plan maskesi (ör. `sauvola_window: 25`, `sauvola_k: 0.2` ve küçük leke temizliği `min_component_area: 15`) yalnızca **hangi piksellerin kağıt olduğunu** belirlemek için kullanılır. Arka plan pikselleri `pad_value: 255` (temiz beyaz) yapılırken, mürekkep maskesi içindeki piksellerin kendi orijinal/normalize gri ton yoğunluğu korunur.

**Neden Maskelenmiş Gri Ton Seçildi?**
Gerçek bir imza ile usta bir taklidi ayıran en kritik ipuçlarından biri **kalem basıncı dinamiği ve çizgi akıcılığıdır**. Bir taklitçi şekli kopyalarken sıkça duraksar, kalemi yavaşlatır veya farklı basınç uygular; bu da çizgi kenarlarında ve yoğunluğunda ince gri ton değişimleri bırakır. İkili eşikleme tüm bu yoğunluk bilgisini yok eder, ince kılcal bitiş çizgilerini kırpar ve kopukluk yaratır. `img / blur` ise sarılaşmış kâğıdı ve gölge gradyanını matematiksel olarak söndürürken kalem darbesinin yoğunluk dokusunu eksiksiz saklar.

### 4.2 Neden Kare `224×224` Değil Dikdörtgen `128×256`?

**Problem:** Standart ImageNet omurgaları genellikle `224×224` kare girdiyle örneklenir. İmza görüntülerini doğrudan `224×224`'e zorlamak neye mal olur?

**Seçenekler:**
1. **Doğrudan `224×224`'e esnetme (*Squashing*):** Geniş bir imza yatayda sıkışır, dikeyde uzar; eğim açıları ve orantılar bozulur.
2. **Kare tuvalde padding (`224×224`):** İmzalar tipik olarak yatay dikdörtgendir (genişlik ≈ 2× yükseklik). Kare tuvalin üst ve alt yarısı devasa boş beyaz piksellerle dolar; konvolüsyon işlemlerinin yarısı boşluk işler.
3. **Dikdörtgen `128×256` (`target_height: 128`, `target_width: 256`) + Aspect-Ratio Korumalı Resize & Pad:** Önce imzanın *bounding box* (etkin mürekkep alanı) bulunur, küçük bir güvenlik payı eklenir; ardından orijinal en-boy oranı bozulmadan `128×256` çerçevesine sığacak şekilde ölçeklenir ve eksik kenarlar arka plan rengiyle (`pad_value: 255`) dengeli doldurulur (*letterbox padding*).

**Neden `128×256` seçildi?**
İmza veri dağılımının doğal en-boy oranına uyar. Hem geometrik açıları (harf eğimi, uzanım oranı) sıfır bozulmayla korur hem de hesaplama bütçesini boş beyaz piksellere harcamaz. `ResNet18` küresel ortalama havuzlama (*Global Average Pooling*) kullandığı için `128×256` tensörünü ek hiçbir mimari kırılma olmadan doğal biçimde kabul eder.

### 4.3 Neden Önbellek (*Cache*) ve Parametre Hash'i?

**Problem:** `img / blur`, Sauvola maskesi, küçük bileşen temizliği, sıkı *bounding box* kırpma ve en-boy korumalı yeniden boyutlandırma CPU üzerinde ciddi zaman alır. 30 epoch'luk eğitimde aynı ham PNG'leri her epoch'ta yeniden işlemek eğitimi GPU değil CPU/I/O darboğazına sokar.

**Çözüm ve Güvenlik Kilidi:**
1. **Ön İşleme Önbelleği (`cache/<config_hash>/*.npy`):** Temizlenmiş `128×256` `uint8` görüntüler deterministik bir önbellek dizinine önceden işlenip yazılır; eğitim sırasında doğrudan bellek-dostu `.npy` formatında okunur.
2. **Parametre Hash'i (`Preprocessor.config_hash()`):** Mühendislikte klasik bir hata, ön işleme kodunu veya çekirdek boyutunu değiştirip eski cache'i silmeyi unutmaktır. Bu yüzden ön işleme boru hattının tüm parametreleri (hedef boyut, `illumination_blur_sigma`, `sauvola_window`, `sauvola_k`, `min_component_area`, `pad_value`) kanonik biçimde **SHA-256 hash**'ine dönüştürülür. Cache klasörü bu hash ile adlandırılır ve `calibration.json` / deney özetine kaydedilir. Parametrede tek bir sayı bile değiştiğinde yeni hash otomatik devreye girer; bayat cache sessizce yanlış sonuç üretemez.
3. **`torch` İzolasyonu:** `src/preprocess.py` içinde kesinlikle `torch` import edilmez; eğitim, CPU çıkarımı ve Faz 2 ONNX hattı piksel-birebir aynı saf NumPy/OpenCV ön işleyicisini paylaşır.

---

## 5. Model ve Metric Learning Tasarımı

### 5.1 Neden `ResNet18` Pretrained + 128 Boyutlu L2-Normalize Embedding?

**Problem:** İki imza görüntüsünü karşılaştırmak için sınıflandırma çıktısı ("Bu Ahmet'tir") yerine evrensel bir *mesafe ölçütü* üretmemiz gerekiyor.

**Seçenekler:**
- *Omurga:* Sıfırdan küçük CNN vs `ResNet18` (pretrained) vs `ResNet50` / ViT.
- *Embedding boyutu:* `64`, `128`, `512` boyut.

**Seçim ve Gerekçe:**
1. **ImageNet Pretrained `ResNet18`:** İlk konvolüsyon katmanları kenar, köşe, eğrilik ve yönlü doku filtrelerini zaten öğrenmiş olarak gelir; BHSig260 gibi orta ölçekli bir veri setinde sıfırdan eğitilen bir ağa kıyasla hem çok daha hızlı yakınsar hem aşırı öğrenmeye (*overfitting*) daha dirençlidir. ~11M parametre boyutuyla `ResNet50` veya ViT'e göre CPU çıkarımında çok daha hızlıdır ve Colab GPU'sunda yüksek batch/epoch denemelerine imkân tanır.
2. **128 Boyutlu Embedding Başlığı:** Son `fc` katmanı kaldırılıp `512 → 128` projeksiyon başlığı (doğrusal/projeksiyon katmanı) eklenir. `128` boyut, ince üslup farklarını kodlayacak kadar zenginken küçük $k$ (3–5) referansla ortalama alırken "boyutsallık lanetine" (*curse of dimensionality*) kurban gitmeyecek kadar kompakttır.
3. **L2 Normalizasyon:** Çıktı vektörü $\mathbf{e} \in \mathbb{R}^{128}$, $\mathbf{v} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2}$ dönüşümüyle birim hiperküre ($S^{127}$) üzerine yansıtılır. Bunun iki kritik sonucu vardır:
   - Tüm imzalar aynı ölçekte yaşar; bir imzanın vektör büyüklüğü kontrast/çizgi kalınlığı yüzünden şişip mesafeyi bozamaz.
   - Birim vektörler için Öklid mesafesinin karesi ile kosinüs mesafesi arasında birebir doğrusal ilişki oluşur:

   $$\|\mathbf{u} - \mathbf{v}\|_2^2 = 2 - 2\cos(\mathbf{u}, \mathbf{v}) = 2 \cdot d_{\text{cos}}(\mathbf{u}, \mathbf{v})$$

### 5.2 Eğitimsiz Baseline Neden İlk Ölçüm?

**Problem:** Eğitim scriptini yazıp 30 epoch çalıştırdıktan sonra EER `%12` çıktı diyelim. Bu iyi mi, kötü mü, yoksa ImageNet ağırlıkları zaten `%13` mü veriyordu?

**Karar (M3):** Eğitim döngüsü başlatılmadan önce, yalnızca ImageNet ağırlıklı `ResNet18` omurgası (ve sabit/rastgele projeksiyon veya doğrudan L2-normalize GAP öznitelikleri) ile tüm değerlendirme boru hattı çalıştırılır.

**Neden bu adım atlanmaz?**
- **Alt Sınır (*Lower Bound*):** Eğitimin gerçekten imza-spesifik bilgi öğrenip öğrenmediğini ölçer.
- **Boru Hattı Sağlaması (*Sanity Check*):** Veri yükleyici, label yönü (gerçek=1 / taklit=0), mesafe işareti veya EER hesabında bir terslik varsa daha 1 dakika süren M3 koşusunda yakalanır.
- **Sızıntı Alarmı:** Eğitimsiz bir model bile şüpheli biçimde sıfıra yakın EER veriyorsa veri setinde kopya/sızıntı veya sahte korelasyon (örn. gerçek ve taklitlerin farklı dosya formatı/çözünürlükte olması) vardır.

### 5.3 Neden Rastgele Çiftler Yerine `P×K+M` Batch Örneklemesi?

**Problem:** Klasik veri yükleyici görüntüleri rastgele karıştırır. `batch_size = 64` olduğunda aynı yazara ait iki imzanın aynı batch'e düşme olasılığı bile düşüktür; aynı yazarın hem gerçek hem *usta taklit* imzasının aynı batch'te buluşması ise neredeyse şansa kalır. Model yalnızca farklı yazarları (kolay negatifleri) ayırmayı öğrenir, taklitçilere karşı kör kalır.

**Çözüm: Dengeli Epizodik Batch (`P × K + M`)**
`configs/base.yaml` varsayılanlarıyla her mini-batch şu yapıyla kurulur:
- Batch içine **$P$ adet farklı yazar** (`batch_p: 16`) seçilir.
- Her yazar için **$K$ adet gerçek (*genuine*)** imza (`batch_k: 4`) alınır.
- Her yazar için **$M$ adet usta taklit (*skilled forgery*)** imza (`batch_m: 4`) alınır.
- Toplam batch büyüklüğü: $B = P \times (K + M)$ (varsayılan `16 × (4 + 4) = 128`).

**Neden `P×K+M`?**
Tek bir ileri geçişte (*forward pass*) her çapa (*anchor*) gerçek imza için aynı batch içinde:
1. $K - 1$ adet **pozitif örnek** (aynı yazarın diğer gerçek imzaları),
2. $M$ adet **zor negatif (*skilled forgery*)** (aynı yazarın taklit imzaları),
3. $(P - 1) \times (K + M)$ adet **rastgele negatif** (başka yazarların imzaları) hazır bulunur.

Böylece GPU üzerinde çevrimiçi üçlü/çift madenciliği (*online mining*) yüksek verimle çalışır; model hem farklı yazarları hem de en sinsi taklitleri aynı anda ayırt etmeye zorlanır.

### 5.4 Semi-Hard Triplet Loss vs. Cosine Contrastive Loss

**Problem:** `P×K+M` batch elimizde; peki embedding uzayını hangi kayıp fonksiyonuyla şekillendirmeliyiz?

#### Seçenek A: Online Semi-Hard Triplet Loss
Her $(a, p, n)$ üçlüsü için amaç, çapa ile pozitif arası mesafeyi çapa ile negatif arası mesafeden en az bir $m$ marjı kadar küçük tutmaktır:

$$\mathcal{L}_{\text{triplet}} = \max\big(0,\; d(a, p) - d(a, n) + m\big)$$

Buradaki kritik soru **hangi negatifin ($n$)** seçileceğidir:
- **Easy negatives** ($d(a,n) > d(a,p) + m$): Kayıp `0` çıkar, model hiçbir şey öğrenmez.
- **Hardest negatives** ($d(a,n) < d(a,p)$): Özellikle eğitimin başında, aynı kişinin farklı gerçek imzaları henüz birbirine yaklaşmadan çok agresif bir negatif seçmek tüm vektörleri tek bir noktaya çökertir (*embedding collapse*).
- **Semi-hard negatives** ($d(a,p) < d(a,n) < d(a,p) + m$): Negatif, pozitiften zaten daha uzaktır ama henüz güvenli $m$ sınırının dışına itilmemiştir. Gradyan hem anlamlıdır hem de uzayı çökertmeden kararlı yakınsama sağlar.

#### Seçenek B: Cosine Contrastive Loss
Doğrudan kosinüs benzerliği $s = \cos(\mathbf{u}, \mathbf{v})$ (veya kosinüs mesafesi $d = 1 - s$) üzerinden çift bazlı çalışır: pozitif çiftlerin mesafesini sıfıra (benzerliği 1'e) çeker, negatif çiftleri belirli bir marj sınırının ötesine iter.

**Karşılaştırma ve Tercih Mantığı:**
- **Semi-hard triplet loss**, mutlak mesafe dayatmadığı için yazardan yazara değişen doğal imza genişliğine (*intra-writer variance*) daha esnek uyum sağlar; yalnızca *"gerçek, taklitten en az $m$ kadar daha yakın olsun"* sıralamasını korur.
- **Cosine contrastive loss**, üretilecek ham benzerlik skorlarının belirli bir eşik bandına oturmasını kolaylaştırır ve negatif/pozitif çift dengesinin doğrudan ağırlıklandırılmasına izin verir.
- Bu projede ana omurga stratejisi olarak **online semi-hard triplet loss** (`margin: 0.2`) ve alternatif olarak **cosine contrastive loss** (`margin: 0.5`) `src/losses.py` altında aynı validation protokolüyle kıyaslanır; nihai seçimi validation EER ve kalibrasyon ayrışması belirler.

### 5.5 AMP ve `--resume` Stratejisi

**Problem 1 (Hız ve Bellek):** `P×K+M` batch'ler büyüdüğünde FP32 eğitim Colab GPU belleğini zorlar ve epoch süresini uzatır.  
**Çözüm:** **AMP (*Automatic Mixed Precision*)**. Konvolüsyon katmanları FP16/BF16 ile ~1.5–2× hızlı ve yarı VRAM ile çalışırken, L2 normalizasyon ve triplet/cosine loss hesabı sayısal taşma ve hassasiyet kaybını önlemek için FP32'de tutulur.

**Problem 2 (Oturum Kesintileri):** Bulut GPU ortamları (örn. Colab) zaman aşımı veya bağlantı kopması nedeniyle eğitimin ortasında kapanabilir.  
**Çözüm:** **`--resume` Checkpoint Stratejisi.** Her epoch sonunda (ve en iyi validation EER görüldüğünde) yalnızca model ağırlıkları değil, `optimizer.state_dict()`, `scheduler.state_dict()`, `epoch`, `best_metric` ve mümkünse RNG (*random number generator*) durumu tek bir `.pt` checkpoint dosyasına kaydedilir. `--resume` bayrağıyla yeniden başlatıldığında eğitim learning rate takvimini sıfırlamadan, tam kaldığı epoch'tan devam eder.

---

## 6. Değerlendirme, Skorlama ve Kalibrasyon (M5)

### 6.1 Metrikler: FAR, FRR, ROC-AUC ve EER (Global vs. Kullanıcı-Bazlı)

Bir imza doğrulama sistemi iki zıt hata yapar:
- **FAR (*False Acceptance Rate* — Yanlış Kabul Oranı):** Sahte bir imzayı yanlışlıkla gerçek diye kabul etme oranı (Güvenlik riski).
- **FRR (*False Rejection Rate* — Yanlış Red Oranı):** Gerçek sahibinin imzasını yanlışlıkla sahte diye reddetme oranı (Kullanıcı deneyimi kaybı).

Eşik ($\tau$) sıkılaştıkça FAR düşer ama FRR yükselir; gevşetildikçe FRR düşer ama FAR yükselir.
- **EER (*Equal Error Rate*):** $\text{FAR}(\tau^*) = \text{FRR}(\tau^*)$ olduğu denge noktasındaki hata oranıdır. Tek bir sayıyla modelin ayırt ediciliğini özetler (düşük EER = daha iyi).
- **ROC-AUC:** Tüm olası eşiklerde Doğru Kabul Oranı ($1 - \text{FRR}$) ile Yanlış Kabul Oranı ($\text{FAR}$) eğrisinin altında kalan alandır (1.0'a yakın olması eşikten bağımsız güçlü sıralama yeteneği gösterir).

**Global EER vs. Kullanıcı-Bazlı (*User-Specific*) EER Ayrımı:**
- **Kullanıcı-Bazlı EER:** Her yazar için kendi en iyi eşiği arkadan seçilerek hesaplanır. Yazarların imza doğası arasındaki farkı anlamak için faydalıdır; ancak gerçek üretimde yeni gelen bir kullanıcının optimal eşiğini önceden bilmek mümkün olmadığı için **iyimser bir üst sınır** verir.
- **Global EER:** Tüm kullanıcıların çiftleri tek havuzda toplanır ve **tek bir küresel eşik** üzerinden hesaplanır. Gerçek dünya dağıtımını temsil eden birincil kıyaslama metriğimiz budur.

### 6.2 Neden Eşik Yalnızca Validation Kümesinde Seçilir?

Eşiği test kümesine bakarak seçmek, sınava girdikten sonra geçme notunu kendi puanına göre belirlemeye benzer. Test kümesi yalnızca **donmuş (*frozen*)** bir model ve **donmuş** bir eşikle bir kez ölçüm almak içindir. Bu yüzden:
1. Eşik ve kalibrasyon parametreleri **yalnızca validation fold'unda** optimize edilir.
2. Seçilen eşik dondurulur ve test fold'unda (ve dış CEDAR setinde) hiçbir değişiklik yapılmadan raporlanır.

### 6.3 Tekrarlı $k$-Referans Örneklemesi (*Repeated k-Shot Protocol*)

**Problem:** Üretimde bir kullanıcının sisteme kayıtlı sadece $k \in \{3, 5\}$ referans imzası vardır (`k_refs: [3, 5]`). Değerlendirme sırasında tek bir rastgele 3 imza seçip test edersek, şans eseri o gün çok temiz atılmış 3 imza gelebilir (veya tam tersi çok bozuk 3 imza gelebilir); sonuç gürültülü olur.

**Çözüm:** Her test yazarı için $k$ adet referans seçimi deterministik seed'lerle $R$ kez (`n_repeats: 30`) yinelenir; kalan gerçek imzalar ve taklit imzalar bu $k$ referansa karşı sorgulanır. Sonuçlar **ortalama $\pm$ standart sapma** olarak raporlanır. Böylece hem $k$ arttıkça hatanın ne kadar düştüğü görülür hem de modelin referans seçimine duyarlılığı ölçülür.

### 6.4 Referans Merkezi ($v_{\text{ref}}$), $d_{\text{intra}}$ ve Küçük $k$'da Shrinkage ($\alpha$) Matematiği

Sorgu imzasının vektörü $\mathbf{q}$ ile kullanıcının $k$ adet L2-normalize referans vektörü $\{\mathbf{r}_1, \dots, \mathbf{r}_k\}$ elimizde olsun.

#### Adım 1: Referans Merkezi ($v_{\text{ref}}$)
Tek tek her referansa bakmak yerine, kullanıcının imza "merkezini" (*centroid*) çıkarırız:

$$\bar{\mathbf{r}} = \frac{1}{k}\sum_{i=1}^{k} \mathbf{r}_i, \qquad \mathbf{v}_{\text{ref}} = \frac{\bar{\mathbf{r}}}{\|\bar{\mathbf{r}}\|_2}$$

Merkezi tekrar L2-normalize etmek önemlidir; çünkü birbirinden farklı birkaç vektörün ortalamasının uzunluğu 1'den küçük olur. Birim küreye geri projeksiyon, $\mathbf{v}_{\text{ref}}$'i saf yön temsiline döndürür. Sorgunun merkeze ham kosinüs mesafesi:

$$d_{\text{raw}}(\mathbf{q}) = 1 - \mathbf{q}^\top \mathbf{v}_{\text{ref}}$$

(İleri skorlama modlarında `score_mode: "hybrid"` ile merkez mesafesi tekil referans mesafeleriyle birleştirilebilir.)

#### Adım 2: Yazar-İçi Tutarlılık ($d_{\text{intra}}$)
Bazı insanların imzası neredeyse matbaa klişesi gibi birbirinin kopyasıdır; bazılarınınki ise her seferinde doğal olarak biraz daha geniş salınır. Eğer her iki kişiye de aynı ham mesafe eşiğini uygularsak, eli değişken olan gerçek kullanıcı sıkça yanlış red (FRR) yer; eli çok sabit olan kişinin taklitçisi ise rahatça içeri sızabilir (FAR).

Bu yüzden kullanıcının kendi referansları arasındaki iç dağılımı ($d_{\text{intra}}$) ölçeriz (örneğin referansların merkeze ortalama kosinüs mesafesi veya referans çiftleri arası ortalama mesafe):

$$d_{\text{intra, user}} = \frac{1}{k}\sum_{i=1}^{k} \big(1 - \mathbf{r}_i^\top \mathbf{v}_{\text{ref}}\big)$$

#### Adım 3: Küçük $k$ Tuzağı ve Shrinkage ($\alpha$)
**Problem:** $k = 3$ olduğunda $d_{\text{intra, user}}$ yalnızca 3 noktadan tahmin edilen çok gürültülü bir istatistiktir. Diyelim ki kullanıcının kayıt anında arka arkaya attığı 3 imza şans eseri neredeyse tıpatıp aynı çıktı ($d_{\text{intra, user}} \approx 0.005$). Eğer doğrudan bu değere bölerek normalizasyon yaparsak, sonraki gün tamamen gerçek ama olağan bir sapma gösteren 4. imzası devasa bir uyumsuzluk skoru üretip reddedilir!

**Çözüm (Bayesyen Büzülme / *Shrinkage*):** Az sayıda örneğe körü körüne güvenmek yerine, kullanıcının kendi ölçümünü validation kümesinden öğrendiğimiz küresel ortalama iç tutarlılıkla ($d_{\text{intra\_global}}$) dengeleriz (`src/inference.py` içindeki `compute_effective_d_intra`):

$$\hat{d}_{\text{intra}} = \alpha \cdot d_{\text{intra, user}} + (1 - \alpha) \cdot d_{\text{intra\_global}}, \qquad \alpha = \frac{k}{k + k_0}$$

Buradaki $k_0 > 0$ (validation setinde kalibre edilen sönümleme sabiti):
- $k$ küçükken (ör. $k=3$, $k_0=5$ ise $\alpha = 3/8 = 0.375$), tahmin ağırlıklı olarak güvenli küresel tabana ($d_{\text{intra\_global}}$) yaslanır; sıfıra bölme veya aşırı sertleşme engellenir.
- $k$ büyüdükçe (ör. $k=20$, $\alpha = 20/25 = 0.80$), model artık kullanıcının kendi imza karakterini yeterince tanımıştır ve $d_{\text{intra, user}}$ baskın hale gelir.

Normalize edilmiş uyumsuzluk/mesafe skoru böylece kullanıcı tutarlılığını hesaba katarak hem kararlı kalır hem de kişiselleşir.

### 6.5 3'lü Karar Mekanizması (`ACCEPT` / `REVIEW` / `REJECT`) ve `calibration.json`

**Problem:** İkili (`ACCEPT` / `REJECT`) karar sistemlerinde eşik sınırının hemen dibindeki gri vakalar doğrudan otomasyon hatasına dönüşür. Kurumsal doğrulama süreçlerinde en kritik gereksinim, modelin *"emin değilim, bunu insan uzmana yönlendir"* diyebilmesidir.

**Çözüm (`src/inference.py`):** Skor yönümüz **mesafe/uyumsuzluk** cinsindendir (**düşük skor = daha benzer**). Validation kümesinde hedeflenen FAR ve FRR kısıtlarına göre iki eşik belirlenir:
- `score <= lower_threshold` $\rightarrow$ **`ACCEPT`** (Yüksek güvenle gerçek)
- `lower_threshold < score <= upper_threshold` $\rightarrow$ **`REVIEW`** (Gri bölge — insan incelemesine sevk)
- `score > upper_threshold` $\rightarrow$ **`REJECT`** (Yüksek güvenle taklit / uyumsuz)

*(Not: Faz 1'de karar arayüzü baştan 3'lü tanımlanır ancak `lower_threshold == upper_threshold` tutularak `REVIEW` bandı boş bırakılır; Faz 2'de bu bant açılarak belirsiz vakalar operatöre yönlendirilir.)*

Tüm bu öğrenilmiş ve donmuş politika parametreleri tek bir versiyonlu sözleşme dosyasında — **`calibration.json`** — saklanır:
- `lower_threshold`, `upper_threshold` (3'lü karar eşikleri)
- `alpha`, `d_intra_global` (*shrinkage* parametreleri)
- `k_refs`, `score_mode` (varsayılan referans sayısı ve skorlama modu)
- Model ve ön işleme parmak izi (`preprocess_hash` — eğitim ve kalibrasyonun tam aynı ön işleme sürümüyle eşleştiğini garanti eder)

---

## 7. Faz 2 Yol Haritası: Üretim Sertleştirmesi ve Açıklanabilirlik

Faz 1 (`M0–M6`), sağlam, ölçülebilir ve düşük maliyetli bir CPU imza doğrulama çekirdeği kurar. Faz 2 ise gerçek üretim ortamında doğruluk, açıklanabilirlik ve hız sınırlarını ileri taşır:

### 7.1 ECC Hizalama (*Enhanced Correlation Coefficient*)
Ön işlemedeki *bounding box* kırpma büyük kaymaları düzeltir, ancak kağıda hafif açılı atılmış bir imza ile referans arasında birkaç derecelik dönme veya mikro ölçek farkı kalabilir. Faz 2'de özellikle `REVIEW` bandına düşen adaylar veya skorlama öncesi hat için OpenCV ECC tabanlı afin/öklid hizalama, geometrik konum farkından kaynaklanan yapay mesafeleri temizler.

### 7.2 Feature-Map Fark Haritası (Karar Destek, Kanıt Değil!)
`REVIEW` kutusuna düşen bir imza insan operatörün önüne yalnızca `"Skor: 0.54"` diye gelirse operatör neye bakacağını bilemez. ResNet omurgasının son uzamsal öznitelik haritalarından (ör. `layer3` / `layer4`) çıkarılan referans ve sorgu aktivasyon tensörlerinin piksel/bölge bazlı farkı, orijinal `128×256` imza üzerine ısı haritası (*heatmap*) olarak bindirilebilir.

> [!IMPORTANT]
> **Kritik İlke:** Bu fark haritası bir **adli kanıt (forensic proof)** değildir; düşük çözünürlüklü derin öznitelik uzayının projeksiyonudur. Rolü, insan incelemeciye *"modelin dikkatini en çok şu bölgedeki uyuşmazlık çekti"* diyerek hız kazandıran bir **karar destek** aracı olmaktır.

### 7.3 Quality Gate (Kalite Kapısı)
Gerçek dünya kullanıcıları boş kağıt, aşırı bulanık kamera fotoğrafı, kenardan kesilmiş imza veya silik kurşun kalem taraması yükleyebilir. Girdiyi embedding modeline sokmadan önce çalışan hafif bir kalite kapısı:
- Minimum mürekkep piksel oranı (boş/çok küçük görüntü tespiti),
- Kenara yapışma / kırpılma kontrolü,
- Laplacian varyansı ile bulanıklık ve kontrast eşiği
kontrollerini uygular; geçersiz girdileri modele ulaşmadan temiz bir hata mesajıyla reddeder.

### 7.4 ONNX Dışa Aktarımı ve Preprocess Parity
1. **ONNX Export:** Eğitim PyTorch ile yapılsa da üretim mikroservisinde veya masaüstü dağıtımında tam PyTorch kurulumu taşımak ağır olabilir. Model ONNX formatına aktarılır (`onnxruntime` ile CPU'da ekstra hızlanma ve küçük ayak izi) ve PyTorch çıktısıyla sayısal denklik (`max_abs_diff` toleransı) otomatik testlerle doğrulanır.
2. **Preprocess Parity (Ön İşleme Denkliği):** ML sistemlerindeki en sinsi üretim hataları modelden değil, eğitimdeki Python/OpenCV ön işlemesi ile üretimdeki ön işleme arasındaki ufak farklardan (`INTER_LINEAR` vs `INTER_AREA`, `uint8` yuvarlama sırası, RGB/BGR kanal sırası, `0..1` vs ImageNet mean/std normalizasyonu) doğar. Faz 2'de altın test görüntüleri üzerinden piksel-bazlı eşitlik (*parity test*) zorunlu hale getirilir.

---

## Özet: Tasarım Zincirinin Bütünlüğü

Bu mimaride hiçbir parça tek başına durmaz:
- **Yazar-bağımsız metrik öğrenme** → **Yazar-bazlı 5-fold CV** olmadan anlamlı ölçülemez.
- **Maskelenmiş gri ton + `128×256` çerçeve** → **Parametre hash'li cache** ve **preprocess parity** olmadan tekrarlanabilir kalamaz.
- **`P×K+M` + semi-hard triplet loss** → **Eğitimsiz baseline** olmadan gerçek kazanımı ispatlanamaz.
- **$v_{\text{ref}}$ + $d_{\text{intra}}$** → **Küçük $k$ için shrinkage ($\alpha$)** olmadan 3 imzada aşırı sertleşir; **validation kalibrasyonu (`calibration.json`)** ve **3'lü karar (`ACCEPT/REVIEW/REJECT`)** olmadan gerçek ürüne dönüşemez.
