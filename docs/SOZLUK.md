# İmza Doğrulama Projesi Sözlüğü

Bu sözlük, `signature-ml` projesinde geçen tüm makine öğrenmesi, görüntü işleme, metrik öğrenme ve yazılım mühendisliği terimlerini alfabetik sırayla, sade Türkçe açıklamaları ve İngilizce karşılıklarıyla bir araya getirir.

---

### A

**Açıklanabilir Yapay Zekâ (Karar Destek)** — *Explainable AI (XAI)*  
Modelin verdiği kararın arkasında görüntünün hangi bölgelerinin etkili olduğunu insan uzmana anlaşılır biçimde gösteren yaklaşımlar. Projede Faz 2'deki *feature-map fark haritası* karar destek amaçlı kullanılır; kesin adli kanıt yerine operatöre odak noktası sunar.

**AMP (Otomatik Karma Hassasiyet)** — *Automatic Mixed Precision*  
Eğitim sırasında ağ katmanlarının çoğunu 16-bit (`FP16`/`BF16`), kritik sayısal adımları (ör. L2 normalizasyon ve kayıp hesabı) 32-bit (`FP32`) hassasiyetle çalıştırarak GPU belleğinden tasarruf sağlayan ve eğitimi hızlandıran teknik.

**Augmentation (Veri Çoğaltma)** — *Data Augmentation*  
Eğitim verilerini küçük, gerçekçi dönüşümlerle (hafif döndürme, kaydırma, ölçekleme, kontrast ayarı vb.) çeşitlendirerek modelin küçük gerçek dünya oynamalarına karşı dayanıklılığını artırma tekniği.

---

### B

**Baseline (Eğitimsiz Başlangıç Modeli)** — *Untrained / Zero-Shot Baseline*  
Herhangi bir imza eğitimi yapılmadan, yalnızca önceden eğitilmiş (`ImageNet`) ağırlıklarla alınan ilk ölçüm. Hem boru hattının doğru çalıştığını doğrular (*sanity check*) hem de eğitimin gerçek katkısını kıyaslamak için alt sınır oluşturur.

**Batch (Mini Yığın)** — *Mini-Batch*  
Eğitim sırasında modelin ağırlıklarını bir kez güncellemek için aynı anda işlediği örnek grubu. Projede rastgele örnekler yerine dengeli `P×K+M` batch yapısı kullanılır.

**BHSig260** — *BHSig260 Offline Signature Dataset*  
100 Bengalce ve 160 Hintçe olmak üzere toplam 260 yazardan (yazar başına 24 gerçek, 30 usta taklit imza) oluşan, projenin ana eğitim ve 5-fold çapraz doğrulama veri seti.

**Bounding Box (Sınırlayıcı Kutu)** — *Bounding Box*  
Görüntüdeki gerçek mürekkep piksellerini tamamen içine alan en küçük dikdörtgen çerçeve. Ön işlemede boş kağıt kenarlarını atmak için kullanılır.

---

### C

**calibration.json** — *Calibration Configuration / Artifact*  
Validation kümesinde hesaplanan donmuş eşik değerlerini (`lower_threshold`, `upper_threshold`), küresel tutarlılığı ($d_{\text{intra\_global}}$), *shrinkage* ağırlığını ($\alpha$), referans sayısını (`k_refs`) ve skorlama modunu (`score_mode`) saklayan sözleşme dosyası.

**CEDAR** — *CEDAR Signature Dataset*  
55 yazardan (yazar başına 24 gerçek, 24 taklit imza) oluşan bağımsız veri seti. Eğitimde hiç kullanılmaz; yalnızca sıfır-atış (*zero-shot*) dış genelleme testi ve hızlı *smoke-test* için kullanılır.

**Checkpoint (Kayıt Noktası)** — *Model Checkpoint*  
Eğitim sırasında model ağırlıklarının, optimize edici durumunun, learning rate takviminin ve epoch bilgisinin diske kaydedilmiş hali. `--resume` ile eğitimin kesildiği yerden devam etmesini sağlar.

**CNN (Evrişimli Sinir Ağı)** — *Convolutional Neural Network*  
Görüntülerdeki kenar, eğri, kıvrım ve doku gibi görsel desenleri katmanlar halinde öğrenen derin öğrenme mimarisi (projede `ResNet18`).

**Cold-Start (Soğuk Başlangıç)** — *Cold-Start Problem*  
Sisteme ilk kez kaydolan, hakkında geçmiş veri bulunmayan bir kullanıcı için karar verebilme problemi. *Writer-independent* mimari bunu yalnızca 3–5 referans imzayla çözer.

**Cosine Contrastive Loss (Kosinüs Karşılaştırmalı Kayıp)** — *Cosine Contrastive Loss*  
İki vektör arasındaki kosinüs benzerliğini doğrudan hedefleyerek pozitif çiftleri birbirine yaklaştıran, negatif çiftleri belirlenen marjın ötesine iten kayıp fonksiyonu.

---

### Ç

**Çapa** — *Anchor*  
Triplet (üçlü) eğitimde merkezdeki gerçek referans imza örneği. Pozitif örneğe yaklaştırılır, negatif örnekten uzaklaştırılır.

**Çapraz Doğrulama (5-Fold CV)** — *5-Fold Cross-Validation*  
Veri setini 5 eşit parçaya bölüp her seferinde bir parçayı doğrulama/test, kalanları eğitim için kullanarak model performansını tek bir bölmeye bağlı kalmadan ölçme yöntemi.

---

### D

**$d_{\text{intra}}$ (Yazar-İçi Tutarlılık)** — *Intra-Writer Dispersion / Consistency*  
Bir yazarın kendi referans imzalarının referans merkezine ($v_{\text{ref}}$) olan ortalama sapması. Kişinin imzasının ne kadar sabit veya değişken olduğunu gösterir.

**Doğrulama (Verification)** — *1:1 Verification*  
*"Bu imza kimliği belirtilen kişiye mi ait?"* sorusunu yanıtlayan bire-bir karşılaştırma görevi. Kalabalıktan kişi bulan kimlik tanımadan (*1:N identification*) farklıdır.

**Domain Shift (Alan Kayması)** — *Domain Shift*  
Eğitim verileriyle (ör. BHSig260) gerçek dünya veya dış test verileri (ör. CEDAR) arasında tarayıcı, kağıt dokusu, kalem kalınlığı ya da alfabe kaynaklı dağılım farkı.

---

### E

**ECC Hizalama** — *Enhanced Correlation Coefficient Alignment*  
Faz 2'de iki imza görüntüsü arasındaki küçük ötelenme, dönme ve ölçek farklarını piksel yoğunluğu korelasyonunu maksimize ederek düzelten geometrik hizalama yöntemi.

**EER (Eşit Hata Oranı)** — *Equal Error Rate*  
Yanlış Kabul Oranı (FAR) ile Yanlış Red Oranı'nın (FRR) birbirine eşitlendiği eşik noktasındaki hata yüzdesi. Düşük EER daha yüksek ayırt edicilik anlamına gelir.

**Embedding (Gömme / Sayısal Parmak İzi)** — *Feature Embedding*  
Bir imza görüntüsünün sinir ağı tarafından sıkıştırıldığı sabit uzunluklu sayısal vektör temsili (projede `128` boyutlu).

**En-Boy Oranı Korumalı Ölçekleme** — *Aspect-Ratio Preserving Resize & Pad*  
İmzayı yamultmadan veya ezmeden hedef dikdörtgen (`128×256`) içine sığdırıp artan kenar boşluklarını arka plan rengiyle doldurma tekniği (*letterbox padding*).

**Epoch (Dönem)** — *Epoch*  
Eğitim veri setindeki tüm örneklerin (veya tanımlı batch döngüsünün) model tarafından bir tam tur işlenmesi.

**Eşik Değeri ($\tau$)** — *Decision Threshold*  
Bir sorgu imzasının gerçek mi yoksa taklit mi kabul edileceğini belirleyen sınır skoru/mesafesi. Yalnızca validation setinde seçilir.

---

### F

**FAR (Yanlış Kabul Oranı)** — *False Acceptance Rate*  
Sahte/taklit bir imzanın sistem tarafından yanlışlıkla "gerçek" olarak kabul edilme oranı. Güvenlik riskini ölçer.

**Feature-Map Fark Haritası** — *Spatial Feature Difference Map*  
Faz 2'de modelin ara konvolüsyon katmanlarındaki uzamsal öznitelik haritalarının referans ve sorgu arasındaki farkını gösteren ısı haritası.

**FRR (Yanlış Red Oranı)** — *False Rejection Rate*  
Gerçek sahibinin imzasının sistem tarafından yanlışlıkla "sahte" olarak reddedilme oranı. Kullanıcı deneyimi kaybını ölçer.

---

### G

**Gerçek İmza** — *Genuine Signature*  
İmza sahibinin bizzat kendisi tarafından atılmış orijinal imza.

**Global EER vs. Kullanıcı-Bazlı EER** — *Global EER vs. User-Specific EER*  
Global EER tüm kullanıcı çiftleri için tek bir küresel eşik varsayar (gerçek üretimi temsil eder); kullanıcı-bazlı EER ise her yazar için ayrı optimal eşik seçerek teorik üst sınırı gösterir.

---

### H

**Hard / Semi-Hard / Easy Negative** — *Zor / Yarı-Zor / Kolay Negatif*  
Triplet eğitimde çapanın pozitiften daha uzağında ama marj içinde kalan örneğe *semi-hard*, pozitiften bile yakın olanına *hard*, marjın dışında kalanına *easy* negatif denir. *Semi-hard* en kararlı öğrenmeyi sağlar.

---

### İ

**İkili Eşikleme** — *Binary / Otsu Thresholding*  
Görüntüdeki pikselleri gri tonları yok ederek yalnızca saf siyah (`0`) veya saf beyaz (`255`) yapan yöntem. Kalem baskısı bilgisini sildiği için bu projede tercih edilmez.

**`img / blur` (Arka Plan Bölme)** — *Background Division Normalization*  
Görüntüyü geniş bulanıklaştırılmış kopyasına bölerek düzensiz aydınlatmayı ve kâğıt gölgesini temizleyen, kalem çizgisi dokusunu koruyan ön işleme tekniği.

---

### K

**Kalite Kapısı** — *Quality Gate*  
Faz 2'de boş, aşırı bulanık, düşük kontrastlı veya kenardan kesilmiş görüntüleri doğrulama modeline sokmadan önce eleyen ön kontrol aşaması.

**Kosinüs Mesafesi / Benzerliği** — *Cosine Distance / Similarity*  
İki vektör arasındaki açının ölçüsü. L2-normalize vektörlerde benzerlik $\mathbf{u}^\top \mathbf{v} \in [-1, 1]$, mesafe ise $1 - \mathbf{u}^\top \mathbf{v}$ şeklindedir.

---

### L

**L2 Normalizasyon** — *L2 Normalization*  
Bir vektörü kendi Öklid uzunluğuna ($\|\mathbf{e}\|_2$) bölerek uzunluğunu tam `1` yapma işlemi. Tüm embedding'leri aynı birim küre üzerine yerleştirir.

---

### M

**Manifest** — *Dataset Manifest*  
Veri setindeki her görüntünün dosya yolunu, yazar kimliğini, gerçek/taklit etiketini, alt veri setini ve atandığı CV fold'unu tutan yapılandırılmış indeks dosyası.

**Maskelenmiş Gri Ton** — *Masked Grayscale*  
Arka plan kağıt piksellerinin beyaza/temize maskelendiği, ancak imza çizgilerinin orijinal gri ton yoğunluklarının korunduğu ön işleme çıktısı.

**Metric Learning (Metrik Öğrenme)** — *Deep Metric Learning*  
Sınıf etiketi tahmin etmek yerine, benzer örneklerin birbirine yakın, farklı örneklerin uzak olduğu bir geometrik embedding uzayı öğrenme yaklaşımı.

---

### O

**Offline İmza Doğrulama** — *Offline Signature Verification*  
Kalem hareketi veya hız verisi olmadan, yalnızca taranmış veya fotoğraflanmış 2B statik imza görüntüsünden doğrulama yapma problemi.

**ONNX** — *Open Neural Network Exchange*  
Eğitilmiş derin öğrenme modellerini PyTorch bağımlılığı olmadan yüksek performanslı çıkarım motorlarında (`onnxruntime`) çalıştırmak için kullanılan açık standart model formatı.

**Overfitting (Aşırı Öğrenme / Ezberleme)** — *Overfitting*  
Modelin eğitim verisindeki genel kurallar yerine gürültüyü ve belirli yazar/kağıt detaylarını ezberleyip yeni verilerde başarısız olması.

---

### Ö

**Önbellek + Parametre Hash'i** — *Preprocess Cache with Parameter Fingerprint*  
Ön işlenmiş görüntülerin diskte saklanması ve her ön işleme ayar setinin SHA-256 parmak iziyle etiketlenerek eski cache karışmalarının önlenmesi.

---

### P

**`P×K+M` Batch Örneklemesi** — *Episodic Writer-Balanced Batch Sampling*  
Her eğitim batch'ine $P$ yazar, her yazardan $K$ gerçek ve $M$ usta taklit imza seçerek tek ileri geçişte hem pozitif hem zor negatif örnekler üreten örnekleme stratejisi.

**Preprocess Parity (Ön İşleme Denkliği)** — *Training-Serving Preprocess Parity*  
Eğitimde uygulanan görüntü işleme adımlarının üretim/çıkarım ortamındaki adımlarla piksel düzeyinde birebir aynı sonucu vermesi garantisi.

**Pretrained Model (Önceden Eğitilmiş Model)** — *Pretrained Backbone*  
Büyük bir veri setinde (ImageNet) görsel öznitelikleri önceden öğrenmiş başlangıç modeli.

---

### R

**Rastgele Sahte İmza** — *Random Forgery*  
Taklit edilmek istenen kişinin imzası bilinmeden atılan tamamen farklı/alakasız bir imza.

**Referans Merkezi ($v_{\text{ref}}$)** — *Reference Centroid*  
Bir kullanıcının $k$ adet L2-normalize referans embedding'inin ortalamasının tekrar L2-normalize edilmesiyle elde edilen temsil vektörü.

**`ResNet18`** — *Residual Network (18 layers)*  
Artık (*residual*) bağlantılar sayesinde gradyan akışını koruyan, ~11M parametreli hafif ve hızlı evrişimli sinir ağı omurgası.

**ROC-AUC** — *Area Under the Receiver Operating Characteristic Curve*  
Tüm olası eşik değerlerinde Doğru Kabul Oranı ile Yanlış Kabul Oranı arasındaki eğrinin altında kalan alan (`0.5` rastgele, `1.0` kusursuz).

---

### S

**Shrinkage ($\alpha$ — Büzülme Düzenlileştirmesi)** — *Bayesian / Empirical Shrinkage*  
Az sayıda referans ($k$) varken kullanıcının gürültülü iç tutarlılık tahminini ($\hat{d}_{\text{intra}}$), $\alpha$ ağırlığıyla küresel ortalama ($d_{\text{intra\_global}}$) yönüne çekerek aşırı sertleşmeyi önleyen yöntem.

**Smoke-Test** — *Duman Testi*  
Tüm büyük veri setini veya uzun eğitimi beklemeden, boru hattının uçtan uca hatasız çalıştığını küçük bir örneklemle saniyeler içinde doğrulayan hızlı test.

---

### T

**Tabakalı Bölme** — *Stratified Split*  
Veri kümesini fold'lara ayırırken alt grupların (ör. BHSig260'taki Bengalce ve Hintçe yazar oranlarının) her parçada korunmasını sağlayan bölme yöntemi.

**Tekrarlı $k$-Referans Örneklemesi** — *Repeated k-Shot Evaluation*  
Değerlendirmede tek bir rastgele referans seçiminin şans etkisini azaltmak için her kullanıcıdan $k$ referans seçiminin farklı seed'lerle birden çok kez tekrarlanması.

**Triplet Loss (Üçlü Kayıp)** — *Triplet Margin Loss*  
Çapa–pozitif mesafesini küçültürken çapa–negatif mesafesinin en az marj ($m$) kadar büyük olmasını zorlayan metrik öğrenme kayıp fonksiyonu.

---

### U

**Usta Taklit İmza** — *Skilled Forgery*  
Gerçek imza sahibinin imzasına bakılarak bilinçli biçimde kopyalanmış, görsel olarak yüksek benzerlik taşıyan sahte imza.

---

### Ü

**3'lü Karar (`ACCEPT` / `REVIEW` / `REJECT`)** — *Three-Way Triage Decision*  
Belirsiz sınır vakalarını otomatik reddetmek veya kabul etmek yerine insan incelemesine (`REVIEW`) yönlendiren karar mimarisi.

---

### V

**Validation Seti (Doğrulama Kümesi)** — *Validation Split*  
Eğitim sırasında model seçimi, hiperparametre ayarı, eşik belirleme ve kalibrasyon için kullanılan, eğitimden izole yazar kümesi.

**Veri Sızıntısı** — *Data Leakage*  
Test/doğrulama kümesine ait bilginin (aynı yazarın imzaları, test eşiği veya küresel istatistikler gibi) dolaylı yoldan eğitim ya da ayar sürecine sızarak yapay biçimde yüksek başarı üretmesi.

---

### Y

**Yazar Bazlı Ayrık Bölme** — *Writer-Disjoint Split*  
Bir yazarın tüm imzalarının yalnızca tek bir kümede (train, validation veya test) yer aldığı, yazarların kümeler arasında kesinlikle bölünmediği ayrım kuralı.

**Yazardan Bağımsız** — *Writer-Independent*  
Her kullanıcı için ayrı model eğitmeden, tek bir evrensel benzerlik modeliyle hiç görülmemiş yeni kullanıcıların imzalarını doğrulayabilen sistem yaklaşımı.

---

### Z

**Zero-Shot Dış Test (Sıfır-Atış)** — *Zero-Shot External Evaluation*  
Eğitim ve kalibrasyonda hiç yer almamış tamamen bağımsız bir veri seti (CEDAR) üzerinde modelin doğrudan test edilerek genelleme gücünün ölçülmesi.
