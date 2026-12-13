# Kavram Rehberi: Sıfırdan Hikâyeyle İmza Doğrulama

**Kimin için?** Yapay zekâ, makine öğrenmesi veya yazılım geçmişi olmayan (ya da bu kavramları sıfırdan, taşları yerine oturtarak öğrenmek isteyen) tüm ekip arkadaşlarımız için.  
**Nasıl okunmalı?** Bu belge bir ders kitabı değil, birbirine bağlanan 8 bölümlük bir hikâyedir. Başından sonuna okuduğunuzda, "bu proje ne yapıyor ve neden böyle yapıyor?" sorusunun tamamını günlük hayattan örneklerle kavramış olacaksınız.

---

## Bölüm 1: İmza Doğrulama Nedir? (Bankadaki Memur Hikâyesi)

Bir banka şubesine girdiğinizi hayal edin. Gişedeki memura kimliğinizi uzatıp *"Ben Ahmet Yılmaz, hesabımdan para çekmek istiyorum"* diyorsunuz ve önünüzdeki dekonta bir imza atıyorsunuz.

Memurun o an yaptığı iş tam olarak **imza doğrulama (*signature verification*)** işidir.

Burada çok önemli bir ayrım var. Memur şunu **yapmıyor**:
- *"Bu imza Türkiye'deki 85 milyon insandan hangisine ait?"* diye aramıyor. Buna **kimlik tanıma (*identification*)** denir; kalabalık bir sınıfta "bu kalem kimin?" diye sormak gibidir.

Memur şunu **yapıyor**:
- Kimlikte zaten "Ahmet Yılmaz" yazıyor. Memurun ekranında Ahmet'in daha önce bankaya verdiği örnek imzalar duruyor. Memur sadece tek bir soruya *"Evet"* veya *"Hayır"* arıyor: **"Önümdeki bu imza, gerçekten Ahmet'in elinden mi çıktı?"**

Şimdi memurun önüne gelebilecek üç farklı imza senaryosunu düşünelim:

1. **Gerçek İmza (*Genuine*):** Ahmet'in bizzat kendi attığı imza. Dikkat edin: İnsan robot değildir. Ahmet sabah aceleyle attığı imzayla akşam kahve içerken attığı imza birebir milimetrik aynı olmaz, ama aynı "el alışkanlığını" taşır.
2. **Rastgele Sahte İmza (*Random Forgery*):** Mehmet, Ahmet'in imzasının neye benzediğini hiç bilmeden kendi kafasından (hatta belki kendi imzasını) atıp *"Bu Ahmet'in imzasıdır"* diye veriyor. Banka memuru buna saniyede güler geçer; çünkü şekli bile hiç benzemez.
3. **Usta Taklitçi İmza (*Skilled Forgery*):** İşte asıl tehlikeli durum! Bir taklitçi, Ahmet'in gerçek imzasını günlerce incelemiş, elini alıştırmış ve kâğıda neredeyse tıpatıp benzeyen bir kopya çizmiş. Uzaktan bakınca Ahmet'in imzası sanırsınız; ama dikkatli bakınca kalemin yavaşladığı yerlerde hafif titremeler, baskı farklılıkları veya kıvrım açılarında ufak tutarsızlıklar vardır.

Memurun karar verirken yapabileceği **iki zıt hata** vardır:
- **Yanlış Kabul (*FAR — False Acceptance Rate*):** Hırsıza kapıyı açmak! Taklitçinin imzasını "gerçektir" diye onaylamak. (Güvenlik felaketi.)
- **Yanlış Red (*FRR — False Rejection Rate*):** Ev sahibini kapıda bırakmak! Gerçek Ahmet'i "sen sahtekârsın" diye geri çevirmek. (Müşteriyi çileden çıkaran durum.)

Bizim projemiz, işte bu banka memurunun gözünü ve tecrübesini **offline** (yani kâğıttan taranmış bir fotoğraf üzerinden) ve **her yeni müşteride baştan ders çalışmadan** (*writer-independent*) yapabilen bir bilgisayar programı kurmaktır.

---

## Bölüm 2: Bilgisayar Bir İmzayı Nasıl Görür?

İnsan gözü bir kâğıda baktığında "Aa, kıvrımlı bir imza!" der. Bilgisayar ise fotoğraf diye bir şey bilmez; onun gördüğü tek şey **devasa bir sayı tablosudur**.

Kareli bir defter düşünün. Her bir küçük kareye **piksel** denir. Siyah-beyaz (gri tonlu) bir fotoğrafta her karenin içinde `0` ile `255` arasında bir sayı yazar:
- `0` = Simsiyah mürekkep
- `255` = Bembeyaz kâğıt
- `120` = Orta gri (hafif kalem baskısı)

Fakat gerçek hayattan gelen taranmış veya telefonla çekilmiş bir imzada ortalık toz dumandır:
- Kâğıt sararmış olabilir.
- Masa lambasının gölgesi imzanın sağ yarısını karartmış olabilir.
- Kâğıdın kat izi ortadan geçiyor olabilir.
- İmza bazen kâğıdın sol üst köşesinde küçücük, bazen tam ortada kocaman durabilir.

Eğer bu ham tabloyu olduğu gibi modele verirsek, model imzanın stilini değil **"aa bu soluk sarı kâğıt kesin Ahmet'indir"** gibi saçma şeyleri öğrenir! Bu yüzden modeli eğitmeden önce imzayı dört adımlı bir "temizlik ve ütüleme" aşamasından (*ön işleme / preprocessing*) geçiririz:

1. **Gölge Temizleme (`img / blur`):** İmzanın çok bulanıklaştırılmış bir kopyasını çıkarırız; bu bulanık kopyada ince çizgiler kaybolur, geriye sadece *"kâğıdın neresi gölgeli, neresi aydınlık"* bilgisi kalır. Sonra asıl fotoğrafı bu gölge haritasına böldüğümüzde masa lambasının gölgesi sihir gibi silinir, kâğıt tertemiz eşitlenir.
2. **Kâğıdı Silip Kalem Baskısını Koruma (Maskeleme — İkili Değil Gri Ton!):** Eski yöntemlerde fotoğrafı doğrudan "siyah ya da beyaz" (*binary*) yaparlardı; yani bozuk bir fotokopi makinesi gibi gri tonları yok ederlerdi. Ama fotokopi makinesi gibi yaparsak, **kalemin nereye sert bastırdığı, nerede hafifçe kaydığı ve taklitçinin nerede tereddüt ettiği** tamamen silinir! Biz bunun yerine arka plandaki kâğıdı bembeyaz sileriz (maskeleriz), ama mürekkep çizgisinin kendi içindeki açık-koyu gri tonlarını koruruz.
3. **Kırpma (*Cropping*):** Kâğıdın geri kalanındaki gereksiz boş beyazlıkları atıp imzanın etrafından sıkıca keseriz.
4. **Çerçeveye Oturtma (`128×256` Dikdörtgen):** İmzalar doğası gereği yanlamasına geniştir (kare değil, dikdörtgendir). Eğer dikdörtgen bir imzayı kare bir kutuya (`224×224`) zorla sığdırmaya kalkarsak, imzayı sağdan soldan sıkıştırıp yamultmuş oluruz. Bunun yerine imzanın en-boy oranını hiç bozmadan, `128×256` boyutunda standart bir dikdörtgen çerçeveye oturturuz; boş kalan kenarları da beyazla tamamlarız.

Artık her imza aynı temizlikte, aynı ışıkta ve aynı çerçeve içinde!

---

## Bölüm 3: Adil Sınav Kuralı (Train / Validation / Test ve Veri Sızıntısı)

Şimdi bu temiz imzalarla modelimizi eğiteceğiz. Ama burada yapay zekânın en büyük tuzağına düşmemek için çok katı bir **adil sınav kuralı** uygulamalıyız.

Bir öğrenciyi sınava hazırladığınızı düşünün. Elimizde üç ayrı soru havuzu olmalıdır:

1. **Eğitim Seti (*Train*):** Öğrencinin yıl boyunca çözdüğü çalışma kitabı. Cevaplarına baka baka kuralları buradan öğrenir.
2. **Doğrulama Seti (*Validation*):** Öğretmenin arada yaptığı deneme sınavı. *"Acaba öğrenci konuyu anladı mı, ayarları biraz değiştirelim mi?"* kararını bu deneme sınavına bakarak veririz.
3. **Test Seti (*Test*):** Dönem sonundaki gerçek sınav! Öğrenci (model) bu soruları **ömründe ilk kez** görür. Ayarlar dondurulur, tek bir kez ölçüm alınır.

Peki burada iki büyük tehlike nedir?

- **Ezberleme (*Overfitting*):** Öğrencinin matematik mantığını anlamak yerine çalışma kitabındaki soruların cevap anahtarını ezberlemesi gibidir. Çalışma kitabından sorsanız 100 alır; ama gerçek sınavda rakamlar değişince çuvallar.
- **Veri Sızıntısı (*Data Leakage*):** Sınav sorularının sınavdan önce yanlışlıkla öğrencinin eline geçmesidir! Sınavda 100 alan öğrenciye bakıp *"harika yetiştirdik"* sanırsınız, oysa öğrenci sadece kopya çekmiştir.

İmza projesinde kopya çekme en çok şöyle olur:
Diyelim elimizde 260 kişinin imzaları var (**BHSig260** veri seti). Eğer Ahmet'in 15 imzasını çalışma kitabına (*Train*), kalan 9 imzasını gerçek sınava (*Test*) koyarsak ne olur? Model *"iki imzanın aynı kişiye ait olup olmadığını"* öğrenmek yerine *"Ahmet'i yüzünden tanı"* ezberine kaçar! Gerçek dünyada hiç tanımadığı Zeynep geldiğinde ise çuvallar.

Bu yüzden projede **Yazar Bazlı Bölme (*Writer-Disjoint Split*)** uygularız: Ahmet çalışma kitabındaysa, Ahmet'in **hiçbir imzası** deneme veya gerçek sınavda bulunamaz!

Üstelik tek bir sınava güvenip şans eseri kolay veya zor bir gruba denk gelmemek için **5-Fold Çapraz Doğrulama (*5-Fold CV*)** yaparız: 260 yazarı 5 eşit gruba böleriz; sırayla her grup test olurken diğerleriyle eğitim yaparız. En sonunda da modelimizi **CEDAR** adını verdiğimiz, tamamen başka bir ülkeden ve başka bir tarayıcıdan gelmiş bambaşka bir veri setiyle (sıfır-atış dış test) sınarız ki gerçek dünyadaki başarısından emin olalım.

---

## Bölüm 4: İmzanın Sayısal Parmak İzi — Embedding ve CNN

Güzel, kuralları koyduk. Peki bilgisayar iki imzanın "birbirine benzediğini" matematiksel olarak nasıl ölçer? İki fotoğraftaki pikselleri tek tek üst üste koyup çıkarmak işe yaramaz; çünkü imza 2 milimetre sağa kaysa tüm pikseller şaşar!

Burada sahneye **CNN (Evrişimli Sinir Ağı)** çıkar. Bizim seçtiğimiz CNN mimarisinin adı **`ResNet18`**.

Sıfırdan bebek gibi görmeyi öğretmek yerine, **önceden eğitilmiş (*pretrained*)** bir `ResNet18` kullanırız. Bunu şöyle düşünün: Bir ressama imza incelemeyi öğretmek, hiç kalem tutmamış birine öğretmekten çok daha kolaydır. Çünkü `ResNet18` daha önce milyonlarca günlük nesne fotoğrafına bakarak çizgileri, köşeleri, eğrileri ve dokuları ayırt etmeyi zaten öğrenmiş tecrübeli bir gözdür.

Bu model bir imza fotoğrafını alıp içindeki katmanlardan geçirir ve çıkışta bize **128 tane sayıdan oluşan bir özet liste** verir. İşte bu 128 sayılık özet listeye **Embedding (Gömme / Sayısal Parmak İzi)** denir.

> **Benzetme:** Bir insanı tarif etmek için fotoğrafını taşımak yerine *"Boy: 1.78, Göz rengi: Kahve, Burun şekli: Kemerli..."* diye 128 maddelik bir tarif kartı doldurduğunuzu düşünün. İmzanın 128 sayılık embedding'i de tam olarak o imzanın stil tarif kartıdır.

Sonra bu 128 sayılık okun (vektörün) boyunu mutlaka **1 birim uzunluğa** sabitleriz. Buna **L2 Normalizasyon** denir.
- *Neden?* Biri imzayı kalın uçlu keçe kalemle atmış, diğeri ince tükenmez kalemle atmış olabilir. L2 normalizasyon, bütün tarif oklarını aynı **1 metrelik cetvele** getirir; yani herkes aynı boyda bir çemberin üzerine dizilir.

Artık iki imza arasındaki farkı ölçmek çocuk oyuncağıdır: İki ok arasındaki açıya bakarız! Buna **Kosinüs Mesafesi (*Cosine Distance*)** denir:
- İki ok neredeyse aynı yöne bakıyorsa $\rightarrow$ imzalar çok benziyor (mesafe `0`'a yakın).
- İki ok ters yönlere bakıyorsa $\rightarrow$ imzalar hiç benzemiyor (mesafe büyük).

Peki modele hiç imza dersi vermeden, sadece bu "tecrübeli ressam gözüyle" (*pretrained ResNet18*) ilk sınavına sokarsak ne olur? Buna **Eğitimsiz Baseline** deriz. Ders çalışmadan girilen ilk seviye tespit sınavıdır. Bize iki şeyi gösterir:
1. Sınav kâğıtları ve hesap makinemiz doğru çalışıyor mu?
2. Ders çalışmaya başlamadan önceki başlangıç puanımız kaç? (Ki sonra ders çalıştırdığımızda gerçekten gelişip gelişmediğimizi görelim!)

---

## Bölüm 5: Modele "Benzemeyi" Öğretmek — Metric Learning

İlk deneme sınavını olduk, başlangıç puanımızı gördük. Şimdi modele imza uzmanlığı dersini verme zamanı! Bu eğitim yöntemine **Metric Learning (Mesafe Öğrenme)** denir; çünkü modele "bu imza Ahmet'in" demeyi değil, **"aynı kişinin imzalarını birbirine yakın, sahtelerini uzağa koymayı"** öğretiriz.

Bunu şu dört akıllı antrenman tekniğiyle yaparız:

### 1. Üçlü Kayıp (*Triplet Loss*): "İkizine Yaklaş, Taklitçiden Uzaklaş"
Modelin önüne her adımda **3 imza** koyarız:
- **Çapa (*Anchor*):** Ahmet'in 1. gerçek imzası.
- **Pozitif (*Positive*):** Ahmet'in 2. gerçek imzası ("gerçek ikiz").
- **Negatif (*Negative*):** Ahmet'in imzasını taklit eden bir sahte imza.

Modele kuralı söyleriz: *"Çapa ile gerçek ikizinin arasındaki mesafeyi küçült; çapa ile taklitçinin arasındaki mesafeyi ise en az bir güvenlik payı (marj) kadar büyüt!"* Model hata yaptıkça ayarlarını ince ince düzeltir.

### 2. Zor Negatif (*Semi-Hard Negative*) ile Çalışmak
Eğer modele sürekli "Ahmet'in imzası ile Ayşe'nin tamamen alakasız imzasını" verirseniz, model hiç zorlanmadan doğru cevabı bulur ve tembelleşir. Tam tersi, eğitimin en başında dünyadaki en kusursuz sahteciyi önüne koyarsanız modelin kafası karışır ve pes edip tüm imzaları tek noktaya yığar.

Bu yüzden **Semi-Hard Negative (Yarı-Zor Negatif)** seçeriz: Yani *"gerçek ikizinden daha uzak ama hâlâ tehlikeli derecede yakın olan inandırıcı taklitçilerle"* idman yaparız. Kas geliştirmek için ne boş çubuk kaldırmak ne de bel kıracak ağırlık altına girmek — tam kıvamında ağırlık seçmek gibidir!

### 3. Dengeli Antrenman Grubu: `P×K+M` Batch
Modeli çalıştırırken torbadan rastgele 64 imza çekersek, şans eseri aynı kişinin hem gerçeği hem taklitçisi aynı gruba düşmeyebilir. Bunun yerine her antrenman seansına (**batch**) düzenli bir ekip çağırırız:
- **$P$** tane farklı yazar seç,
- Her birinden **$K$** tane gerçek imza al,
- Her birinden **$M$** tane de usta taklit imza al!

Böylece her seansta hem gerçek ikizler, hem sinsi taklitçiler, hem de başka yazarlar aynı masada olur; model tek seferde hepsinden ders çıkarır.

### 4. Augmentation ve Checkpoint (`--resume`)
- **Veri Çoğaltma (*Augmentation*):** İmza atarken kâğıt bazen 2 derece eğri durur veya kalem biraz kalın yazar. Eğitimde imzaları gerçekçiliği bozmayacak kadar hafifçe döndürüp kaydırarak modelin küçük oynaklıklara bağışıklık kazanmasını sağlarız. (Ama imzayı baş aşağı çevirmek gibi saçma hareketler yapmayız; kimse imzasını ters atmaz!)
- **Kayıt Noktası (`Checkpoint` & `--resume`):** Uzun eğitim sırasında internet veya bilgisayar kesilirse her şeye sıfırdan başlamamak için her turun sonunda oyundaki gibi "Save / Kayıt Noktası" alırız. `--resume` dediğimizde model tam kaldığı turdan ve kaldığı öğrenme hızıyla devam eder.

---

## Bölüm 6: Karne Zamanı — ROC, AUC, EER ve Eşik Seçimi

Eğitim bitti! Şimdi elimizde iki imzanın birbirine olan mesafesini (veya benzerlik puanını) söyleyen bir model var. Peki kaç puanın üstüne *"Gerçek"*, altına *"Sahte"* diyeceğiz?

Bunu bir **havalimanı güvenlik kapısının hassasiyet düğmesi** gibi düşünün:
- Düğmeyi çok hassasa getirirseniz (eşik çok sıkı): Hiçbir sahte imza geçemez (**FAR düşük**), ama bu sefer kendi eli biraz titreyen gerçek müşteriler bile kapıda takılır (**FRR yüksek**).
- Düğmeyi çok gevşetirseniz (eşik çok rahat): Gerçek müşteriler hızla geçer (**FRR düşük**), ama uyanık taklitçiler de aradan sızar (**FAR yüksek**).

İşte bu teraziyi iki göstergeyle okuruz:
- **EER (*Equal Error Rate* — Eşit Hata Oranı):** Yanlış kabul ile yanlış reddin tam birbirine eşitlendiği denge noktasıdır. Bu sayı ne kadar **küçükse** model o kadar keskindir (örneğin %20'den %3'e düşmesi harika bir gelişmedir).
- **ROC-AUC:** Güvenlik düğmesini en gevşekten en sıkıya kadar her ayarda tek tek deneyip modelin genel başarısını 0 ile 1 arasında tek bir karneye dönüştürür. `0.50` yazı-tura atmak gibidir; `1.00` kusursuz demektir.

**Çok Kritik Kural — Neden Test Setinde Eşik Ayarlanmaz?**  
Geçme notunu sınav bittikten sonra kendi kağıdınıza bakıp *"ben 62 almışım, o halde geçme notu 60 olsun"* diye belirlerseniz kendinizi kandırırsınız! Eşik değeri her zaman **Deneme Sınavında (*Validation*)** ayarlanır ve kilitlenir. Gerçek sınav (*Test*) sadece o kilitli eşikle kaç aldığımızı dürüstçe görmek içindir.

---

## Bölüm 7: Karar Anı — Referans Merkezi, Tutarlılık ve Shrinkage

Şimdi modelimizi gerçek bir banka şubesinde çalıştıralım! Yeni müşteri Mehmet Bey geldi ve sisteme **3 adet** örnek imza bıraktı ($k = 3$). Yarın geldiğinde 4. bir imza attı. Kararı nasıl vereceğiz?

### 1. Referans Merkezi ($v_{\text{ref}}$)
Mehmet'in 3 referans imzasının her birinin 128 sayılık parmak izini çıkarır, sonra bu 3 parmak izinin tam ortalamasını alırız. Buna **Referans Merkezi** denir — yani Mehmet'in o günkü "ortalama imza karakteri". Yarın attığı yeni imzayı tek tek 3 eski imzayla kıyaslamak yerine bu temizlenmiş merkezle kıyaslamak çok daha kararlıdır.

### 2. Kişisel Tutarlılık ($d_{\text{intra}}$)
İki insan düşünün:
- **Ayşe Hanım:** Her imzası neredeyse matbaadan çıkmış gibi aynıdır (imzalar arası iç fark çok küçük).
- **Mehmet Bey:** İmzası doğası gereği biraz daha serbest ve değişkendir (her seferinde ufak farklılıklar yapar).

Ayşe'nin imzasında ufacık bir sapma bile şüpheliyken, Mehmet'in imzasında o kadarlık sapma son derece doğaldır! İşte kişinin kendi örnek imzaları arasındaki o doğal değişkenliğe **Yazar-İçi Tutarlılık ($d_{\text{intra}}$)** diyoruz.

### 3. Erken Yargı Tuzağı ve Shrinkage (Büzülme)
Peki Mehmet sisteme kaydolurken sadece **3 imza** attıysa ve şans eseri o 3 imzayı da art arda çok özenip neredeyse tıpatıp aynı attıysa ne olur? Model *"Vay be, Mehmet robot gibi imza atıyor, sapması sıfırmış!"* sanır. Ertesi gün Mehmet normal hızıyla imza attığında model anında *"Sahte!"* diye alarm verir!

İşte bu hatayı önleyen harika fikre **Shrinkage (Büzülme)** denir:
> **Benzetme:** Yeni tanıştığınız bir arkadaşınızı sadece 3 gün görüp karakterini kesin olarak yargılamak yerine, *"3 günlük gözlemime biraz pay bırakayım, genel insan doğası ortalamasından da destek alayım"* dersiniz. Onu 20 gün tanıdığınızda ise artık kendi gözleminize daha çok güvenirsiniz.

Matematikte $\alpha$ ağırlığı da tam bunu yapar: Eldeki referans sayısı ($k$) küçükse (3 gibi), kişinin tutarlılık ölçüsünü genel insan ortalamasına doğru biraz yumuşatır; $k$ büyüdükçe kişinin kendi karakterine daha fazla ağırlık verir.

### 4. Trafik Lambası: 3'lü Karar (`ACCEPT` / `REVIEW` / `REJECT`)
Gerçek hayatta her şeye siyah-beyaz *"Kesin Kabul"* veya *"Kesin Red"* demek zorunda değiliz. Arada şüpheli bir gri bölge varsa sistemin mütevazı davranıp topu insan uzmana atması gerekir. Tıpkı bir trafik lambası gibi:
- **Yeşil — `ACCEPT` (Kabul):** Puan çok yüksek, imza referans merkeze tertemiz oturmuş. Otomatik onay!
- **Sarı — `REVIEW` (İnceleme):** Tam sınırda, ne kesin gerçek ne kesin sahte. İnsan görevliye yönlendirilir!
- **Kırmızı — `REJECT` (Red):** İmzalar birbirinden çok uzak. Otomatik red!

Ve tüm bu eşik değerleri, ortalama insan sapması ve model sürüm bilgileri **`calibration.json`** adlı tek bir resmi ayar dosyasında kilitli tutulur; böylece sistem her gün aynı adaletle karar verir.

---

## Bölüm 8: Gelecek Bölüm (Faz 2) — Modelin "Şurası Şüpheli" Diyebilmesi

Faz 1 bittiğinde elimizde CPU üzerinde hızlı çalışan, adil ölçülmüş ve 3'lü karar verebilen sağlam bir çekirdek sistem olur. Peki bir sonraki aşamada (**Faz 2**) bu sistemi nasıl bir üst lige çıkaracağız?

1. **Hizalama (*ECC Alignment*):** Bazen yeni imza referansa göre birkaç derece yatık atılmış olabilir. İki şeffaf kâğıdı ışığa tutup milimetrik üst üste oturtmak gibi, model karar vermeden önce imzayı hafifçe döndürüp hizalayacağız; böylece sırf kağıt yamuk durdu diye ceza kesmeyecek.
2. **Görsel İşaretleme (*Feature-Map Fark Haritası*):** Bir imza `REVIEW` (Sarı) kutusuna düştüğünde memur ekrana bakıp *"Tamam şüpheli dedin ama neresi şüpheli?"* diye sorar. Modelin içindeki haritaları karşılaştırıp imzanın üzerinde kırmızı/turuncu bir **ısı haritası** göstereceğiz (*"Şu son kıvrım biraz farklı görünüyor"*). Unutmayın: Bu bir mahkeme kanıtı değil, memurun gözüne fener tutan bir **karar destek** yardımcısıdır!
3. **Kalite Kapısı (*Quality Gate*):** Biri yanlışlıkla boş beyaz sayfa, bulanık fotoğraf veya kenardan kesilmiş yarım imza yüklerse, ana modeli hiç yormadan kapıdaki güvenlik görevlisi gibi *"Bu fotoğraf çok bulanık/eksik, lütfen yeniden tarayın"* diyerek en baştan geri çevireceğiz.
4. **ONNX ile Hızlandırma ve Birebir Uyum (*Preprocess Parity*):** Eğitim laboratuvarında kullandığımız ağır geliştirme araçlarını çıkarıp, modeli **ONNX** adlı hafif ve süper hızlı paket formatına çevireceğiz. Tıpkı dev mutfak robotunu kaldırıp tezgahta hızla çalışan küçük bir el blender'ına geçmek gibi! Ve mutfaktaki tarif ile tezgahtaki tarifin (ön işlemenin) piksel piksel birebir aynı çalıştığını testlerle garanti altına alacağız.

---

**Hikâyenin Özeti:** Bankadaki memurun gözüyle başladık; kâğıdın gölgesini temizledik, adil sınav kurallarıyla sızıntıyı önledik, imzayı 128 sayılık parmak izine dönüştürdük, zorlu taklitçilerle idman yaptırdık, deneme sınavında terazimizi ayarladık ve sarı ışıkla şüpheli vakaları uzmana bıraktık. Artık projenin tüm haritası zihninizde net bir bütün oluşturuyor!
