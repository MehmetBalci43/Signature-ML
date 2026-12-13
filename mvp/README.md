# Signature-ML — Minimum Viable Prototype (MVP)

Bu klasör, ekibin yazılım/modül kalabalığına takılmadan **tek bir dosya** üzerinden tüm imza doğrulama mantığını baştan sona görüp çalıştırabilmesi için hazırlanmıştır.

## Ana Proje (`src/`) ile Farkı Nedir?
* **`src/` (Modüler Mimari):** Uzun vadeli geliştirme, 5-fold CV, önbellekleme, ekipçe paralel çalışma, Colab `--resume` ve Faz 2 görsel açıklanabilirlik için kurulan asıl proje yapısıdır.
* **`mvp/signature_mvp.py` (Tek Dosya MVP):** Ön işleme -> ImageNet ResNet18 embedding -> Referans merkezi -> Mesafe skoru -> Karar akışının tamamını ~120 satırda, yalın ve açıklamalı biçimde gösterir.

## Çalıştırma
```bash
python mvp/signature_mvp.py --refs ref1.png ref2.png ref3.png --test test.png
```
*(Not: `torch`, `torchvision`, `opencv-python-headless` ve `numpy` kurulu olmalıdır. İlk çalıştırmada eğitimsiz pretrained ResNet18 ağırlıklarını kullanır; M3'te eğitilmiş ağırlık verildiğinde `--weights` ile kullanılabilir.)*
