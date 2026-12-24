# Değişiklikler

## v1.0 — 30 Aralık 2026

İlk açık kaynak sürüm (AID401 teslimi). Ayrıntılı sonuçlar: [docs/rapor/](docs/rapor/).

### Uygulama (Flutter, iOS + Android)
- Fotoğraf → yemek tanıma (top-k) → gramaj (slider, %90 aralık) → günlük (kcal + makrolar) akışı; her şey cihazda.
- En düşük sürüm: Android 11 (API 30, arm64), iOS 15.
- İlk açılışta model indirme (SHA-256 doğrulamalı); sonrasında internet gerekmez.
- Birden çok kaplı fotoğrafta her kabı ayrı öğün olarak kaydetme (#36).
- Ayarlar: tabak çapı, JSON yedek / geri yükleme, verileri silme, lisanslar.

### Modüller
- **M1 Tanıma:** SigLIP2-base, TurkishFoods-25 üzerinde fine-tune; test top-1 %96,2. LiteRT dyn8 (`m1-v1`).
- **M2 Geometri:** OpenCV ile tabak/kase elipsi, yemek maskesi ve alan oranı; Depth Anything V2 Metric Indoor Small
  ile ölçekten bağımsız hacim (`m2-depth-v1`, #35); çoklu kap (#36). Python prototipi ve Dart portu golden testlerle aynı.
- **M3 Kişisel gramaj:** hiyerarşik Bayes + k-NN; FPB + Nutrition5k öncülü.
- **M4 Soru politikası:** lineer Thompson sampling (ilk 10 öğün kural politikası).
- **M5 Ajan:** deterministik durum makinesi; serbest metin için isteğe bağlı FunctionGemma (cihazda GPU, ~4,7 sn,
  beklerken "Düşünüyorum…").
- **M6 Besin:** USDA FoodData Central (SR Legacy) değerleri, 25 sınıf.

### Ölçüm ve değerlendirme
- Cihaz ölçüm aracı `app/benchmark/device_bench.dart` (#5); iPhone ve Android tablet sonuçları rapor 09'da (#3).
- FPB değerlendirmeleri (`eval_fpb`, `eval_volume`, `eval_multi`), tartılı örnek değerlendirmesi (`eval_weighed`, #40).

### Bilinen sınırlılıklar
- Aynı tabaktaki birden çok yemek ayrılmıyor; kare tabaklar bulunmuyor.
- Kişisel gramaj modelinde geometri katsayısı şimdilik kapalı (β = 0); tahmin sınıf öncülü ve kullanıcının etiketlerinden.
- M3 öncülü Food Portion Benchmark'tan (CC BY-NC 4.0) türetildi: uygulama bu hâliyle ticari kullanıma kapalı.
- Ayrıntı: [docs/rapor/10-sinirliliklar.md](docs/rapor/10-sinirliliklar.md), [docs/LISANSLAR.md](docs/LISANSLAR.md).
