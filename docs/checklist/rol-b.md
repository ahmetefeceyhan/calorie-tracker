# Rol B — Görüntü · Checklist

**Sahip olunan:** M1 (eğitimden cihaza **tamamı**, LiteRT dahil), M2 (Python prototip + Dart portu).
**Rapor:** `docs/rapor/04-m1-tanima.md`, `docs/rapor/05-m2-geometri.md`.
**Dart'ta uyguladığın arayüzler:** `FoodClassifier`, `GeometryEstimator` (`app/lib/core/ports.dart`).

> 16 Aralık: LiteRT dönüşümü, quantization, cihazda sınıflandırıcı ve cihaz hız denemesi A'dan B'ye geçti.

## M1 — Eğitim (Python)
- [x] TurkishFoods-25 train/val/test bölümleri (HF resmi bölümleri, `ml/configs/splits/`) + `contracts/classes.json` (#50)
- [x] SigLIP2-base linear probe (test %95,0) + son 4 blok fine-tune (test %96,2) (#50, #51); MobileCLIP2 yedeği gerekmedi
- [x] Temperature scaling, ECE ölçümü (ECE 0,110 → 0,016) (#51)
- [x] Veri sızıntısı kontrolü: test kopyaları ~%2, kopyasız test top-1 %94,8 (`check_leakage.py`)
- [ ] 768-d embedding dışa aktarımı
  → C'nin PCA'sı için: verilen görüntü klasörünün (FPB, N5k) embedding'lerini `.npy`'ye yazan bir komut (ARAYUZLER.md "M3 özellik vektörü")
- [x] ~~"Hiçbiri" için sınıf metin embedding'leri~~ — iptal: telefonda metin kodlayıcı yok; eşleşme M6'da `per100gByName` (#52)
- [x] `contracts/preprocessing.json` dolu (v2: box resize, NHWC [0,1], normalizasyon + temperature + softmax grafın içinde) + golden

## M1 — LiteRT ve cihaz
- [ ] Hazır SigLIP2 LiteRT modeliyle cihazda hız denemesi (ms/foto, bellek) → MobileCLIP2 kararı
- [x] PyTorch → LiteRT dönüşüm hattı (`ml/src/kalori/m1_recognition/export_litert.py`), fp32/fp16/wi8/dyn8 (#11)
- [x] Quantization doğruluk ölçümü (her sürüm için top-1/top-5, ECE): dyn8 = PyTorch top-1 %96,16, 95 MB, CPU 42 ms (#22)
- [x] `app/lib/m1_recognition`: `flutter_litert` ile `FoodClassifier` (`LiteRtFoodClassifier`, #23) — ön işleme `preprocessing.json` ile birebir
  → aynı görüntüde Python ve Dart logit'leri tolerans içinde (golden test, `contracts/examples/`)
- [x] Model dosyası Releases'a (`m1-v1`, `m1_dyn8.tflite`) + SHA-256 → `app/assets/models/manifest.json`; sınıflar ve temperature `app/assets/models/m1_meta.json`

## M2 — Geometri
- [x] Python prototipi: elips fit, eğim, homografi, GrabCut/eşik maskesi, kap türü (#59)
- [x] FPB'de değerlendirme (tabak bulma oranı, Spearman(alan, gram), ham piksel baseline) (#21): val'de tabak bulma %24,
  porsiyon sıralama 0,58 (şans 0,5) — sonuç ve nedenleri `docs/rapor/05-m2-geometri.md`
- [x] `app/lib/m2_geometry`: `opencv_dart` portu (yalnızca gereken OpenCV modülleri) → `GeometryEstimator`
  → Python ile aynı sentetik görüntüde aynı özellikler (golden test: `contracts/examples/m2_geometry_golden.json`) (#30)
- [x] Stretch: derinlik (#35) — tabak çapı/ölçek olumsuz, derinlikle hacim porsiyon sıralamayı 0,51 → 0,65 (FPB);
  rapor `05-m2-geometri.md`. LiteRT dyn8 (28 MB, FPB'de PyTorch ile aynı düzeyde) ve Dart portu (golden) hazır;
  sözleşme alanları (#73) ve `OpenCvGeometryEstimator`'a bağlama tamam; kalan: model yayını (m2-depth-v1),
  manifest + bootstrap (A)
- [x] Stretch: çoklu yemek (#36) — ayrı kaplar: `select_plates`/`extract_plates` (Python + Dart, golden), FPB
  kapsama 0,168 → 0,199; rapor `05-m2-geometri.md`. Uygulamada: `PlateSplitter` (core) + `OpenCvPlateSplitter`;
  `MealFlow.runPhoto` her kabı ayrı öğün olarak ajandan geçirir (widget testleri)
