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
- [ ] PyTorch → LiteRT dönüşüm hattı (`ml/src/kalori/m1_recognition/export_litert.py`), fp32/fp16/int8
- [ ] Quantization doğruluk ölçümü (her sürüm için top-1/top-5, ECE)
- [ ] `app/lib/m1_recognition`: `flutter_litert` ile `FoodClassifier` — ön işleme `preprocessing.json` ile birebir
  → aynı görüntüde Python ve Dart logit'leri tolerans içinde (golden test, `contracts/examples/`)
- [ ] Model dosyası Releases'a + SHA-256 → A'ya teslim (indirme listesi)

## M2 — Geometri
- [ ] Python prototipi: elips fit, eğim, homografi, GrabCut/eşik maskesi, kap türü
- [ ] FPB'de değerlendirme (tabak bulma oranı, Spearman(alan, gram), ham piksel baseline)
- [ ] `app/lib/m2_geometry`: `opencv_dart` portu (yalnızca gereken OpenCV modülleri) → `GeometryEstimator`
  → Python ile aynı sentetik görüntüde aynı özellikler (golden test)
- [ ] Stretch: derinlikten tabak çapı, çoklu yemek
