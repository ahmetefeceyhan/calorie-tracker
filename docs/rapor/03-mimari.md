# Mimari

_Sahibi: Hep birlikte (taslak: Rol A)_

## Genel bakış

Kalori Ajanı tamamen cihazda çalışır: fotoğraf, öğün günlüğü ve kişisel model telefondan çıkmaz. İnternet yalnızca ilk
açılışta model dosyalarını indirmek için gerekir (SHA-256 ile doğrulanır).

Bir öğünün yolu:

```
fotoğraf ──► M1 tanıma ──► top-k sınıf + 768-d embedding
        └──► M2 geometri ─► tabak elipsi, yemek/tabak alan oranı, (derinlik) hacim oranı
                                  │
         M3 kişisel model ◄───────┘  log g = μ_c + βᵀx  →  gram tahmini + %90 aralık
                │
         M4 soru politikası ──► hangi soru? (top-k göster / sor-ma / tabak sor / hızlı kayıt / dar-geniş slider)
                │
         M5 ajan ──► kullanıcıyla etkileşim ──► günlük (M6 besin değeri) ──► M3 ve M4 güncellenir
```

| Modül | Ne yapar | Cihazda |
|---|---|---|
| M1 Tanıma | SigLIP2-base + lineer baş, TurkishFoods-25 (25 sınıf), temperature ile kalibre | LiteRT (`m1_dyn8.tflite`) |
| M2 Geometri | Tabak elipsi, perspektif, yemek maskesi; isteğe bağlı derinlik modeliyle hacim; çoklu kap | OpenCV (`opencv_dart`), LiteRT (derinlik) |
| M3 Kişisel model | Bayesçi lineer regresyon, genel öncülden (FPB + Nutrition5k) başlar, kullanıcının etiketleriyle güncellenir | Dart |
| M4 Soru politikası | Kural politikasıyla ısınan lineer Thompson sampling | Dart |
| M5 Ajan | Deterministik durum makinesi + serbest metin için FunctionGemma 270M | Dart (+ `.litertlm`) |
| M6 Besin tablosu | 25 sınıf için 100 g değerleri (USDA FDC'den tarif varsayımıyla) | CSV asset |
| M7 Uygulama | Ekranlar, SQLite günlük, yedekleme, model indirme | Flutter |

## Kod yapısı ve bağımlılık kuralı

Ayrıntı: `docs/YAPI.md`. Özet:

- **Portlar ve adaptörler.** Her modül `app/lib/core/ports.dart`'taki bir arayüzü uygular (`FoodClassifier`,
  `GeometryEstimator`, `PortionModel`, `QuestionPolicy`, `NutritionTable`, `PlateSplitter`).
- **M5 ve M7 somut modül sınıflarını hiç import etmez.** Somut sınıflar yalnızca `bootstrap.dart`'ta (tek composition
  root) adıyla geçer.
- **Sahte modüller.** Her arayüzün deterministik sahtesi var (`core/fakes.dart`). Üç kişi birbirini beklemeden çalıştı:
  uygulama ilk günden sahtelerle uçtan uca çalıştı, gerçek modüller hazır oldukça tek satırla değiştirildi. MVP'de
  (`v0.1-mvp`, 23 Aralık) uygulamada sahte modül kalmadı; sahteler yalnız testlerde kullanılıyor.
- **Sözleşmeler.** Modüller arası veri `contracts/*.schema.json` ile tanımlıdır. Python ve Dart aynı şemaları ve aynı
  golden örnekleri (`contracts/examples/`) test eder; bir taraf değişirse öbürünün testi kırılır.
- **Python ↔ Dart eşitliği.** Eğitim ve simülasyon Python'da, çıkarım Dart'ta. Aynı sayıyı üretmesi gereken her
  hesabın iki dilde de testi var:
  - M1 ön işleme
  - M2 geometri özellikleri
  - M3 `x` vektörü ve posterior
  - M4 LinTS eylem dizisi ve ödül
  - M5 bağlam metni ve araç doğrulaması

## Veri akışı ve kalıcılık

- **Öğün günlüğü:** SQLite (`meal_log.schema.json`).
  - Her kayıt yenilen gramı (`tabaktaki gram × yenilen oran`) ve etiketin türünü (oynatıldı / dokunulmadı / tartıldı) tutar.
  - M3 ise tabaktaki gramı öğrenir: o değer güncelleme anında ajandan gelir.
  - Modelin o anki top-1 tahmini de yazılır (`top1_class_id`, M4'ün `past_corrections` bağlamı).
- **Model durumu:** M3 posterior'u, M4 bandit parametreleri ve ayarlar aynı veritabanında JSON olarak saklanır; her
  güncellemeden sonra yazılır.
- **Yedek:** tek JSON dosyası (öğünler + model durumu). Kullanıcı paylaşır ya da geri yükler.

## Model dosyaları

Büyük ağırlıklar depoda ve uygulama paketinde **yoktur**. `app/assets/models/manifest.json` her model için URL,
SHA-256 ve boyut tutar; indirme ekranı dosyayı `.part` olarak indirir, hash doğruysa yerine koyar.

| Model | Boyut | Zorunlu |
|---|---|---|
| M1 sınıflandırıcı | 95 MB | evet |
| M2 derinlik | 28 MB | hayır: yoksa hacim alanları boş kalır |
| M5 dil modeli | — | hayır: yoksa ajan yalnızca durum makinesiyle çalışır |

## Bileşen diyagramı

![Bileşen diyagramı](fig/03-mimari.png)

_Şekil 3.1. Bileşenler ve bağımlılık yönü._
- Ekranlar (M7) ve ajan (M5) yalnız `core/ports.dart` arayüzlerini görür.
- Modüller (M1–M4, M6) bu arayüzleri uygular; somut sınıflar yalnız `bootstrap.dart`'ta bağlanır.
- Model dosyaları ilk açılışta GitHub Releases'tan indirilip SHA-256 ile doğrulanır.
- Günlük ve kişisel model durumu cihazdaki SQLite'ta kalır.

Figür kaynağı: `python -m kalori.report.architecture`.
