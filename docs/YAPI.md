# Depo Yapısı ve Kurallar

Bu belge "bu dosya nereye gider?" ve "bunu kim değiştirir?" sorularının tek cevabıdır.
Yapıyı değiştiren bir PR bu belgeyi de günceller.

## 1. Üst düzey

```
calorie-tracker/
├── app/              Flutter uygulaması — telefonda çalışan HER ŞEY
├── ml/               Python — eğitim, prototip, öncül fit'i, simülasyon, golden üretimi
├── contracts/        Modüller arası JSON sözleşmeleri — TEK DOĞRU KAYNAK
├── data/             Veri setlerinin indirme talimatları (veri commit'lenmez)
├── docs/             Plan, iş bölümü, checklist'ler, rapor bölümleri
├── scripts/          Yardımcı betikler (sözleşme senkronu, GitHub issue üretimi)
├── .github/          CI, CODEOWNERS, PR/issue şablonları
├── Makefile          setup / test / lint / format kısayolları
├── .editorconfig     Satır sonu, girinti, satır uzunluğu (120)
└── .gitattributes    LF satır sonu, ikili dosyalar
```

Modül numaraları (M1–M7) **Python ve Dart'ta aynı klasör adıyla** geçer. Bir modülü aramak için
adını iki tarafta da aynı yerde bulursunuz:

| Modül | Sahip | Python (`ml/src/kalori/`) | Dart (`app/lib/`) | Dart testi (`app/test/`) |
|---|---|---|---|---|
| M1 Tanıma | B | `m1_recognition/` | `m1_recognition/` | `m1_recognition/` |
| M2 Geometri | B | `m2_geometry/` | `m2_geometry/` | `m2_geometry/` |
| M3 Kişisel model | C | `m3_personal/` | `m3_personal/` | `m3_personal/` |
| M4 Soru politikası | C | `m4_policy/` | `m4_policy/` | `m4_policy/` |
| M5 Ajan | A | `m5_agent/` | `m5_agent/` | `m5_agent/` |
| M6 Besin tablosu | C | — | `m6_nutrition/` | `m6_nutrition/` |
| M7 Uygulama/ekranlar | A | — | `m7_app/`, `data/` | `m7_app/`, `data/` |
| Simülasyon | C | `sim/` | — | — |

Sahiplik GitHub'da `.github/CODEOWNERS` ile uygulanır: bir modülün klasörüne dokunan PR'a sahibi otomatik reviewer olur.

## 2. `app/` — Flutter

```
app/lib/
├── main.dart              Yalnızca: bootstrap() → runApp(). Mantık YOK.
├── bootstrap.dart         Composition root: hangi modülün gerçek, hangisinin sahte olduğu BURADA seçilir.
├── core/                  ORTAK — üç rolün onayıyla değişir
│   ├── contracts.dart     contracts/*.schema.json'ın Dart veri sınıfları
│   ├── ports.dart         Modül arayüzleri: FoodClassifier, GeometryEstimator, PortionModel, QuestionPolicy, NutritionTable
│   ├── services.dart      AppServices: tüm modüller, yalnızca arayüz tipleriyle (M5/M7 bunu alır)
│   └── fakes.dart         Her arayüzün sahte (deterministik) sürümü — A
├── m1_recognition/        B — FoodClassifier'ı uygular (flutter_litert)
├── m2_geometry/           B — GeometryEstimator'ı uygular (opencv_dart)
├── m3_personal/           C — PortionModel'i uygular
├── m4_policy/             C — QuestionPolicy'yi uygular (RulePolicy → LinTS)
├── m5_agent/              A — tools.dart (araç tanımları), app_agent_tools.dart (gerçek araçlar),
│                              user_interaction.dart (M7'nin uyguladığı soru kapısı), state_machine.dart, LLM ajanı
├── m6_nutrition/          C — NutritionTable'ı uygular
├── m7_app/                A — app.dart (MaterialApp), meal_flow.dart (foto → ajan → öğün), screen_interaction.dart
│                              (UserInteraction'ın ekranlı sürümü), photo_capture.dart, class_names.dart, screens/
└── data/                  A — db.dart (SQLite, sürüm/migration), MealRepository, ModelStateStore (M3/M4 durumu), export.dart (JSON yedek)
app/test/                  lib/ ile AYNI klasör yapısı (test/m3_personal/... gibi)
app/android/, app/ios/     `flutter create` çıktısı — A. Elle değişiklik yalnızca izin/ayar gerektiğinde (aşağıda)
app/assets/
├── contracts/             contracts/*.json'ın KOPYASI — elle düzenlenmez (scripts/sync_contracts.sh)
├── models/                Küçük model yan dosyaları (ör. m3_priors.json). Büyük ağırlıklar burada DEĞİL.
└── nutrition/             turkishfoods25.csv — C
```

### Bağımlılık yönü (en önemli kural)

```
         m7_app (ekranlar) ──┐
                             ├──► core/ports.dart ◄── m1, m2, m3, m4, m6 (uygular)
         m5_agent (ajan) ────┘          │
                                        ▼
                               core/contracts.dart
```

- `m5_agent/` ve `m7_app/`, `m1`–`m6`'nın **somut sınıflarını import etmez**; yalnızca `core/ports.dart`'ı kullanır.
- `m1`–`m6` birbirini import etmez. Ortak veri tipi gerekiyorsa `core/contracts.dart`'a girer (sözleşme PR'ı).
- Somut sınıflar yalnızca `bootstrap.dart`'ta adıyla geçer.
- Sonuç: her rol kendi modülünü diğerlerini beklemeden yazar; modül hazır olana kadar uygulama `core/fakes.dart` ile çalışır.
  Gerçek sürüm gelince değişen tek satır `bootstrap.dart`'tadır.

### Bağımlılıklar (paketler)

- Bir paket, onu **ilk kullanan PR'da** eklenir — "ileride lazım olur" diye eklenmez. Sebep: `opencv_dart` gibi paketler
  `flutter test` sırasında OpenCV'yi kaynaktan derler; kullanılmadan eklenirse herkesin testi dakikalarca yavaşlar.
- Sürüm `^x.y.z` biçiminde yazılır; **`pubspec.lock` commit'lenir**; CI `--enforce-lockfile` ile kurar.
- Planlanan paketler (Aralık 2026 itibarıyla bakımı süren adlarıyla):

| Paket | Modül | Ekleyen | Not |
|---|---|---|---|
| `image_picker`, `path_provider`, `path` | M7 | A | ✅ #10. `camera` yerine `image_picker`: sistem kamerası + galeri tek pakette, izin akışı hazır |
| `sqflite` (+ testte `sqflite_common_ffi`) | M7 `data/` | A | ✅ #19 |
| `share_plus`, `file_picker` | M7 ayarlar | A | ✅ #19: yedeği paylaş / yedek dosyası seç |
| `http`, `crypto` | M7 | A | Model indirme + SHA-256 |
| `flutter_litert`, `image` | M1 | B | ✅ #23. `flutter_litert`, `tflite_flutter`'ın yerine geçti (o paket bırakıldı); `image`: JPEG çözme + EXIF + box resize (ön işleme v2) |
| `opencv_dart` | M2 | B | ✅ #30. Yalnızca `imgproc` + `imgcodecs` (`pubspec.yaml` → `hooks.user_defines.dartcv4`). `flutter test` C++ katmanını derler: Windows'ta **VS Build Tools (Desktop development with C++)**, Mac'te Xcode gerekir |
| `flutter_edge_ai`, `flutter_edge_ai_litertlm` | M5 | A | ✅ #28. `flutter_gemma`'nın yeni adı (o paket bırakıldı); `.litertlm` motoru ayrı pakette. Yalnız arm64 |

### UI

`package:flutter/material.dart` Flutter 3.47'den beri kullanımdan kalkıyor; ekranlar `package:material_ui/material_ui.dart` kullanır.

## 3. `ml/` — Python

```
ml/
├── pyproject.toml         Bağımlılıklar: temel | [dev] | [train] (B) | [agent] (A)
├── configs/               m1.yaml (B), m3.yaml (C), m4.yaml (C), splits/ (B, sabit seed)
├── src/kalori/
│   ├── contracts.py       Şema yükleme + doğrulama — her modül çıktısını buradan geçirir
│   ├── m1_recognition/    B — train, calibrate, eval, export_litert, make_classes
│   ├── m2_geometry/       B — features.py (OpenCV prototip)
│   ├── m3_personal/       C — bayes, knn, prior_fit, make_golden
│   ├── m4_policy/         C — bandit (rule_policy, LinTS)
│   ├── m5_agent/          A — generate_dialogs, finetune_functiongemma
│   └── sim/               C — sanal kullanıcılar, öğrenme eğrisi
├── tests/                 test_<modül>.py — CI'da çalışır, GPU/veri GEREKTİRMEZ
├── notebooks/             Keşif. Notebook'tan rapora giren her sonuç bir betiğe taşınır.
└── runs/, checkpoints/    (gitignore) eğitim çıktıları
```

- Betikler modül olarak çalıştırılır: `python -m kalori.m3_personal.make_golden`.
- Testler veri seti veya GPU istemez; gerçek veri gerektiren kontroller `@pytest.mark.skipif` ile atlanır.

## 4. `contracts/` — sözleşmeler

- `*.schema.json`: modül çıktıları (JSON Schema 2020-12); `agent_context`: LLM ajanının gördüğü durum. `tools.json`: M5 araç imzaları. `classes.json`: sınıf sırası (değişmez).
- `examples/`: **golden** girdi/çıktı çiftleri. Python üretir (`make_golden.py`), Python **ve** Dart testi aynı dosyayı okur.
- Dart çalışma zamanı kopyası: `app/assets/contracts/` ← `scripts/sync_contracts.sh`. CI `--check` ile farkı yakalar.
- Değişiklik = ayrı PR + `schema_version` artışı + üç rolün onayı + Python ve Dart tarafı aynı PR'da güncel.

## 5. Model ve veri dosyaları

- Hiçbir model ağırlığı (`*.tflite`, `*.litertlm`, `*.pt`, `*.safetensors`…) ve veri seti git'e girmez (`.gitignore`).
- Model ağırlıkları GitHub Releases'a yüklenir; uygulama ilk açılışta indirir ve SHA-256 ile doğrular.
  Her yeni model sürümü için: dosya adı + boyut + SHA-256, release notuna ve indirme listesine yazılır.
  İndirme listesi: `app/assets/models/manifest.json` (`id`, `file`, `url` (https), `sha256`, `bytes`, `title`,
  `required`). `required: false` = dil modeli; inmeden uygulama LLM'siz çalışır. Dosya adı değişirse yeniden indirilir.
- Veri setleri `data/raw/` altına elle indirilir; kaynak, sürüm ve lisans `data/README.md` tablosuna yazılır.
- Tek istisna: ajanın elle yazılmış test seti `data/m5_agent/dialogs_test.jsonl` commit'lenir (`docs/AJAN_DIYALOG.md`).

## 6. Araç sürümleri

| Araç | Sürüm | Nerede sabit |
|---|---|---|
| Flutter | 3.50.3 (Dart 3.14) | `.github/workflows/flutter.yml`, `app/pubspec.yaml` (`flutter: ">=3.50.0"`) |
| Python | 3.11 | `ml/.python-version`, `ml/pyproject.toml`, `.github/workflows/python.yml` |
| Biçim | ruff format / dart format, satır 120 | `ml/pyproject.toml`, `app/analysis_options.yaml` |

### Platform kimlikleri

| | Android | iOS |
|---|---|---|
| Uygulama kimliği | `io.github.ahmetefeceyhan.kalori_ajan` | `io.github.ahmetefeceyhan.kaloriAjan` (iOS `_` kabul etmez) |
| En düşük sürüm | `minSdk = 30` (Android 11; dil modeli kütüphanesi bunu istiyor, #28) | `IPHONEOS_DEPLOYMENT_TARGET = 15.0` |

Bir paket daha yüksek bir en düşük sürüm isterse (ör. `flutter_edge_ai`, `flutter_litert`), onu ekleyen PR bu değeri
yükseltir ve bu tabloyu günceller. Kamera izni gibi platform ayarları (`AndroidManifest.xml`, `Info.plist`) de o
özelliği getiren PR'da eklenir.

## 7. Adlandırma

| Ne | Kural | Örnek |
|---|---|---|
| Branch | `<rol>/<modül>-<kısa-açıklama>` | `a/m7-slider`, `b/m1-litert`, `c/m3-knn` |
| Commit | `<modül>: <ne yaptı>` | `m5: free text yolu`, `contracts: geometry v2` |
| Dart dosya | `snake_case.dart`, test: `<ad>_test.dart` | `state_machine_test.dart` |
| Python dosya | `snake_case.py`, test: `test_<modül>.py` | `test_m3.py` |
| JSON alanları | `snake_case`, birim sonekli | `mean_g`, `latency_ms`, `plate_diameter_cm` |
| Belgeler | Türkçe; kod tanımlayıcıları İngilizce | |
