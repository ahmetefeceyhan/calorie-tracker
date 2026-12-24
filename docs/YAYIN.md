# Açık kaynak yayını v1.0 (#42)

Depo zaten herkese açık; v1.0, teslim edilen hâlin etiketlenmiş ve kurulabilir bir sürümüdür.

## Kontrol listesi

- [ ] `main` güncel; `make lint` ve `make test` yerelde temiz (CI kapalı)
- [ ] `app/pubspec.yaml` → `version: 1.0.0+1`
- [ ] README: "Dene", sonuç özeti, belge bağlantıları; [CHANGELOG.md](../CHANGELOG.md), [CITATION.cff](../CITATION.cff)
- [ ] Lisanslar: [LISANSLAR.md](LISANSLAR.md) güncel; derinlik modelinin lisans notu release açıklamasında (aşağıda)
- [ ] `m2-depth-v1` release açıklamasındaki "Apache-2.0" ifadesi kaldırıldı (metric checkpoint için doğrulanmadı;
  yerine aşağıdaki notun derinlik maddesi)
- [ ] Android APK derlendi ve telefonda kurulup açıldı (aşağıda)
- [ ] GitHub release `v1.0` yayımlandı: APK + aşağıdaki not
- [ ] Depo açıklaması ve konu etiketleri (aşağıda)
- [ ] Rapor PDF'i release'e eklendi: `cd ml && pip install -e ".[report]" && python -m kalori.report.build_pdf`
  → `ml/runs/rapor/rapor.pdf` (Chrome gerekir; yoksa aynı yerdeki HTML tarayıcıdan PDF'e basılır)

## Android APK

Windows'ta, `app/` klasöründe:

```powershell
flutter clean
flutter build apk --release --target-platform android-arm64 --split-per-abi
```

Çıktı: `build\app\outputs\flutter-apk\app-arm64-v8a-release.apk` → `kalori-ajan-v1.0.apk` diye yeniden adlandır.
Release derlemesi Flutter'ın varsayılan debug anahtarıyla imzalanır (`android/app/build.gradle.kts`): yandan
yükleme için yeterli, Play Store için değil. Yüklemeden önce bir telefona `adb install -r kalori-ajan-v1.0.apk` ile
kurup açıldığını ve modelleri indirdiğini kontrol et (release derlemesinde internet izni `AndroidManifest.xml`'de var).

SHA-256'yı release notuna yaz:

```powershell
Get-FileHash kalori-ajan-v1.0.apk -Algorithm SHA256
```

## Release

GitHub → Releases → Draft a new release:

- **Tag:** `v1.0` (yeni, `main` üzerinde) · **Title:** `Kalori Ajanı v1.0`
- **Dosya:** `kalori-ajan-v1.0.apk`
- **Set as the latest release:** işaretli (model release'leri `m1-v1`, `m2-depth-v1` latest olmamalı)
- **Not:**

```markdown
Cihaz içi, agentic kalori takibi — AID401 Fundamentals of Computer Vision grup projesi (Hacettepe, Güz 2026).

**Kurulum (Android):** `kalori-ajan-v1.0.apk`'yı indirip kur. İlk açılışta yemek tanıma modeli (~95 MB, release
`m1-v1`) ve isteğe bağlı derinlik modeli (~28 MB, `m2-depth-v1`) indirilir ve SHA-256 ile doğrulanır.
iPhone: kaynaktan derleme (README → Geliştirme).

SHA-256 (APK): `<Get-FileHash çıktısı>`

Neler var: [CHANGELOG.md](CHANGELOG.md) · Rapor: [docs/rapor/](docs/rapor/) · Demo: [docs/DEMO.md](docs/DEMO.md)

**Lisans:** kod MIT. Model ve veri dosyaları kendi lisanslarında ([docs/LISANSLAR.md](docs/LISANSLAR.md)):
- Kişisel gramaj öncülü Food Portion Benchmark'tan (CC BY-NC 4.0) türetildi → uygulama bu hâliyle **ticari kullanıma
  kapalı**.
- Derinlik modeli (`m2_depth_dyn8.tflite`) Depth Anything V2 Metric Indoor Small'dan dönüştürüldü. Yukarı akış Small
  modeli için Apache-2.0 diyor, metric checkpoint'in kartında lisans yazmıyor; dosya araştırma/eğitim amaçlı ve
  olduğu gibi sunulur. Model isteğe bağlıdır: inmezse uygulama derinliksiz çalışır.
```

## Depo ayarları (sahibi)

Ana sayfada sağdaki ⚙ (About):

- **Description:** `On-device, agentic calorie tracking: food recognition, plate geometry + depth, personal portion
  model and question policy — Flutter (iOS + Android), LiteRT, OpenCV.`
- **Topics:** `flutter`, `on-device-ml`, `food-recognition`, `portion-estimation`, `litert`, `opencv`,
  `contextual-bandit`, `computer-vision`
- **Releases** ve **Packages** kutuları açık; Website boş.
