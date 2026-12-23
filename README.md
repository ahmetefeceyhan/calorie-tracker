# Kalori Ajanı — Cihaz İçi, Agentic Kalori Takibi

Yemeğin fotoğrafını çek → uygulama yemeği tanır → gramajı tahmin eder → slider ile onayla → öğün günlüğe yazılır.
Her şey **telefonda** çalışır (iOS + Android); sunucu yok, API yok.

> AID401 Fundamentals of Computer Vision grup projesi (Hacettepe Üniversitesi, Güz 2026) · Sürüm **v1.0** ·
> Rapor: [docs/rapor/](docs/rapor/) · Değişiklikler: [CHANGELOG.md](CHANGELOG.md)

## Dene

- **Android:** [Releases](https://github.com/ahmetefeceyhan/calorie-tracker/releases/tag/v1.0) sayfasından
  `kalori-ajan-v1.0.apk`'yı indirip kur ("bilinmeyen kaynaklar" izni gerekir). İlk açılışta yemek tanıma modeli
  (~95 MB) ve isteğe bağlı derinlik modeli (~28 MB) indirilir; sonrasında internet gerekmez.
- **iPhone:** App Store sürümü yok. macOS + Xcode ile kaynaktan derlenir (aşağıda "Geliştirme"), ücretsiz Apple
  hesabıyla kendi telefonuna kurulabilir.

Uygulama 25 Türk yemeğini tanır (TurkishFoods-25). Fotoğraf, günlük ve kişisel model telefondan çıkmaz; yedek
Ayarlar'dan JSON olarak alınır.

## Sonuçlar (özet)

| Parça | Sonuç | Ayrıntı |
|---|---|---|
| Tanıma (M1) | test top-1 **%96,2**; iPhone'da çıkarım 20 ms, fotoğraftan olasılıklara 0,5 sn | [04](docs/rapor/04-m1-tanima.md), [09](docs/rapor/09-degerlendirme.md) |
| Geometri (M2) | tabak bulma + alan oranı; derinlikle ölçekten bağımsız hacim (FPB porsiyon sıralaması 0,51 → 0,65); çoklu kap | [05](docs/rapor/05-m2-geometri.md) |
| Kişisel gramaj (M3) | sınıfta 10+ etiketle log-MAE 0,341 → **0,173**; %90 aralık %94–98 kapsar | [06](docs/rapor/06-m3-kisisel-model.md) |
| Soru politikası (M4) | kural politikasını geçer, "hiç sorma" ile eşit | [07](docs/rapor/07-m4-bandit.md) |
| Ajan (M5) | durum makinesi + isteğe bağlı FunctionGemma | [08](docs/rapor/08-m5-ajan.md) |

Neyin işe yarayıp neyin yaramadığı: [docs/rapor/11-sonuc.md](docs/rapor/11-sonuc.md).

## Üç katkı
1. **Agentic akış (M5):** FunctionGemma 270M hangi CV aracının çağrılacağına ve kullanıcıya ne zaman soru sorulacağına karar verir. LLM yoksa ya da başarısız olursa aynı araçları deterministik bir durum makinesi çağırır.
2. **Kişiselleştirilmiş gramaj (M2 + M3):** Tabağı referans alan algoritmik geometri ve kullanıcıya özel hiyerarşik Bayesçi model. Slider'dan gelen her değer bir etiket olur.
3. **Soru sorma politikası (M4):** Kullanıcı eforu ile tahmin hatası arasındaki dengeyi lineer Thompson sampling ile öğrenen contextual bandit.

## Depo yapısı
```
app/         Flutter uygulaması — telefonda çalışan her şey (modül klasörleri m1…m7)
ml/          Python — eğitim, geometri prototipi, öncüller, bandit, simülasyon
contracts/   Modüller arası JSON sözleşmeleri + golden örnekler (tek doğru kaynak)
docs/        Yapı, iş bölümü, checklist'ler, yol planı, rapor bölümleri
data/        Veri setlerinin indirme talimatları (veri commit'lenmez)
scripts/     Sözleşme senkronu, GitHub label/milestone/issue oluşturma
```
Ayrıntı ve kurallar: **[docs/YAPI.md](docs/YAPI.md)**.

## Modüller
| Modül | İş | Rol | Python (`ml/src/kalori/`) | Dart (`app/lib/`) |
|---|---|---|---|---|
| M1 | Tanıma (SigLIP2-base → LiteRT) | B | `m1_recognition` | `m1_recognition` |
| M2 | Tabak + yemek geometrisi (OpenCV) | B | `m2_geometry` | `m2_geometry` |
| M3 | Kişisel Bayesçi gramaj modeli + k-NN | C | `m3_personal` | `m3_personal` |
| M4 | Soru politikası (LinTS bandit) | C | `m4_policy` | `m4_policy` |
| M5 | Ajan (FunctionGemma + durum makinesi) | A | `m5_agent` | `m5_agent` |
| M6 | Besin tablosu (USDA FoodData Central) | C | — | `m6_nutrition`, `assets/nutrition` |
| M7 | Ekranlar + SQLite günlük | A | — | `m7_app`, `data` |

## Geliştirme

Gerekenler: Python 3.11, Flutter 3.50.3 (Dart 3.14). iOS build için macOS.

```bash
make setup   # ml/.venv + flutter pub get
make test    # Python + Dart testleri
make lint    # CI'daki kontrollerin aynısı — PR açmadan önce
```

Make yoksa:

```bash
cd ml && python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]" && pytest
```

```bash
cd app && flutter pub get && flutter test
```

## Belgeler
- [docs/YAPI.md](docs/YAPI.md) — klasörler, bağımlılık yönü, paket ve adlandırma kuralları
- [docs/IS_BOLUMU.md](docs/IS_BOLUMU.md) — roller, sahiplikler, modüller arası teslimler
- [docs/checklist/](docs/checklist/) — rol başına ayrıntılı, kabul kriterli görev listeleri
- [docs/YOL_PLANI.md](docs/YOL_PLANI.md) — haftalık plan ve MVP tanımı
- [docs/ARAYUZLER.md](docs/ARAYUZLER.md) — JSON sözleşmeleri ve Dart modül arayüzleri
- [CONTRIBUTING.md](CONTRIBUTING.md) — branch, commit, PR kuralları
- [docs/rapor/](docs/rapor/) — proje raporu (giriş → modüller → değerlendirme → sonuç)
- [docs/DEMO.md](docs/DEMO.md) — demo senaryosu ve prova listesi
- [docs/LISANSLAR.md](docs/LISANSLAR.md) — veri, model ve paket lisansları

## Atıf
Kullanırsanız [CITATION.cff](CITATION.cff)'e göre atıf verin (GitHub sağ menüde "Cite this repository").

## Lisans
Kod: MIT ([LICENSE](LICENSE)). Model ve veri dosyaları kendi lisanslarındadır: M3 öncülü Food Portion Benchmark'tan (CC BY-NC 4.0) türetildiği için uygulama şu hâliyle **ticari kullanıma kapalıdır**. Gemma model dosyaları Gemma kullanım şartlarına tabidir; depoya konmaz, ilk açılışta indirilir. Ayrıntı: [docs/LISANSLAR.md](docs/LISANSLAR.md).
