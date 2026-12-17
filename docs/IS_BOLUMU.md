# İş Bölümü (3 kişi)

Her kişi bir rolün sahibi. "Sahip" = o modülün kodu (Python **ve** Dart), testleri ve rapor bölümü ondan sorulur;
PR'ları en az bir başka kişi inceler. Sahiplik `.github/CODEOWNERS` ile uygulanır, klasörler `docs/YAPI.md`'de.

| Rol | Kişi | Modüller | Ana çıktılar | Ayrıntılı checklist |
|---|---|---|---|---|
| **A — Sistem ve Ajan** | @ahmetefeceyhan | M5, M7, entegrasyon | Flutter uygulaması, modül arayüzleri + bağlama, SQLite, durum makinesi, FunctionGemma fine-tune + `flutter_edge_ai`, iOS/Android CI, ölçümler, demo | [rol-a.md](checklist/rol-a.md) |
| **B — Görüntü** | @AbdullahCaber | M1 (tamamı, LiteRT dahil), M2 | SigLIP2 fine-tune + kalibrasyon, LiteRT dönüşümü + quantization, cihazda sınıflandırıcı, tabak/yemek geometrisi (Python → Dart) | [rol-b.md](checklist/rol-b.md) |
| **C — Öğrenme ve Karar** | @solakoglukoray | M3, M4 (tamamı, Dart dahil), M6, simülasyon | Genel öncül, kişisel Bayesçi model, k-NN, bandit, simülatör, besin tablosu, M3/M4 Dart portları | [rol-c.md](checklist/rol-c.md) |

### Değişiklik kaydı
- **16 Aralık 2026:** LiteRT ile ilgili her şey (dönüşüm, quantization, cihazda çıkarım, hız denemesi) A → **B**.
  M3 ve M4'ün Dart portları ve golden testleri A + C → yalnızca **C**. A bunları `app/lib/core/ports.dart` üzerinden tüketir.

## Modüller arası teslimler

Her rol diğerlerine **arayüz** teslim eder, kod içine girmez (`docs/YAPI.md` → bağımlılık yönü):

| Arayüz (`app/lib/core/ports.dart`) | Uygulayan | Tüketen | Hazır olana kadar |
|---|---|---|---|
| `FoodClassifier` | B | A (M5) | `FakeFoodClassifier` |
| `GeometryEstimator` | B | A (M5) | `FakeGeometryEstimator` |
| `PortionModel` | C | A (M5, slider) | `FakePortionModel` |
| `QuestionPolicy` | C | A (M5) | `RulePolicy` |
| `NutritionTable` | C | A (M5, günlük) | `FakeNutritionTable` |

## Ortak kurallar
- **H1'de (17–20 Aralık) arayüzler donar** (`contracts/` + `app/lib/core/ports.dart`). Değişiklik = ayrı PR + diğer iki kişinin onayı + `schema_version` artışı.
- Herkes kendi modülünün birim testlerini ve `docs/rapor/` altındaki bölümünü yazar.
- Python ↔ Dart eşdeğerliği: M1 (ön işleme/logit), M2, M3, M4 için `contracts/examples/` altındaki girdi/çıktı çiftleri iki tarafta da test edilir ("golden" testler). Portu yapan, modülün sahibidir.
- Her aşamanın (milestone) son günü 30 dk senkron: biten / takılan / arayüz değişiklikleri → `docs/toplanti-notlari.md`.
- Kimse kimseyi beklemez: uygulama `core/fakes.dart` ile baştan sona çalışır, Python tarafı sözleşmelere uyan sahte veriyle.
