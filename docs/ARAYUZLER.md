# Modüller Arası Arayüzler (v1)

Tek doğru kaynak `contracts/*.schema.json` dosyalarıdır; bu belge özetidir. Örnekler `contracts/examples/` altında ve Python + Dart testlerinde kullanılır.

| Sözleşme | Üreten | Tüketen | Dosya |
|---|---|---|---|
| Sınıflandırıcı çıktısı | M1 | M3, M4, M5, k-NN | `classifier_output.schema.json` |
| Geometri özellikleri | M2 | M3, M4 | `geometry_features.schema.json` |
| Gramaj posterior'u | M3 | M4, M5, slider | `gram_posterior.schema.json` |
| Politika kararı | M4 | M5 | `policy_decision.schema.json` |
| Öğün kaydı | M7 | SQLite, dışa aktarım | `meal_log.schema.json` |
| Araç imzaları | M5 | LLM + durum makinesi | `tools.json` |
| Ön işleme | M1 (Python) | M1 (Dart) | `preprocessing.json` |

## Dart modül arayüzleri (`app/lib/core/ports.dart`)

Sözleşmeler modüller arasında akan **veriyi**, ports ise uygulamanın modülleri **nasıl çağırdığını** tanımlar.
İkisi birlikte donar ve birlikte değişir.

| Arayüz | Uygulayan | Metotlar | Sahte sürüm |
|---|---|---|---|
| `FoodClassifier` | M1 (B) | `load()`, `classify(imagePath) → ClassifierOutput` | `FakeFoodClassifier` |
| `GeometryEstimator` | M2 (B) | `measure(imagePath, plateDiameterCm) → GeometryFeatures` | `FakeGeometryEstimator` |
| `PortionModel` | M3 (C) | `posterior(...) → GramPosterior`, `update(..., grams, labelType)`, `toJson()` | `FakePortionModel` |
| `QuestionPolicy` | M4 (C) | `decide(...) → PolicyAction`, `reward(..., r)`, `toJson()` | `RulePolicy` |
| `NutritionTable` | M6 (C) | `load()`, `per100g(classId) → Nutrition?` | `FakeNutritionTable` |

## Sabit kararlar
- Sınıf kimlikleri: `contracts/classes.json` sırası (0–24). Sıra **asla** değişmez.
- Gramaj her yerde **gram** (float); M3 içi hesaplar log-gram uzayında.
- Embedding: 768 boyutlu, L2-normalize, float32. PCA'lı hali M3'e `x` içinde gider (boyut `geometry_features.embedding_pca`).
- Olasılıklar kalibre edilmiş (temperature scaling sonrası) ve toplamı 1.
- Her JSON'da `schema_version`; uyumsuz sürüm → tüketici hata verir.
