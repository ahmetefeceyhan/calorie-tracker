# Modüller Arası Arayüzler (v1, 18 Aralık'ta dondu)

Tek doğru kaynak `contracts/*.schema.json` dosyalarıdır; bu belge özetidir. Örnekler `contracts/examples/` altında ve Python + Dart testlerinde kullanılır.

| Sözleşme | Üreten | Tüketen | Dosya |
|---|---|---|---|
| Sınıflandırıcı çıktısı | M1 | M3, M4, M5, k-NN | `classifier_output.schema.json` |
| Geometri özellikleri | M2 | M3, M4 | `geometry_features.schema.json` |
| Gramaj posterior'u | M3 | M4, M5, slider | `gram_posterior.schema.json` |
| Politika kararı | M4 | M5 | `policy_decision.schema.json` |
| Öğün kaydı | M7 | SQLite, dışa aktarım | `meal_log.schema.json` |
| Araç imzaları | M5 | LLM + durum makinesi | `tools.json` |
| Ajanın bağlamı | M5 | FunctionGemma (eğitim + cihaz) | `agent_context.schema.json` |
| Ön işleme | M1 (Python) | M1 (Dart) | `preprocessing.json` |

## Dart modül arayüzleri (`app/lib/core/ports.dart`)

Sözleşmeler modüller arasında akan **veriyi**, ports ise uygulamanın modülleri **nasıl çağırdığını** tanımlar.
İkisi birlikte donar ve birlikte değişir.

| Arayüz | Uygulayan | Metotlar | Sahte sürüm |
|---|---|---|---|
| `FoodClassifier` | M1 (B) | `load()`, `classify(imagePath) → ClassifierOutput` | `FakeFoodClassifier` |
| `GeometryEstimator` | M2 (B) | `measure(imagePath, plateDiameterCm) → GeometryFeatures` | `FakeGeometryEstimator` |
| `PortionModel` | M3 (C) | `posterior(classId, cls, geo) → GramPosterior`, `update(..., grams, labelType)`, `toJson()`, `restore(state)` | `FakePortionModel` |
| `QuestionPolicy` | M4 (C) | `decide(PolicyContext) → PolicyAction`, `reward(action, PolicyContext, r)`, `toJson()`, `restore(state)` | `RulePolicy` |
| `NutritionTable` | M6 (C) | `load()`, `per100g(classId) → Nutrition?`, `per100gByName(name) → Nutrition?` | `FakeNutritionTable` |

## Sabit kararlar
- Sınıf kimlikleri: `contracts/classes.json` sırası (0–24). Sıra **asla** değişmez.
- Gramaj her yerde **gram** (float); M3 içi hesaplar log-gram uzayında.
- Embedding: 768 boyutlu, L2-normalize, float32. PCA'sını **M3 kendisi** alır (aşağıda); geometri çıktısında embedding yok.
- Olasılıklar kalibre edilmiş (temperature scaling sonrası) ve toplamı 1.
- Her JSON'da `schema_version`; uyumsuz sürüm → tüketici hata verir.

## 18 Aralık kararları

### M3 özellik vektörü `x` (sahibi C)
- `x`'i `PortionModel` kendisi kurar: `posterior(classId, cls, geo)` ve `update(...)` ham `ClassifierOutput` ve
  `GeometryFeatures` alır. Telefonda M2 yalnızca fotoğrafı gördüğü için embedding'i M2 taşıyamaz;
  `geometry_features.embedding_pca` bu yüzden kaldırıldı.
- PCA: C fit eder, öncülü fit ettiği görüntülerin (FPB + Nutrition5k, kapsama için TF-25 train) M1 embedding'leriyle.
  Embedding'ler B'nin M1 modeliyle çıkarılır (`ml/src/kalori/m1_recognition`). B'nin son modeli gelene kadar
  hazır SigLIP2-base embedding'leri kullanılır, son model gelince PCA ve öncül yeniden fit edilir.
  Boyut `ml/configs/m3.yaml: pca_dim`. Çıktı: `app/assets/models/m3_pca.json` (ortalama + bileşenler).
- **Kesin tanım** (11 boyut, `pca_dim = 8`):
  `x = [plate_found, plate_found ? log(A) − ref : 0, container == bowl, embedding_pca[0..7]]`
  - `log(A) = log_area_ratio + 2·log(plate_diameter_cm) + log(π/4)` (A = yemek alanı, cm²).
  - `ref`: tek global sabit, öncülün fit edildiği tüm eğitim verisinin ortalama `log(A)` değeri; `m3_priors.json`'da durur.
  - Sınıf farkları `x`'te değil, sınıf başına sabit terimde (`μ_c`) kalır.
- Python'da `x`'i üreten tek bir fonksiyon olur; Dart portu aynı sayıları üretir (golden test, `contracts/examples/`).

### `past_corrections` (M4 bağlamı, hesaplayan A)
- `QuestionPolicy.decide/reward` artık `PolicyContext` alır (`policy_decision.context` ile alan alan aynı).
  M5 kurar: `app/lib/m5_agent/policy_context.dart`.
- `margin12 = p(top-1) − p(top-2)` (tek aday varsa p(top-1)).
- `past_corrections = (k + m·p0) / (n + m)`
  - `n`: kullanıcının **top-1 tahmini bu sınıf olan** son 20 öğünü (20'den azsa hepsi).
  - `k`: bu öğünlerden sınıfın düzeltildiği öğün sayısı.
  - `m = 5`, `p0 = 0.2` (tek bir config değerinde durur). Geçmiş yoksa sonuç `p0`.
  - Simülatör (C) birebir aynı tanımı kullanır.
- Uygulama: `meal_log.top1_class_id` (isteğe bağlı) sınıflandırıcının top-1 tahminini tutar. Dart
  `PastCorrections.of` (`app/lib/m5_agent/policy_context.dart`), Python `kalori.m4_policy.past_corrections`;
  değerler `ml/configs/m4.yaml: past_corrections`. İki dil aynı senaryolarla test ediliyor.
  `top1_class_id`'si olmayan öğün (fotoğrafsız ya da eski) sayılmaz.

### Kalıcılık (`toJson` / `restore`)
- `toJson()` yalnızca **kullanıcı durumunu** yazar (M3: kişisel parametreler + k-NN hafızası; M4: bandit A, b,
  sayaçlar). Genel öncül ve PCA asset'ten yüklenir, JSON'a girmez.
- JSON'da `type` ve `version` anahtarları zorunlu. `restore(state)` tanımadığı `type`/`version` gelirse hata
  fırlatmaz, durumu sıfırlar (kişisel model kaybolur, uygulama çalışır).
- M3'te `version`, `m3_priors.json` ve `m3_pca.json`'ın `version` alanlarını da içerir: PCA ya da öncül yeniden fit
  edilince eski `θ` yanlış uzayda kullanılmaz, model sıfırdan başlar.
- A: her `update_personal_model`'den sonra `toJson` → SQLite (`m3_state`, `m4_state`); açılışta `restore` (#19).

### Adla besin arama
- `NutritionTable.per100gByName(name)`: "Hiçbiri" yolu ve ajanın `lookup_nutrition(name)` çağrısı. Büyük/küçük harf ve
  Türkçe karakter farkını yok sayar (`gozleme` = `gözleme`); bulunamazsa null.

