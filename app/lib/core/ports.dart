/// Modüllerin uygulamaya açılan kapıları ("port"lar).
///
/// Kural: M5 (ajan) ve M7 (ekranlar) diğer modüllerin SOMUT sınıflarını import etmez; yalnızca
/// bu arayüzleri kullanır. Somut sınıflar tek bir yerde, `lib/bootstrap.dart` içinde bağlanır.
/// Böylece her rol kendi modülünü diğerlerini beklemeden geliştirir; o modül hazır olana kadar
/// `lib/core/fakes.dart` içindeki sahte sürüm kullanılır.
///
/// Bu dosya `contracts/` ile birlikte donar (H1): değişiklik = ayrı PR + üç rolün onayı.
library;

import 'contracts.dart';

/// M1 — Tanıma (Rol B). LiteRT sınıflandırıcısı.
/// Python karşılığı: `ml/src/kalori/m1_recognition`. Ön işleme: `contracts/preprocessing.json`.
abstract interface class FoodClassifier {
  /// Model dosyasını yükler. Uygulama açılışında bir kez çağrılır.
  Future<void> load();

  /// [imagePath]: kameranın kaydettiği JPEG. Tek forward pass, top-k + 768-d embedding.
  Future<ClassifierOutput> classify(String imagePath);
}

/// M2 — Tabak + yemek geometrisi (Rol B).
/// Python karşılığı: `ml/src/kalori/m2_geometry/features.py`.
abstract interface class GeometryEstimator {
  /// Tabak bulunamazsa `plateFound == false` döner; hata FIRLATMAZ.
  Future<GeometryFeatures> measure(String imagePath, {required double plateDiameterCm});
}

/// M2 — #36: fotoğraftaki ayrı kapları (tabak, kase) ayrı fotoğraflara böler.
/// Python karşılığı: `features.select_plates` / `plate_box`.
abstract interface class PlateSplitter {
  /// En az iki ayrı kap varsa her biri için kırpılmış fotoğrafın yolu (ilki ana tabak); yoksa boş liste.
  /// Hata FIRLATMAZ: bölünemiyorsa boş liste.
  Future<List<String>> split(String imagePath);
}

/// M3 — Kişisel gramaj modeli (Rol C).
/// Python karşılığı: `ml/src/kalori/m3_personal/bayes.py` (`PersonalGramModel`).
///
/// Özellik vektörü `x`'i [cls] ve [geo]'dan modelin KENDİSİ kurar (embedding'in PCA'sı dahil;
/// PCA matrisi M3'ün asset'idir). Tanım: `docs/ARAYUZLER.md` → "M3 özellik vektörü".
abstract interface class PortionModel {
  /// Slider'ın varsayılanı ve sınırları buradan gelir.
  GramPosterior posterior(int classId, ClassifierOutput cls, GeometryFeatures geo);

  /// Kullanıcının onayladığı gramaj = yeni etiket.
  void update(int classId, ClassifierOutput cls, GeometryFeatures geo, double grams, LabelType labelType);

  /// Yalnızca KULLANICI durumu (kişisel parametreler, k-NN hafızası). Genel öncül ve PCA asset'ten gelir,
  /// buraya girmez. Biçim C'nindir; `type` ve `version` anahtarları zorunlu. A bunu SQLite'a (`m3_state`) yazar.
  Map<String, Object?> toJson();

  /// Açılışta [toJson] çıktısıyla çağrılır. Tanımadığı `type`/`version` gelirse hata FIRLATMAZ:
  /// durumu sıfırlar (kişisel model kaybolur, uygulama çalışmaya devam eder).
  void restore(Map<String, Object?> state);
}

/// M4 — Soru sorma politikası (Rol C). Bandit hazır olana kadar kural politikası.
/// Python karşılığı: `ml/src/kalori/m4_policy/bandit.py` (`rule_policy`, `LinTS.select(ctx)` / `update(ctx, …)`).
///
/// [PolicyContext]'i M5 (A) kurar: `top1_prob`, `margin12`, `plate_found`, `posterior_log_std` modül
/// çıktılarından, `past_corrections` öğün günlüğünden (tanım: `docs/ARAYUZLER.md`).
abstract interface class QuestionPolicy {
  PolicyAction decide(PolicyContext ctx);

  /// Öğün kaydedildikten sonra ödül ile güncelleme. [ctx] karar anındaki bağlamdır. Kural politikasında boş.
  void reward(PolicyAction action, PolicyContext ctx, double r);

  /// Yalnızca KULLANICI durumu (bandit A, b ve sayaçlar). `type` ve `version` zorunlu. A, SQLite'a (`m4_state`) yazar.
  Map<String, Object?> toJson();

  /// [PortionModel.restore] ile aynı kurallar.
  void restore(Map<String, Object?> state);
}

/// M6 — Besin tablosu (Rol C). Kaynak: `assets/nutrition/turkishfoods25.csv`.
abstract interface class NutritionTable {
  Future<void> load();

  /// 100 g için değerler. Bilinmeyen sınıf → null.
  Nutrition? per100g(int classId);

  /// "Hiçbiri" yolu ve ajanın `lookup_nutrition(name)` çağrısı: kullanıcının yazdığı ad ("kısır", "yoğurt").
  /// Büyük/küçük harf ve Türkçe karakter farkını yok sayar. Bulunamazsa null.
  Nutrition? per100gByName(String name);
}
