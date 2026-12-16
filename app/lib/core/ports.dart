/// Modüllerin uygulamaya açılan kapıları ("port"lar).
///
/// Kural: M5 (ajan) ve M7 (ekranlar) diğer modüllerin SOMUT sınıflarını import etmez; yalnızca
/// bu arayüzleri kullanır. Somut sınıflar tek bir yerde, `lib/bootstrap.dart` içinde bağlanır.
/// Böylece her rol kendi modülünü diğerlerini beklemeden geliştirir; o modül hazır olana kadar
/// `lib/core/fakes.dart` içindeki sahte sürüm kullanılır.
///
/// Bu dosya `contracts/` ile birlikte donar (Hafta 1): değişiklik = ayrı PR + üç rolün onayı.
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

/// M3 — Kişisel gramaj modeli (Rol C).
/// Python karşılığı: `ml/src/kalori/m3_personal/bayes.py` (`PersonalGramModel`).
abstract interface class PortionModel {
  /// Slider'ın varsayılanı ve sınırları buradan gelir.
  GramPosterior posterior(int classId, ClassifierOutput cls, GeometryFeatures geo);

  /// Kullanıcının onayladığı gramaj = yeni etiket.
  void update(int classId, ClassifierOutput cls, GeometryFeatures geo, double grams, LabelType labelType);

  /// Kalıcılık: A, bu JSON'u SQLite'a (`m3_state`) yazar/okur. Biçim C'nindir.
  Map<String, Object?> toJson();
}

/// M4 — Soru sorma politikası (Rol C). Bandit hazır olana kadar kural politikası.
/// Python karşılığı: `ml/src/kalori/m4_policy/bandit.py` (`rule_policy`, `LinTS`).
abstract interface class QuestionPolicy {
  PolicyAction decide(ClassifierOutput cls, GeometryFeatures geo, GramPosterior post);

  /// Öğün kaydedildikten sonra ödül (efor + hata) ile güncelleme. Kural politikasında boş.
  void reward(PolicyAction action, ClassifierOutput cls, GeometryFeatures geo, GramPosterior post, double r);

  /// Kalıcılık: A, bu JSON'u SQLite'a (`m4_state`) yazar/okur. Biçim C'nindir.
  Map<String, Object?> toJson();
}

/// M6 — Besin tablosu (Rol C). Kaynak: `assets/nutrition/turkishfoods25.csv`.
abstract interface class NutritionTable {
  Future<void> load();

  /// 100 g için değerler. Bilinmeyen sınıf → null.
  Nutrition? per100g(int classId);
}
