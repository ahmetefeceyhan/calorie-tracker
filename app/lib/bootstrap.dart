/// Bağımlılıkların bağlandığı TEK yer (composition root).
///
/// Bir modülün gerçek sürümü hazır olduğunda yalnızca burada `Fake...` yerine o yazılır;
/// ekranlar ve ajan değişmez. Sahibi: Rol A.
library;

import 'core/fakes.dart';
import 'core/services.dart';
import 'data/meal_repository.dart';
import 'm4_policy/bandit.dart';

export 'core/services.dart';

/// Şu an: M4 kural politikası gerçek, diğerleri sahte.
Future<AppServices> bootstrap() async {
  final services = AppServices(
    classifier: const FakeFoodClassifier(), // M1 (B) hazır olunca: LiteRT sınıflandırıcı
    geometry: const FakeGeometryEstimator(), // M2 (B) hazır olunca: opencv_dart geometri
    portion: FakePortionModel(), // M3 (C) hazır olunca: PersonalGramModel
    policy: const RulePolicy(), // M4 (C): bandit hazır olunca LinTS
    nutrition: const FakeNutritionTable(), // M6 (C) hazır olunca: CSV tablosu
    meals: InMemoryMealRepository(), // A, #19: SQLite
  );
  await services.classifier.load();
  await services.nutrition.load();
  return services;
}
