/// Bağımlılıkların bağlandığı TEK yer (composition root).
///
/// Bir modülün gerçek sürümü hazır olduğunda yalnızca burada `Fake...` yerine o yazılır;
/// ekranlar ve ajan değişmez. Sahibi: Rol A.
library;

import 'core/fakes.dart';
import 'core/ports.dart';
import 'm4_policy/bandit.dart';

class AppServices {
  final FoodClassifier classifier;
  final GeometryEstimator geometry;
  final PortionModel portion;
  final QuestionPolicy policy;
  final NutritionTable nutrition;

  const AppServices({
    required this.classifier,
    required this.geometry,
    required this.portion,
    required this.policy,
    required this.nutrition,
  });
}

/// Şu an: M4 kural politikası gerçek, diğerleri sahte.
Future<AppServices> bootstrap() async {
  final services = AppServices(
    classifier: const FakeFoodClassifier(), // M1 (B) hazır olunca: LiteRT sınıflandırıcı
    geometry: const FakeGeometryEstimator(), // M2 (B) hazır olunca: opencv_dart geometri
    portion: FakePortionModel(), // M3 (C) hazır olunca: PersonalGramModel
    policy: const RulePolicy(), // M4 (C): bandit hazır olunca LinTS
    nutrition: const FakeNutritionTable(), // M6 (C) hazır olunca: CSV tablosu
  );
  await services.classifier.load();
  await services.nutrition.load();
  return services;
}
