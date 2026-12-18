/// Uygulamanın kullandığı modüllerin tamamı — yalnızca arayüz tipleriyle.
///
/// `bootstrap.dart` doldurur; M5 ve M7 bunu alır. Bu dosya somut modül sınıfı import ETMEZ.
library;

import '../data/meal_repository.dart';
import '../data/model_state_store.dart';
import 'contracts.dart';
import 'ports.dart';

class AppServices {
  final FoodClassifier classifier;
  final GeometryEstimator geometry;
  final PortionModel portion;
  final QuestionPolicy policy;
  final NutritionTable nutrition;
  final MealRepository meals;
  final ModelStateStore states;

  const AppServices({
    required this.classifier,
    required this.geometry,
    required this.portion,
    required this.policy,
    required this.nutrition,
    required this.meals,
    required this.states,
  });

  /// M3 ve M4'ün kullanıcı durumunu depoya yazar. Her `update_personal_model`'den sonra çağrılır.
  Future<void> saveModels() async {
    await states.save(ModelStateStore.m3, portion.toJson());
    await states.save(ModelStateStore.m4, policy.toJson());
  }

  /// Depodaki durumu canlı modellere yükler (açılışta ve içe aktarmadan sonra). Kayıt yoksa model olduğu gibi kalır.
  Future<void> restoreModels() async {
    final Json? m3 = await states.load(ModelStateStore.m3);
    final Json? m4 = await states.load(ModelStateStore.m4);
    if (m3 != null) portion.restore(m3);
    if (m4 != null) policy.restore(m4);
  }
}
