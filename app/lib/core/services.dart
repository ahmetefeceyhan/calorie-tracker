/// Uygulamanın kullandığı modüllerin tamamı — yalnızca arayüz tipleriyle.
///
/// `bootstrap.dart` doldurur; M5 ve M7 bunu alır. Bu dosya somut modül sınıfı import ETMEZ.
library;

import '../data/meal_repository.dart';
import 'ports.dart';

class AppServices {
  final FoodClassifier classifier;
  final GeometryEstimator geometry;
  final PortionModel portion;
  final QuestionPolicy policy;
  final NutritionTable nutrition;
  final MealRepository meals;

  const AppServices({
    required this.classifier,
    required this.geometry,
    required this.portion,
    required this.policy,
    required this.nutrition,
    required this.meals,
  });
}
