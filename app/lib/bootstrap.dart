/// Bağımlılıkların bağlandığı TEK yer (composition root).
///
/// Bir modülün gerçek sürümü hazır olduğunda yalnızca burada `Fake...` yerine o yazılır;
/// ekranlar ve ajan değişmez. Sahibi: Rol A.
library;

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import 'core/fakes.dart';
import 'core/ports.dart';
import 'core/services.dart';
import 'data/app_settings.dart';
import 'data/db.dart';
import 'data/meal_repository.dart';
import 'data/model_state_store.dart';
import 'm4_policy/bandit.dart';

export 'core/services.dart';

/// Şu an: M4 kural politikası gerçek, diğerleri sahte.
///
/// [meals] ve [states] verilmezse bellekte tutulur (testler). Uygulama [openStorage] ile SQLite'ı verir.
/// [splitter] (#36) verilirse birden çok kaplı fotoğraflar kap kap kaydedilir; uygulama `OpenCvPlateSplitter` verir.
Future<AppServices> bootstrap({MealRepository? meals, ModelStateStore? states, PlateSplitter? splitter}) async {
  final services = AppServices(
    classifier: const FakeFoodClassifier(), // M1 (B) hazır olunca: LiteRT sınıflandırıcı
    geometry: const FakeGeometryEstimator(), // M2 (B) hazır olunca: opencv_dart geometri
    portion: FakePortionModel(), // M3 (C) hazır olunca: PersonalGramModel
    policy: const RulePolicy(), // M4 (C): bandit hazır olunca LinTS
    nutrition: const FakeNutritionTable(), // M6 (C) hazır olunca: CSV tablosu
    meals: meals ?? InMemoryMealRepository(),
    states: states ?? InMemoryModelStateStore(),
    settings: AppSettings(),
    splitter: splitter,
  );
  await services.classifier.load();
  await services.nutrition.load();
  await services.restoreModels();
  return services;
}

/// Uygulama belgeler klasöründeki SQLite veritabanı.
Future<({MealRepository meals, ModelStateStore states})> openStorage() async {
  final dir = await getApplicationDocumentsDirectory();
  final db = await AppDatabase.open(p.join(dir.path, AppDatabase.fileName));
  return (meals: SqliteMealRepository(db), states: SqliteModelStateStore(db));
}
