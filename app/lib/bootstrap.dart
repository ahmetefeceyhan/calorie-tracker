/// Bağımlılıkların bağlandığı TEK yer (composition root).
///
/// Bir modülün gerçek sürümü hazır olduğunda yalnızca burada `Fake...` yerine o yazılır;
/// ekranlar ve ajan değişmez. Sahibi: Rol A.
library;

import 'dart:io';

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import 'core/contracts.dart';
import 'core/fakes.dart';
import 'core/ports.dart';
import 'core/services.dart';
import 'data/app_settings.dart';
import 'data/db.dart';
import 'data/meal_repository.dart';
import 'data/model_state_store.dart';
import 'm1_recognition/classifier.dart';
import 'm2_geometry/geometry.dart';
import 'm3_personal/personal_model.dart';
import 'm4_policy/bandit.dart';
import 'm6_nutrition/nutrition.dart';

export 'core/services.dart';

/// Gerçek modüllerin model dosyaları (indirme ekranının yazdığı yerler). `main.dart` doldurur.
class ModelFiles {
  /// M1 sınıflandırıcı (`m1_dyn8.tflite`). İnmemişse `classify` anlaşılır bir hata verir.
  final File classifier;

  /// M2 derinlik modeli (#35, isteğe bağlı). Yoksa hacim alanları null kalır.
  final String? depth;

  const ModelFiles({required this.classifier, this.depth});
}

/// [models] verilirse gerçek modüller: M1 LiteRT, M2 OpenCV, M6 CSV tablosu. Verilmezse sahteleri (testler: hızlı,
/// dosya ve yerel kütüphane gerekmez).
/// M3 `PersonalPortionModel` (öncül + PCA asset'leri) ve M4 `LinTSPolicy` (ilk 10 öğün kural politikası) da gerçek.
///
/// [meals] ve [states] verilmezse bellekte tutulur (testler). Uygulama [openStorage] ile SQLite'ı verir.
/// [splitter] (#36) verilirse birden çok kaplı fotoğraflar kap kap kaydedilir; uygulama `OpenCvPlateSplitter` verir.
Future<AppServices> bootstrap({
  MealRepository? meals,
  ModelStateStore? states,
  ModelFiles? models,
  PlateSplitter? splitter,
}) async {
  final settings = AppSettings();
  final services = AppServices(
    classifier: models == null ? const FakeFoodClassifier() : LiteRtFoodClassifier(modelFile: models.classifier),
    geometry: models == null
        ? const FakeGeometryEstimator()
        : _SettingsGeometry(settings, depthModelPath: models.depth),
    portion: models == null ? FakePortionModel() : await PersonalPortionModel.load(),
    policy: models == null ? const RulePolicy() : LinTSPolicy(),
    nutrition: models == null ? const FakeNutritionTable() : CsvNutritionTable(),
    meals: meals ?? InMemoryMealRepository(),
    states: states ?? InMemoryModelStateStore(),
    settings: settings,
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

/// Tabak çapının kaynağı ayarlarda değişebilir (kullanıcı ayarlardan ya da ajanın sorusuyla girer); M2 her ölçümde
/// güncel kaynağı yazsın diye tahminci her çağrıda ayarlardan kurulur (sabit nesne, maliyeti yok).
class _SettingsGeometry implements GeometryEstimator {
  final AppSettings settings;
  final String? depthModelPath;
  const _SettingsGeometry(this.settings, {this.depthModelPath});

  @override
  Future<GeometryFeatures> measure(String imagePath, {required double plateDiameterCm}) => OpenCvGeometryEstimator(
    diameterSource: settings.diameterSource,
    depthModelPath: depthModelPath,
  ).measure(imagePath, plateDiameterCm: plateDiameterCm);
}
