import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/fakes.dart';
import 'package:kalori_ajan/m1_recognition/classifier.dart';
import 'package:kalori_ajan/m6_nutrition/nutrition.dart';
import 'package:kalori_ajan/m7_app/models/model_manifest.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('model dosyaları verilmezse sahte modüller (testler)', () async {
    final s = await bootstrap();
    expect(s.classifier, isA<FakeFoodClassifier>());
    expect(s.nutrition, isA<FakeNutritionTable>());
  });

  test('model dosyaları verilince gerçek M1 ve M6; model inmeden açılış çökmez', () async {
    final s = await bootstrap(models: ModelFiles(classifier: File('/yok/m1_dyn8.tflite')));
    expect(s.classifier, isA<LiteRtFoodClassifier>());
    expect((s.classifier as LiteRtFoodClassifier).meta.classes, hasLength(25));
    expect(s.nutrition, isA<CsvNutritionTable>());
    expect(s.nutrition.per100g(0)!.kcal, greaterThan(0));
    // Model dosyası yokken sınıflandırma anlaşılır hata verir (indirme ekranı önce açılır).
    await expectLater(s.classifier.classify('x.jpg'), throwsA(isA<StateError>()));
  });

  test('manifest M1 modelini içerir; kimlik main.dart ile aynı', () async {
    final m = ModelManifest.parse(await File('assets/models/manifest.json').readAsString());
    expect(m.models.where((x) => x.id == ModelIds.classifier).single.required, isTrue);
    // #35: derinlik modeli isteğe bağlı; inmezse hacim alanları null kalır.
    expect(m.models.where((x) => x.id == ModelIds.depth).single.required, isFalse);
  });
}
