import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/core/fakes.dart';
import 'package:kalori_ajan/m1_recognition/classifier.dart';
import 'package:kalori_ajan/m3_personal/personal_model.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';
import 'package:kalori_ajan/m6_nutrition/nutrition.dart';
import 'package:kalori_ajan/m7_app/models/model_manifest.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('model dosyaları verilmezse sahte modüller (testler)', () async {
    final s = await bootstrap();
    expect(s.classifier, isA<FakeFoodClassifier>());
    expect(s.nutrition, isA<FakeNutritionTable>());
  });

  test('model dosyaları verilince gerçek M1, M3, M4, M6; model inmeden açılış çökmez', () async {
    final s = await bootstrap(models: ModelFiles(classifier: File('/yok/m1_dyn8.tflite')));
    expect(s.classifier, isA<LiteRtFoodClassifier>());
    expect((s.classifier as LiteRtFoodClassifier).meta.classes, hasLength(25));
    expect(s.nutrition, isA<CsvNutritionTable>());
    expect(s.portion, isA<PersonalPortionModel>());
    expect(s.policy, isA<LinTSPolicy>());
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

  test('sahtelerin kaydettiği eski model durumu gerçek M3/M4\'ü bozmaz; M3 öncülden tahmin verir', () async {
    final cls = await const FakeFoodClassifier().classify('x.jpg');
    const geo = GeometryFeatures(plateFound: false, container: ContainerType.plate);
    final fake = await bootstrap();
    fake.portion.update(3, cls, geo, 250, LabelType.weighed);
    await fake.saveModels();
    final real = await bootstrap(
      states: fake.states,
      models: ModelFiles(classifier: File('/yok/m1_dyn8.tflite')),
    );
    final post = real.portion.posterior(3, cls, geo);
    expect(post.nUserLabels, 0); // eski durum atıldı, öncülden başladı
    expect(post.meanG, greaterThan(0));
    expect(post.lo90G, lessThan(post.meanG));
    expect(post.hi90G, greaterThan(post.meanG));
  });

  test('MVP #2: kullanıcının gramı gerçek M3\'ü günceller, sonraki tahmin ona doğru kayar', () async {
    final s = await bootstrap(models: ModelFiles(classifier: File('/yok/m1_dyn8.tflite')));
    final fake = await const FakeFoodClassifier().classify('x.jpg');
    // Gerçek M3 sıfır embedding'i reddeder (k-NN için anlamsız); gerçek M1 gibi sonlu, sıfırdan farklı bir vektör.
    final cls = ClassifierOutput(
      topk: fake.topk,
      embedding: [for (var i = 0; i < 768; i++) ((i * 37) % 11 - 5) / 10],
      temperature: 1,
      modelId: 'test',
    );
    const geo = GeometryFeatures(plateFound: false, container: ContainerType.plate);
    final before = s.portion.posterior(3, cls, geo);
    final target = before.meanG * 2;
    for (var i = 0; i < 3; i++) {
      s.portion.update(3, cls, geo, target, LabelType.weighed);
    }
    final after = s.portion.posterior(3, cls, geo);
    expect(after.nUserLabels, 3);
    expect(after.meanG, greaterThan(before.meanG));
    expect((after.meanG - target).abs(), lessThan((before.meanG - target).abs()));
  });
}
