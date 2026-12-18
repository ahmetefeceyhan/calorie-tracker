import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/data/meal_repository.dart';
import 'package:kalori_ajan/m5_agent/policy_context.dart';

ClassifierOutput _cls(List<TopK> topk) =>
    ClassifierOutput(topk: topk, embedding: List.filled(768, 0.0), temperature: 1, modelId: 'test');

const _post = GramPosterior(classId: 3, meanG: 250, lo90G: 180, hi90G: 340, logMean: 5.5, logStd: 0.2, nUserLabels: 0);
const _geo = GeometryFeatures(plateFound: false, container: ContainerType.none);

MealLog _meal(int i, {int? top1, bool corrected = false}) => MealLog(
  id: 'm$i',
  timestamp: DateTime(2026, 12, 1).add(Duration(hours: i)),
  classId: 3,
  grams: 100,
  labelType: LabelType.sliderMoved,
  classCorrected: corrected,
  top1ClassId: top1,
  nutrition: const Nutrition(kcal: 0, proteinG: 0, carbG: 0, fatG: 0),
);

void main() {
  test('policyContext: margin12 = p1 − p2, tek aday varsa p1', () {
    final ctx = policyContext(_cls(const [TopK(3, 0.6), TopK(7, 0.25)]), _geo, _post, pastCorrections: 0.5);
    expect(ctx.top1Prob, 0.6);
    expect(ctx.margin12, closeTo(0.35, 1e-12));
    expect(ctx.plateFound, isFalse);
    expect(ctx.posteriorLogStd, 0.2);
    expect(ctx.pastCorrections, 0.5);
    expect(policyContext(_cls(const [TopK(3, 0.9)]), _geo, _post).margin12, 0.9);
  });

  // Aynı senaryolar ml/tests/test_m5_reward_parity.py'de Python past_corrections() ile.
  group('pastCorrections = (k + 5·0.2) / (n + 5)', () {
    test('geçmiş yoksa p0', () async {
      expect(await pastCorrections(InMemoryMealRepository(), 3), 0.2);
    });

    test('top-1 tahmine göre sayılır; top-1 bilinmeyen öğün sayılmaz', () async {
      final meals = InMemoryMealRepository();
      await meals.save(_meal(0, top1: 3, corrected: true));
      await meals.save(_meal(1, top1: 3));
      await meals.save(_meal(2, top1: 7, corrected: true)); // top-1 başka sınıf (sonuç 3 olsa da)
      await meals.save(_meal(3, top1: 3, corrected: true));
      await meals.save(_meal(4, corrected: true)); // fotoğrafsız
      expect(await pastCorrections(meals, 3), closeTo(0.375, 1e-12)); // (2 + 1) / (3 + 5)
      expect(await pastCorrections(meals, 7), closeTo(2 / 6, 1e-12)); // (1 + 1) / (1 + 5)
    });

    test('yalnızca son 20 öğün', () {
      final meals = [for (var i = 0; i < 25; i++) _meal(i, top1: 3, corrected: i < 5)];
      expect(PastCorrections.of(meals.reversed, 3), closeTo(0.04, 1e-12)); // (0 + 1) / (20 + 5); sıra önemsiz
    });
  });
}
