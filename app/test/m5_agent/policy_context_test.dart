import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/data/meal_repository.dart';
import 'package:kalori_ajan/m5_agent/policy_context.dart';

ClassifierOutput _cls(List<TopK> topk) =>
    ClassifierOutput(topk: topk, embedding: List.filled(768, 0.0), temperature: 1, modelId: 'test');

const _post = GramPosterior(classId: 3, meanG: 250, lo90G: 180, hi90G: 340, logMean: 5.5, logStd: 0.2, nUserLabels: 0);
const _geo = GeometryFeatures(plateFound: false, container: ContainerType.none);

MealLog _meal(int i, int classId, {bool corrected = false}) => MealLog(
  id: 'm$i',
  timestamp: DateTime(2026, 12, 1).add(Duration(hours: i)),
  classId: classId,
  grams: 100,
  labelType: LabelType.sliderMoved,
  classCorrected: corrected,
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

  test('pastCorrections: bu sınıftaki son öğünlerde düzeltme oranı', () async {
    final meals = InMemoryMealRepository();
    expect(await pastCorrections(meals, 3), 0);
    await meals.save(_meal(0, 3, corrected: true));
    await meals.save(_meal(1, 3));
    await meals.save(_meal(2, 7, corrected: true)); // başka sınıf sayılmaz
    expect(await pastCorrections(meals, 3), 0.5);
    // Pencere: yalnızca son 2 öğün.
    await meals.save(_meal(3, 3));
    expect(await pastCorrections(meals, 3, window: 2), 0);
  });
}
