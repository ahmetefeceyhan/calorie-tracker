import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';
import 'package:kalori_ajan/m5_agent/state_machine.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';

class FakeTools implements AgentTools {
  final calls = <String>[];
  final double top1;
  final AskKind? cancelAt;
  FakeTools(this.top1, {this.cancelAt});

  @override
  Future<ClassifierOutput> classifyImage(String id) async {
    calls.add('classify_image');
    return ClassifierOutput(
      topk: [TopK(3, top1), TopK(7, 1 - top1)],
      embedding: List.filled(768, 0.0),
      temperature: 1,
      modelId: 'fake',
    );
  }

  @override
  Future<GeometryFeatures> measureGeometry(String id) async {
    calls.add('measure_geometry');
    return const GeometryFeatures(plateFound: true, container: ContainerType.plate, logAreaRatio: -1);
  }

  @override
  Future<GramPosterior> estimateGrams(String id, int c) async {
    calls.add('estimate_grams');
    return GramPosterior(classId: c, meanG: 250, lo90G: 180, hi90G: 340, logMean: 5.5, logStd: 0.2, nUserLabels: 0);
  }

  @override
  Future<TopkChoice> showTopk(int k) async {
    calls.add('show_topk');
    return (classId: 7, freeText: null);
  }

  @override
  Future<Object?> askUser(AskKind kind, {String? text, SliderWidth? sliderWidth}) async {
    calls.add('ask_user:${kind.wire}');
    if (cancelAt == kind) return null;
    return kind == AskKind.confirm ? true : 260;
  }

  @override
  Future<Nutrition?> lookupNutrition({int? classId, String? name}) async => null;

  @override
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp}) async {
    calls.add('log_meal');
    return 'm1';
  }

  @override
  Future<void> updatePersonalModel(String mealId) async => calls.add('update_personal_model');
}

void main() {
  test('düşük güven → top-k gösterilir', () async {
    final t = FakeTools(0.5);
    await StateMachineAgent(t, const RulePolicy()).run('p');
    expect(t.calls, contains('show_topk'));
    expect(t.calls.last, 'update_personal_model');
  });

  test('yüksek güven → top-k gösterilmez', () async {
    final t = FakeTools(0.95);
    await StateMachineAgent(t, const RulePolicy()).run('p');
    expect(t.calls, isNot(contains('show_topk')));
    expect(t.calls, contains('log_meal'));
  });

  test('slider iptal edilirse öğün yazılmaz', () async {
    final t = FakeTools(0.5, cancelAt: AskKind.slider);
    final id = await StateMachineAgent(t, const RulePolicy()).run('p');
    expect(id, isNull);
    expect(t.calls, isNot(contains('log_meal')));
  });
}
