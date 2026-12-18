import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/core/fakes.dart';
import 'package:kalori_ajan/core/ports.dart';
import 'package:kalori_ajan/core/services.dart';
import 'package:kalori_ajan/data/app_settings.dart';
import 'package:kalori_ajan/data/meal_repository.dart';
import 'package:kalori_ajan/data/model_state_store.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';
import 'package:kalori_ajan/m5_agent/app_agent_tools.dart';
import 'package:kalori_ajan/m5_agent/state_machine.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';
import 'package:kalori_ajan/m5_agent/user_interaction.dart';

/// Kullanıcının cevaplarını önceden belirleyen sahte arayüz.
class ScriptedUser implements UserInteraction {
  TopkChoice? pick;
  SliderResult? slider;
  bool? confirmAnswer;
  double? plateCm;
  final asked = <String>[];

  @override
  Future<TopkChoice?> pickClass(List<TopK> options) async {
    asked.add('pick:${options.length}');
    return pick;
  }

  @override
  Future<SliderResult?> askGrams(GramPosterior post, SliderWidth width) async {
    asked.add('slider:${width.wire}');
    return slider;
  }

  @override
  Future<bool?> confirm(String text) async {
    asked.add('confirm');
    return confirmAnswer;
  }

  @override
  Future<double?> askPlateDiameterCm(double current) async {
    asked.add('plate');
    return plateCm;
  }

  @override
  Future<String?> askFreeText(String prompt) async => null;
}

/// Sınıflandırma ve geometri çağrılarını sayan sahte modüller.
class CountingClassifier extends FakeFoodClassifier {
  int calls = 0;
  @override
  Future<ClassifierOutput> classify(String imagePath) {
    calls++;
    return super.classify(imagePath);
  }
}

class CountingGeometry extends FakeGeometryEstimator {
  final diameters = <double>[];
  @override
  Future<GeometryFeatures> measure(String imagePath, {required double plateDiameterCm}) {
    diameters.add(plateDiameterCm);
    return super.measure(imagePath, plateDiameterCm: plateDiameterCm);
  }
}

class FixedPolicy implements QuestionPolicy {
  final PolicyAction action;
  const FixedPolicy(this.action);
  @override
  PolicyAction decide(PolicyContext ctx) => action;
  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) {}
  @override
  Map<String, Object?> toJson() => const {};
  @override
  void restore(Map<String, Object?> state) {}
}

/// Kararı kural politikasıyla verir, ödülleri kaydeder.
class RecordingPolicy extends FixedPolicy {
  final rewards = <(PolicyAction, double, double)>[];
  RecordingPolicy() : super(PolicyAction.showTopk);
  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) => rewards.add((action, ctx.top1Prob, r));
}

void main() {
  late CountingClassifier classifier;
  late CountingGeometry geometry;
  late FakePortionModel portion;
  late InMemoryMealRepository meals;
  late InMemoryModelStateStore states;
  late AppSettings settings;
  late ScriptedUser user;
  late AppAgentTools tools;
  var clock = DateTime.utc(2026, 12, 17, 12);

  AppServices services(QuestionPolicy policy) => AppServices(
    classifier: classifier,
    geometry: geometry,
    portion: portion,
    policy: policy,
    nutrition: const FakeNutritionTable(), // 100 g = 150 kcal, 6 P, 18 K, 5 Y
    meals: meals,
    states: states,
    settings: settings,
  );

  setUp(() {
    classifier = CountingClassifier();
    geometry = CountingGeometry();
    portion = FakePortionModel();
    meals = InMemoryMealRepository();
    states = InMemoryModelStateStore();
    settings = AppSettings();
    user = ScriptedUser();
    clock = DateTime.utc(2026, 12, 17, 12);
  });

  AppAgentTools makeTools(QuestionPolicy policy) =>
      tools = AppAgentTools(services: services(policy), ui: user, meals: meals, now: () => clock);

  test('düşük güven: top-k → başka sınıf → slider → öğün doğru yazılır ve M3 güncellenir', () async {
    makeTools(const RulePolicy()); // fake top-1 olasılığı 0.62 → show_topk
    user
      ..pick = (classId: 7, freeText: null)
      ..slider = const SliderResult(300, LabelType.sliderMoved);
    final photo = tools.registerPhoto('/tmp/yemek.jpg');

    final id = await StateMachineAgent(tools, tools.services.policy).run(photo);
    final meal = (await meals.byId(id!))!;

    expect(user.asked, ['pick:3', 'slider:narrow']); // log_std 0.2 → dar slider
    expect(meal.classId, 7);
    expect(meal.classCorrected, isTrue); // top-1 = 3 idi
    expect(meal.top1ClassId, 3);
    expect(meal.grams, 300);
    expect(meal.predictedG, 250);
    expect(meal.labelType, LabelType.sliderMoved);
    expect(meal.nutrition.kcal, closeTo(450, 1e-9));
    expect(meal.nutrition.proteinG, closeTo(18, 1e-9));
    expect(meal.photoPath, '/tmp/yemek.jpg');
    expect(meal.interaction!.taps, 2);
    expect(portion.toJson()['n_labels'], 1);
    expect((await states.load('m3'))!['n_labels'], 1, reason: 'M3 durumu güncellemeden sonra kaydedilir');
    expect(classifier.calls, 1, reason: 'aynı fotoğraf için model bir kez çalışmalı');
    expect(MealLog.fromJson(meal.toJson()).toJson(), meal.toJson(), reason: 'kayıt şemaya uygun olmalı');
  });

  test('hızlı kayıt: onaylanan tahmin slider_untouched etiketiyle yazılır', () async {
    makeTools(const FixedPolicy(PolicyAction.quickLog));
    user.confirmAnswer = true;
    final id = await StateMachineAgent(tools, tools.services.policy).run(tools.registerPhoto('/tmp/a.jpg'));
    final meal = (await meals.byId(id!))!;

    expect(user.asked, ['confirm']);
    expect(meal.grams, 250);
    expect(meal.labelType, LabelType.sliderUntouched);
    expect(meal.classCorrected, isFalse);
  });

  test('tabak sorusu: yeni çap kaydedilir ve geometri yeni çapla yeniden ölçülür', () async {
    makeTools(const FixedPolicy(PolicyAction.askPlate));
    user
      ..plateCm = 22
      ..slider = const SliderResult(240, LabelType.weighed);
    await StateMachineAgent(tools, tools.services.policy).run(tools.registerPhoto('/tmp/b.jpg'));

    expect(user.asked, ['plate', 'slider:narrow']);
    expect(geometry.diameters, [26, 22]);
    expect(tools.plateDiameterCm, 22);
    expect(tools.diameterSource, DiameterSource.userSetting);
    expect((await states.load('settings'))!['plate_diameter_cm'], 22, reason: 'yeni çap kalıcı');
  });

  test('yenilen oran: besin değeri yenilen miktardan, M3 etiketi tabaktaki miktardan', () async {
    makeTools(const RulePolicy());
    final photo = tools.registerPhoto('/tmp/c.jpg');
    await tools.estimateGrams(photo, 3);
    final id = await tools.logMeal(grams: 200, eatenFraction: 0.5);
    final meal = (await meals.byId(id))!;

    expect(meal.grams, 100);
    expect(meal.nutrition.kcal, closeTo(150, 1e-9));
  });

  test('slider ekranında seçilen yenilen oran günlüğe, tabaktaki gram M3\'e gider', () async {
    makeTools(const FixedPolicy(PolicyAction.sliderNarrow));
    user.slider = const SliderResult(300, LabelType.sliderMoved, eatenFraction: 0.75);
    final id = await StateMachineAgent(tools, tools.services.policy).run(tools.registerPhoto('/tmp/f.jpg'));
    final meal = (await meals.byId(id!))!;

    expect(meal.grams, 225);
    expect(meal.nutrition.kcal, closeTo(337.5, 1e-9));
    expect(portion.toJson()['n_labels'], 1);
  });

  test('M4 ödülü: karar eylemi, karar bağlamı ve etkileşimden hesaplanan ödül', () async {
    final policy = RecordingPolicy();
    makeTools(policy);
    user
      ..pick = (classId: 7, freeText: null)
      ..slider = const SliderResult(300, LabelType.sliderMoved);
    final photo = tools.registerPhoto('/tmp/g.jpg');
    await tools.classifyImage(photo);
    clock = clock.add(const Duration(seconds: 4));
    await StateMachineAgent(tools, policy, onDecision: tools.recordDecision).run(photo);

    // 2 dokunuş, 4 sn, |log(300/250)|, sınıf düzeltildi.
    final expected = policyReward(taps: 2, seconds: 4, logErr: logError(300, 250), classCorrected: true);
    expect(policy.rewards, [(PolicyAction.showTopk, 0.62, expected)]);
    expect(expected, closeTo(-(0.1 + 0.04 + 0.1823215567939546 + 1), 1e-12));
  });

  test('LLM yolunda (karar yok) ödül verilmez', () async {
    final policy = RecordingPolicy();
    makeTools(policy);
    final photo = tools.registerPhoto('/tmp/h.jpg');
    await tools.estimateGrams(photo, 3);
    await tools.updatePersonalModel(await tools.logMeal(grams: 200));
    expect(policy.rewards, isEmpty);
  });

  test('kullanıcı top-k\'yı iptal ederse öğün yazılmaz, M3 güncellenmez', () async {
    makeTools(const RulePolicy());
    user.pick = null;
    final id = await StateMachineAgent(tools, tools.services.policy).run(tools.registerPhoto('/tmp/d.jpg'));

    expect(id, isNull);
    expect(await meals.all(), isEmpty);
    expect(portion.toJson()['n_labels'], 0);
  });

  test('etkileşim süresi sınıflandırmadan kayda kadar ölçülür', () async {
    makeTools(const FixedPolicy(PolicyAction.sliderWide));
    user.slider = const SliderResult(250, LabelType.sliderUntouched);
    final photo = tools.registerPhoto('/tmp/e.jpg');
    await tools.classifyImage(photo);
    clock = clock.add(const Duration(seconds: 7, milliseconds: 500));
    final id = await StateMachineAgent(tools, tools.services.policy).run(photo);

    expect((await meals.byId(id!))!.interaction!.seconds, 7.5);
  });

  test('kayıtlı olmayan fotoğraf ve sırasız çağrı anlaşılır hata verir', () async {
    makeTools(const RulePolicy());
    expect(() => tools.classifyImage('yok'), throwsArgumentError);
    expect(() => tools.logMeal(grams: 100), throwsStateError);
  });
}
