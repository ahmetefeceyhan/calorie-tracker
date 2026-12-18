import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/core/ports.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';
import 'package:kalori_ajan/m5_agent/state_machine.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';

/// Her araç çağrısını sırayla kaydeden sahte araçlar. Kullanıcı cevapları [answers]'tan sırayla alınır.
class FakeTools implements AgentTools {
  final calls = <String>[];
  final double top1;
  bool plateFound;
  final double logStd;
  final TopkChoice pick;
  final Map<AskKind, List<Object?>> answers;
  final Set<String> knownNames;
  final logged = <({int? classId, double grams})>[];

  FakeTools(
    this.top1, {
    this.plateFound = true,
    this.logStd = 0.2,
    this.pick = (classId: 7, freeText: null),
    Map<AskKind, List<Object?>>? answers,
    this.knownNames = const {},
  }) : answers = answers ?? {};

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
    return GeometryFeatures(plateFound: plateFound, container: ContainerType.plate, logAreaRatio: -1);
  }

  @override
  Future<GramPosterior> estimateGrams(String id, int c) async {
    calls.add('estimate_grams:$c');
    return GramPosterior(classId: c, meanG: 250, lo90G: 180, hi90G: 340, logMean: 5.5, logStd: logStd, nUserLabels: 0);
  }

  @override
  Future<TopkChoice> showTopk(int k) async {
    calls.add('show_topk');
    return pick;
  }

  @override
  Future<Object?> askUser(AskKind kind, {String? text, SliderWidth? sliderWidth}) async {
    calls.add('ask_user:${kind.wire}${sliderWidth == null ? '' : ':${sliderWidth.wire}'}');
    if (kind == AskKind.plateSize) plateFound = true; // çap girilince geometri tabağı bulur
    final queue = answers[kind];
    if (queue != null && queue.isNotEmpty) return queue.removeAt(0);
    return switch (kind) {
      AskKind.confirm => true,
      AskKind.slider => 260,
      AskKind.plateSize => 22.0,
      AskKind.freeText => '200 g',
    };
  }

  @override
  Future<Nutrition?> lookupNutrition({int? classId, String? name}) async {
    calls.add('lookup_nutrition:$name');
    return knownNames.contains(name) ? const Nutrition(kcal: 200, proteinG: 5, carbG: 30, fatG: 6) : null;
  }

  @override
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp}) async {
    calls.add('log_meal');
    logged.add((classId: classId, grams: grams));
    return 'm1';
  }

  @override
  Future<void> updatePersonalModel(String mealId) async => calls.add('update_personal_model');
}

class FixedPolicy implements QuestionPolicy {
  final PolicyAction action;
  const FixedPolicy(this.action);
  @override
  PolicyAction decide(PolicyContext ctx) => action;
  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) {}
  @override
  Map<String, Object?> toJson() => const {'type': 'fixed', 'version': 1};
  @override
  void restore(Map<String, Object?> state) {}
}

const _start = ['classify_image', 'measure_geometry', 'estimate_grams:3'];
const _end = ['log_meal', 'update_personal_model'];

Future<String?> _run(FakeTools t, QuestionPolicy p) => StateMachineAgent(t, p).run('p');

void main() {
  group('sınıf adımı', () {
    test('düşük güven → top-k → başka sınıf → yeniden tahmin → slider', () async {
      final t = FakeTools(0.5);
      expect(await _run(t, const RulePolicy()), 'm1');
      expect(t.calls, [..._start, 'show_topk', 'estimate_grams:7', 'ask_user:slider:narrow', ..._end]);
      expect(t.logged.single, (classId: 7, grams: 260));
    });

    test('top-k\'da aynı sınıf seçilirse yeniden tahmin yapılmaz', () async {
      final t = FakeTools(0.5, pick: (classId: 3, freeText: null));
      await _run(t, const RulePolicy());
      expect(t.calls, [..._start, 'show_topk', 'ask_user:slider:narrow', ..._end]);
    });

    test('top-k iptal → öğün yazılmaz', () async {
      final t = FakeTools(0.5, pick: (classId: null, freeText: null));
      expect(await _run(t, const RulePolicy()), isNull);
      expect(t.calls, [..._start, 'show_topk']);
    });

    test('auto_accept_top1 → sınıf sorulmaz, gramaj adımı (sıkı posterior → quick log)', () async {
      final t = FakeTools(0.95, logStd: 0.05);
      await _run(t, const FixedPolicy(PolicyAction.autoAcceptTop1));
      expect(t.calls, [..._start, 'ask_user:confirm', ..._end]);
      expect(t.logged.single, (classId: 3, grams: 250));
    });

    test('ask_plate → çap sorulur → geometri ve tahmin yeniden → slider', () async {
      final t = FakeTools(0.95, plateFound: false);
      await _run(t, const FixedPolicy(PolicyAction.askPlate));
      expect(t.calls, [
        ..._start,
        'ask_user:plate_size',
        'measure_geometry',
        'estimate_grams:3',
        'ask_user:slider:narrow',
        ..._end,
      ]);
    });

    test('ask_plate iptal → öğün yazılmaz', () async {
      final t = FakeTools(
        0.95,
        answers: {
          AskKind.plateSize: [null],
        },
      );
      expect(await _run(t, const FixedPolicy(PolicyAction.askPlate)), isNull);
      expect(t.calls.last, 'ask_user:plate_size');
    });
  });

  group('serbest metin ("hiçbiri")', () {
    test('bilinen ad → besin bulunur → yazılı gramaj → sınıfsız kayıt', () async {
      final t = FakeTools(0.5, pick: (classId: null, freeText: 'mantı'), knownNames: {'mantı'});
      expect(await _run(t, const RulePolicy()), 'm1');
      expect(t.calls, [..._start, 'show_topk', 'lookup_nutrition:mantı', 'ask_user:free_text', ..._end]);
      expect(t.logged.single, (classId: null, grams: 200));
    });

    test('besin tablosunda yok → onay sorulur; hayır → yazılmaz', () async {
      final t = FakeTools(
        0.5,
        pick: (classId: null, freeText: 'ev böreği'),
        answers: {
          AskKind.confirm: [false],
        },
      );
      expect(await _run(t, const RulePolicy()), isNull);
      expect(t.calls, [..._start, 'show_topk', 'lookup_nutrition:ev böreği', 'ask_user:confirm']);
    });

    test('besin tablosunda yok → onay evet → kayıt', () async {
      final t = FakeTools(0.5, pick: (classId: null, freeText: 'ev böreği'));
      expect(await _run(t, const RulePolicy()), 'm1');
      expect(t.calls, contains('ask_user:confirm'));
      expect(t.logged.single.classId, isNull);
    });

    test('anlaşılmayan gramaj tekrar sorulur; sınır aşılınca vazgeçilir', () async {
      final t = FakeTools(
        0.5,
        pick: (classId: null, freeText: 'mantı'),
        knownNames: {'mantı'},
        answers: {
          AskKind.freeText: ['bilmem', 'yaklaşık 300 gr'],
        },
      );
      await _run(t, const RulePolicy());
      expect(t.calls.where((c) => c == 'ask_user:free_text'), hasLength(2));
      expect(t.logged.single.grams, 300);

      final t2 = FakeTools(
        0.5,
        pick: (classId: null, freeText: 'mantı'),
        knownNames: {'mantı'},
        answers: {
          AskKind.freeText: ['a', 'b', 'c'],
        },
      );
      expect(await _run(t2, const RulePolicy()), isNull);
      expect(t2.calls, isNot(contains('log_meal')));
    });
  });

  group('gramaj adımı', () {
    test('quick log: evet → tahmin yazılır', () async {
      final t = FakeTools(0.95, logStd: 0.05);
      await _run(t, const RulePolicy());
      expect(t.calls, [..._start, 'ask_user:confirm', ..._end]);
      expect(t.logged.single.grams, 250);
    });

    test('quick log: hayır → geniş slider', () async {
      final t = FakeTools(
        0.95,
        logStd: 0.05,
        answers: {
          AskKind.confirm: [false],
        },
      );
      await _run(t, const RulePolicy());
      expect(t.calls, [..._start, 'ask_user:confirm', 'ask_user:slider:wide', ..._end]);
      expect(t.logged.single.grams, 260);
    });

    test('quick log iptal → yazılmaz', () async {
      final t = FakeTools(
        0.95,
        logStd: 0.05,
        answers: {
          AskKind.confirm: [null],
        },
      );
      expect(await _run(t, const RulePolicy()), isNull);
    });

    test('tabak yok → geniş slider', () async {
      final t = FakeTools(0.95, plateFound: false);
      await _run(t, const RulePolicy());
      expect(t.calls, [..._start, 'ask_user:slider:wide', ..._end]);
    });

    test('slider iptal → yazılmaz', () async {
      final t = FakeTools(
        0.5,
        answers: {
          AskKind.slider: [null],
        },
      );
      expect(await _run(t, const RulePolicy()), isNull);
      expect(t.calls, isNot(contains('log_meal')));
    });

    test('gramStep eşikleri m4.yaml kurallarıyla aynı', () {
      GramPosterior p(double s) =>
          GramPosterior(classId: 1, meanG: 1, lo90G: 1, hi90G: 1, logMean: 0, logStd: s, nUserLabels: 0);
      const plate = GeometryFeatures(plateFound: true, container: ContainerType.plate, logAreaRatio: -1);
      const none = GeometryFeatures(plateFound: false, container: ContainerType.plate, logAreaRatio: -1);
      expect(StateMachineAgent.gramStep(plate, p(0.05)), PolicyAction.quickLog);
      expect(StateMachineAgent.gramStep(plate, p(0.2)), PolicyAction.sliderNarrow);
      expect(StateMachineAgent.gramStep(plate, p(0.5)), PolicyAction.sliderWide);
      expect(StateMachineAgent.gramStep(none, p(0.05)), PolicyAction.sliderWide);
    });
  });

  test('karar bağlamıyla birlikte bildirilir', () async {
    final decisions = <AgentDecision>[];
    final t = FakeTools(0.5);
    await StateMachineAgent(t, const RulePolicy(), onDecision: decisions.add).run('p');
    expect(decisions.single.action, PolicyAction.showTopk);
    expect(decisions.single.context.top1Prob, 0.5);
  });

  test('yazılı gram ayrıştırma', () {
    expect(parseGramsText('250'), 250);
    expect(parseGramsText('yaklaşık 250,5 gr'), 250.5);
    expect(parseGramsText('0'), isNull);
    expect(parseGramsText('çok'), isNull);
  });

  // Aynı sayı ml/tests/test_m4_policy.py'de Python reward() ile doğrulanıyor.
  test('ödül formülü Python ile aynı', () {
    expect(policyReward(taps: 2, seconds: 7.5, logErr: -0.2, classCorrected: true), closeTo(-1.375, 1e-12));
    expect(policyReward(taps: 1, seconds: 3, logErr: 0, classCorrected: false), closeTo(-0.08, 1e-12));
    expect(logError(300, 250), closeTo(0.1823215567939546, 1e-12));
    expect(logError(300, null), 0);
  });
}
