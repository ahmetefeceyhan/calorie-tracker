import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/core/fakes.dart';
import 'package:kalori_ajan/m5_agent/policy_context.dart';

void main() {
  test('bootstrap sahte modüllerle tüm servisleri kurar', () async {
    final s = await bootstrap();
    final cls = await s.classifier.classify('foto.jpg');
    final geo = await s.geometry.measure('foto.jpg', plateDiameterCm: 26);
    final post = s.portion.posterior(cls.topk.first.classId, cls, geo);

    expect(cls.embedding, hasLength(768));
    expect(post.lo90G, lessThan(post.meanG));
    expect(post.hi90G, greaterThan(post.meanG));
    expect(PolicyAction.values, contains(s.policy.decide(policyContext(cls, geo, post))));
    expect(s.nutrition.per100g(cls.topk.first.classId)!.scaledTo(200).kcal, 300);
    expect(s.nutrition.per100gByName('kısır'), isNotNull);
    expect(s.nutrition.per100gByName('  '), isNull);
  });

  test('kalıcılık: toJson → restore aynı durumu verir, tanımadığı durumda sıfırlar', () async {
    final s = await bootstrap();
    final cls = await s.classifier.classify('foto.jpg');
    final geo = await s.geometry.measure('foto.jpg', plateDiameterCm: 26);
    s.portion.update(3, cls, geo, 200, LabelType.sliderMoved);
    final saved = s.portion.toJson();
    expect(saved, containsPair('type', isA<String>()));
    expect(saved, containsPair('version', isA<int>()));

    final fresh = FakePortionModel()..restore(saved);
    expect(fresh.toJson(), saved);
    expect((FakePortionModel()..restore(const {'type': 'baska', 'version': 9})).toJson()['n_labels'], 0);
    expect(s.policy.toJson(), containsPair('version', isA<int>()));
  });
}
