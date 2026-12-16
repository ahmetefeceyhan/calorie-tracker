import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';

void main() {
  test('bootstrap sahte modüllerle tüm servisleri kurar', () async {
    final s = await bootstrap();
    final cls = await s.classifier.classify('foto.jpg');
    final geo = await s.geometry.measure('foto.jpg', plateDiameterCm: 26);
    final post = s.portion.posterior(cls.topk.first.classId, cls, geo);

    expect(cls.embedding, hasLength(768));
    expect(post.lo90G, lessThan(post.meanG));
    expect(post.hi90G, greaterThan(post.meanG));
    expect(PolicyAction.values, contains(s.policy.decide(cls, geo, post)));
    expect(s.nutrition.per100g(cls.topk.first.classId)!.scaledTo(200).kcal, 300);
  });
}
