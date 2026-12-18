import '../core/contracts.dart';
import '../data/meal_repository.dart';

/// M4'ün karar bağlamı ([PolicyContext]). M5 kurar; tanımlar `docs/ARAYUZLER.md`'de, Python simülatörü aynısını
/// kullanır.
PolicyContext policyContext(
  ClassifierOutput cls,
  GeometryFeatures geo,
  GramPosterior post, {
  double pastCorrections = PastCorrections.p0,
}) {
  final p1 = cls.topk.first.prob;
  final p2 = cls.topk.length > 1 ? cls.topk[1].prob : 0.0;
  return PolicyContext(
    top1Prob: p1,
    margin12: p1 - p2,
    plateFound: geo.plateFound,
    posteriorLogStd: post.logStd,
    pastCorrections: pastCorrections,
  );
}

/// `past_corrections` sabitleri (`ml/configs/m4.yaml` `past_corrections` ile aynı; Python testi doğrular).
abstract final class PastCorrections {
  static const window = 20;
  static const m = 5.0;
  static const p0 = 0.2;

  /// `(k + m·p0) / (n + m)`: n = top-1 tahmini [classId] olan son [window] öğün, k = bunlardan düzeltilenler.
  /// `top1_class_id`'si olmayan öğün (fotoğrafsız, eski) sayılmaz. Geçmiş yoksa [p0].
  /// Python karşılığı: `ml/src/kalori/m4_policy/past_corrections.py`.
  static double of(Iterable<MealLog> meals, int classId) {
    final same = meals.where((x) => x.top1ClassId == classId).toList()
      ..sort((a, b) => a.timestamp.compareTo(b.timestamp));
    final recent = same.length > window ? same.sublist(same.length - window) : same;
    final k = recent.where((x) => x.classCorrected ?? false).length;
    return (k + m * p0) / (recent.length + m);
  }
}

/// [PastCorrections.of], öğün günlüğünden.
Future<double> pastCorrections(MealRepository meals, int classId) async =>
    PastCorrections.of(await meals.all(), classId);
