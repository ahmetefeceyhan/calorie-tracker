import '../core/contracts.dart';
import '../data/meal_repository.dart';

/// M4'ün karar bağlamı ([PolicyContext]). M5 kurar; tanımlar `docs/ARAYUZLER.md`'de, Python simülatörü aynısını
/// kullanır.
PolicyContext policyContext(
  ClassifierOutput cls,
  GeometryFeatures geo,
  GramPosterior post, {
  double pastCorrections = 0,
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

/// `past_corrections`: kullanıcının bu yemekte ([classId]) sınıflandırıcıyı düzeltme oranı.
///
/// Son [window] öğün içinde sınıfı [classId] olarak kaydedilenlerden kaçında `class_corrected` doğru.
/// Hiç öğün yoksa 0. (Düzeltilen öğünde ilk tahmin günlükte tutulmadığı için oran "sonuç sınıfı"na göre hesaplanır.)
Future<double> pastCorrections(MealRepository meals, int classId, {int window = 20}) async {
  final same = (await meals.all()).where((m) => m.classId == classId).toList();
  final recent = same.length > window ? same.sublist(same.length - window) : same;
  if (recent.isEmpty) return 0;
  return recent.where((m) => m.classCorrected ?? false).length / recent.length;
}
