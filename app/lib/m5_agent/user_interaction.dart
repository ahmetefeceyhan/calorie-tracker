import '../core/contracts.dart';
import 'tools.dart';

/// Ajanın kullanıcıya soru sorma kapısı. M7 ekranları uygular (sonuç ekranı, slider, onay diyaloğu…);
/// testlerde sahtesi kullanılır. Her metot null dönerse kullanıcı iptal etmiştir.
abstract interface class UserInteraction {
  /// Top-k çipleri + "hiçbiri" (serbest metin).
  Future<TopkChoice?> pickClass(List<TopK> options);

  /// Slider: varsayılan `post.meanG`, sınırlar `[lo90G, hi90G]` ([width] wide ise genişletilmiş).
  Future<SliderResult?> askGrams(GramPosterior post, SliderWidth width);

  Future<bool?> confirm(String text);
  Future<double?> askPlateDiameterCm(double current);
  Future<String?> askFreeText(String prompt);
}

/// Slider'ın sonucu: tabaktaki gramaj, etiketin türü (anchoring önlemi 2–3: kullanıcı oynattı mı, tarttı mı)
/// ve yenilen oran (günlüğe `grams × eatenFraction` yazılır; M3 tabaktaki [grams]'ı öğrenir).
class SliderResult {
  final double grams;
  final LabelType labelType;
  final double eatenFraction;
  const SliderResult(this.grams, this.labelType, {this.eatenFraction = 1});
}
