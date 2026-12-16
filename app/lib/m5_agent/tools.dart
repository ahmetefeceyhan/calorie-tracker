import '../core/contracts.dart';

/// contracts/tools.json'daki araçlar. LLM ajanı ve durum makinesi AYNI arayüzü kullanır.
abstract class AgentTools {
  Future<ClassifierOutput> classifyImage(String photoId);
  Future<GeometryFeatures> measureGeometry(String photoId);
  Future<GramPosterior> estimateGrams(String photoId, int classId);
  Future<({int? classId, String? freeText})> showTopk(int k);
  Future<Object?> askUser(String kind, {String? text, String? sliderWidth});
  Future<Map<String, double>> lookupNutrition({int? classId, String? name});
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp});
  Future<void> updatePersonalModel(String mealId);
}
