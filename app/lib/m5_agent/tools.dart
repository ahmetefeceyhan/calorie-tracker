import '../core/contracts.dart';

/// `contracts/tools.json`'daki araçlar. LLM ajanı ve durum makinesi AYNI arayüzü kullanır.
///
/// [AgentTool], [AskKind] ve [SliderWidth]'in JSON adları `tools.json` ile birebir aynıdır;
/// `test/m5_agent/tools_contract_test.dart` bunu denetler. LLM ajanı fonksiyon çağrısını bu adlarla eşler.
enum AgentTool {
  classifyImage('classify_image', ['photo_id']),
  measureGeometry('measure_geometry', ['photo_id']),
  estimateGrams('estimate_grams', ['photo_id', 'class_id']),
  showTopk('show_topk', ['k']),
  askUser('ask_user', ['kind']),
  lookupNutrition('lookup_nutrition', []),
  logMeal('log_meal', ['grams']),
  updatePersonalModel('update_personal_model', ['meal_id']);

  const AgentTool(this.wire, this.requiredParams);
  final String wire;
  final List<String> requiredParams;
}

/// `ask_user.kind`
enum AskKind {
  plateSize('plate_size'),
  slider('slider'),
  confirm('confirm'),
  freeText('free_text');

  const AskKind(this.wire);
  final String wire;
}

/// `ask_user.slider_width`
enum SliderWidth {
  narrow('narrow'),
  wide('wide');

  const SliderWidth(this.wire);
  final String wire;
}

/// `show_topk` cevabı. İkisi de null = kullanıcı iptal etti.
typedef TopkChoice = ({int? classId, String? freeText});

abstract interface class AgentTools {
  Future<ClassifierOutput> classifyImage(String photoId);
  Future<GeometryFeatures> measureGeometry(String photoId);
  Future<GramPosterior> estimateGrams(String photoId, int classId);
  Future<TopkChoice> showTopk(int k);

  /// Cevap türü [kind]'a göre: plateSize → double (cm), slider → double (g), confirm → bool,
  /// freeText → String. null = kullanıcı iptal etti.
  Future<Object?> askUser(AskKind kind, {String? text, SliderWidth? sliderWidth});

  /// 100 g için besin değerleri; bilinmiyorsa null.
  Future<Nutrition?> lookupNutrition({int? classId, String? name});
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp});
  Future<void> updatePersonalModel(String mealId);
}
