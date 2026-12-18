import '../core/contracts.dart';
import '../core/ports.dart';
import 'policy_context.dart';
import 'tools.dart';

/// Deterministik ajan — B planı VE varsayılan yol. Uygulamanın her akışı bununla çalışmalı.
/// FunctionGemma yalnızca serbest metin geldiğinde devreye girer; başarısız olursa buraya döner.
///
/// [run] öğünün kimliğini döner; kullanıcı herhangi bir adımda iptal ederse null.
class StateMachineAgent {
  final AgentTools tools;
  final QuestionPolicy policy;

  /// `past_corrections` kaynağı (sınıf → oran). Uygulamada öğün günlüğünden hesaplanır ([pastCorrections]).
  final Future<double> Function(int classId) corrections;

  StateMachineAgent(this.tools, this.policy, {Future<double> Function(int classId)? corrections})
    : corrections = corrections ?? ((_) async => 0);

  Future<String?> run(String photoId) async {
    final cls = await tools.classifyImage(photoId);
    final geo = await tools.measureGeometry(photoId);
    var classId = cls.topk.first.classId;
    var post = await tools.estimateGrams(photoId, classId);

    var action = policy.decide(policyContext(cls, geo, post, pastCorrections: await corrections(classId)));
    if (action == PolicyAction.showTopk) {
      final pick = await tools.showTopk(3);
      if (pick.classId == null && pick.freeText == null) return null; // iptal
      // TODO(Faz 3): freeText → lookupNutrition(name:) yolu. Şimdilik "hiçbiri" seçilirse top-1 ile devam.
      if (pick.classId != null && pick.classId != classId) {
        classId = pick.classId!;
        post = await tools.estimateGrams(photoId, classId);
      }
      action = post.logStd < 0.10 ? PolicyAction.quickLog : PolicyAction.sliderWide;
    }
    if (action == PolicyAction.askPlate) {
      if (await tools.askUser(AskKind.plateSize) == null) return null;
      final geoNew = await tools.measureGeometry(photoId);
      if (!identical(geoNew, geo)) post = await tools.estimateGrams(photoId, classId);
      action = PolicyAction.sliderNarrow;
    }

    double? grams;
    if (action == PolicyAction.quickLog || action == PolicyAction.autoAcceptTop1) {
      final ok = await tools.askUser(AskKind.confirm, text: '${post.meanG.round()} g, kaydedeyim mi?');
      if (ok == null) return null;
      grams = ok == true ? post.meanG : await _slider(SliderWidth.wide);
    } else {
      grams = await _slider(action == PolicyAction.sliderNarrow ? SliderWidth.narrow : SliderWidth.wide);
    }
    if (grams == null) return null;

    final mealId = await tools.logMeal(classId: classId, grams: grams);
    await tools.updatePersonalModel(mealId);
    return mealId;
  }

  Future<double?> _slider(SliderWidth width) async =>
      (await tools.askUser(AskKind.slider, sliderWidth: width) as num?)?.toDouble();
}
