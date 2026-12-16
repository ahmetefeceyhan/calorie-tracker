import '../core/contracts.dart';
import '../core/ports.dart';
import 'tools.dart';

/// Deterministik ajan — B planı VE varsayılan yol. Uygulamanın her akışı bununla çalışmalı.
/// FunctionGemma yalnızca serbest metin geldiğinde devreye girer; başarısız olursa buraya döner.
class StateMachineAgent {
  final AgentTools tools;
  final QuestionPolicy policy;
  StateMachineAgent(this.tools, this.policy);

  Future<String?> run(String photoId) async {
    final cls = await tools.classifyImage(photoId);
    final geo = await tools.measureGeometry(photoId);
    var classId = cls.topk.first.classId;
    var post = await tools.estimateGrams(photoId, classId);

    var action = policy.decide(cls, geo, post);
    if (action == PolicyAction.showTopk) {
      final pick = await tools.showTopk(3);
      if (pick.classId == null && pick.freeText == null) return null; // iptal
      if (pick.classId != null && pick.classId != classId) {
        classId = pick.classId!;
        post = await tools.estimateGrams(photoId, classId);
      }
      // TODO: freeText → lookupNutrition(name:) yolu
      action = post.logStd < 0.10 ? PolicyAction.quickLog : PolicyAction.sliderWide;
    }
    if (action == PolicyAction.askPlate) {
      await tools.askUser('plate_size');
      post = await tools.estimateGrams(photoId, classId);
      action = PolicyAction.sliderNarrow;
    }

    double grams;
    if (action == PolicyAction.quickLog || action == PolicyAction.autoAcceptTop1) {
      final ok = await tools.askUser('confirm', text: '${post.meanG.round()} g, kaydedeyim mi?');
      grams = ok == true ? post.meanG : (await tools.askUser('slider', sliderWidth: 'wide') as num).toDouble();
    } else {
      final w = action == PolicyAction.sliderNarrow ? 'narrow' : 'wide';
      grams = (await tools.askUser('slider', sliderWidth: w) as num).toDouble();
    }

    final mealId = await tools.logMeal(classId: classId, grams: grams);
    await tools.updatePersonalModel(mealId);
    return mealId;
  }
}
