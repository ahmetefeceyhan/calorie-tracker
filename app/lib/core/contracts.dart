/// contracts/*.schema.json'ın Dart karşılıkları. Şema değişirse burası da değişir (schema_version).
class TopK {
  final int classId;
  final double prob;
  const TopK(this.classId, this.prob);
  factory TopK.fromJson(Map<String, dynamic> j) => TopK(j['class_id'] as int, (j['prob'] as num).toDouble());
}

class ClassifierOutput {
  final List<TopK> topk;
  final List<double> embedding; // 768-d, L2-normalize
  final double temperature;
  final String modelId;
  const ClassifierOutput({
    required this.topk,
    required this.embedding,
    required this.temperature,
    required this.modelId,
  });
  double get top1Prob => topk.first.prob;
  double get margin12 => topk.length > 1 ? topk[0].prob - topk[1].prob : topk[0].prob;
}

enum ContainerType { plate, bowl, none }

class GeometryFeatures {
  final bool plateFound;
  final ContainerType container;
  final double? logAreaRatio;
  final double? plateRelSize;
  final double? tiltDeg;
  final double plateDiameterCm;
  final List<double> embeddingPca;
  const GeometryFeatures({
    required this.plateFound,
    required this.container,
    this.logAreaRatio,
    this.plateRelSize,
    this.tiltDeg,
    this.plateDiameterCm = 26,
    this.embeddingPca = const [],
  });
}

class GramPosterior {
  final int classId;
  final double meanG, lo90G, hi90G, logMean, logStd;
  final int nUserLabels;
  const GramPosterior({
    required this.classId,
    required this.meanG,
    required this.lo90G,
    required this.hi90G,
    required this.logMean,
    required this.logStd,
    required this.nUserLabels,
  });
}

enum PolicyAction { autoAcceptTop1, showTopk, askPlate, sliderNarrow, sliderWide, quickLog }

enum LabelType { sliderMoved, sliderUntouched, weighed }

/// M6 çıktısı: 100 g (veya ölçeklenmiş) besin değerleri. `meal_log.schema.json` → `nutrition`.
class Nutrition {
  final double kcal, proteinG, carbG, fatG;
  final double? fiberG;
  const Nutrition({required this.kcal, required this.proteinG, required this.carbG, required this.fatG, this.fiberG});

  /// 100 g değerlerini [grams] grama ölçekler.
  Nutrition scaledTo(double grams) {
    final f = grams / 100;
    return Nutrition(
      kcal: kcal * f,
      proteinG: proteinG * f,
      carbG: carbG * f,
      fatG: fatG * f,
      fiberG: fiberG == null ? null : fiberG! * f,
    );
  }
}
