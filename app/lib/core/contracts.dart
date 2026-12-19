/// `contracts/*.schema.json`'ın Dart karşılıkları — alan alan aynı.
///
/// Kurallar:
/// - Her sınıfın `fromJson`/`toJson`'u şemadaki snake_case alan adlarını kullanır; şemada zorunlu olan
///   anahtar `toJson` çıktısında değeri null olsa bile yer alır.
/// - Enum'ların JSON değeri `wire` alanındadır; bilinmeyen değer `FormatException` fırlatır.
/// - `schema_version` uyuşmazsa `FormatException` (docs/ARAYUZLER.md: uyumsuz sürüm → tüketici hata verir).
/// - Şema değişirse: `contracts/` + bu dosya + `contracts/examples/` aynı PR'da, `schemaVersion` artar.
///
/// Doğrulama: `contracts/examples/*.example.json` Python'da şemaya karşı (`ml/tests/test_contracts.py`),
/// Dart'ta bu sınıflarla gidiş-dönüş (`test/core/contracts_test.dart`) test edilir.
library;

/// Bütün sözleşmelerin şu anki sürümü.
const int schemaVersion = 1;

typedef Json = Map<String, dynamic>;

// ---------------------------------------------------------------------------------------------------------------
// Ortak yardımcılar

void _checkVersion(Json j, String name) {
  final v = j['schema_version'];
  if (v != schemaVersion) {
    throw FormatException('$name: schema_version $v desteklenmiyor (beklenen $schemaVersion)');
  }
}

double _d(Object? v) => (v! as num).toDouble();
double? _dn(Object? v) => (v as num?)?.toDouble();
List<double> _ds(Object? v) => [for (final e in v! as List) (e as num).toDouble()];
Json _obj(Object? v) => (v! as Map).cast<String, dynamic>();

T _byWire<T extends Enum>(List<T> values, String Function(T) wire, Object? v, String name) {
  for (final e in values) {
    if (wire(e) == v) return e;
  }
  throw FormatException('$name: bilinmeyen değer "$v"');
}

// ---------------------------------------------------------------------------------------------------------------
// Enum'lar

enum ContainerType {
  plate('plate'),
  bowl('bowl'),
  none('none');

  const ContainerType(this.wire);
  final String wire;
  static ContainerType fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'container');
}

/// `geometry_features.diameter_source`: tabak çapının nereden geldiği.
enum DiameterSource {
  defaultValue('default'),
  userSetting('user_setting'),
  depth('depth'),
  referenceObject('reference_object');

  const DiameterSource(this.wire);
  final String wire;
  static DiameterSource fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'diameter_source');
}

/// `gram_posterior.slider_start`: anchoring önlemi (1).
enum SliderStart {
  posterior('posterior'),
  classPrior('class_prior');

  const SliderStart(this.wire);
  final String wire;
  static SliderStart fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'slider_start');
}

/// M4'ün kararı. Python `m4_policy/bandit.py`'deki ACTIONS ile aynı adlar.
enum PolicyAction {
  autoAcceptTop1('auto_accept_top1'),
  showTopk('show_topk'),
  askPlate('ask_plate'),
  sliderNarrow('slider_narrow'),
  sliderWide('slider_wide'),
  quickLog('quick_log');

  const PolicyAction(this.wire);
  final String wire;
  static PolicyAction fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'action');
}

enum PolicySource {
  bandit('bandit'),
  rules('rules');

  const PolicySource(this.wire);
  final String wire;
  static PolicySource fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'source');
}

/// `meal_log.label_type`: anchoring önlemleri (2) ve (3).
enum LabelType {
  sliderMoved('slider_moved'),
  sliderUntouched('slider_untouched'),
  weighed('weighed');

  const LabelType(this.wire);
  final String wire;
  static LabelType fromWire(Object? v) => _byWire(values, (e) => e.wire, v, 'label_type');
}

// ---------------------------------------------------------------------------------------------------------------
// M1 — classifier_output.schema.json

class TopK {
  final int classId;
  final double prob;
  const TopK(this.classId, this.prob);

  factory TopK.fromJson(Json j) => TopK(j['class_id'] as int, _d(j['prob']));
  Json toJson() => {'class_id': classId, 'prob': prob};
}

class ClassifierOutput {
  static const embeddingDim = 768;

  final List<TopK> topk;
  final List<double> embedding; // 768-d, L2-normalize
  final double temperature;
  final String modelId;
  final double? latencyMs;

  const ClassifierOutput({
    required this.topk,
    required this.embedding,
    required this.temperature,
    required this.modelId,
    this.latencyMs,
  });

  double get top1Prob => topk.first.prob;
  double get margin12 => topk.length > 1 ? topk[0].prob - topk[1].prob : topk[0].prob;

  factory ClassifierOutput.fromJson(Json j) {
    _checkVersion(j, 'ClassifierOutput');
    final emb = _ds(j['embedding']);
    if (emb.length != embeddingDim) {
      throw FormatException('ClassifierOutput: embedding ${emb.length} boyutlu, $embeddingDim olmalı');
    }
    return ClassifierOutput(
      topk: [for (final t in j['topk'] as List) TopK.fromJson(_obj(t))],
      embedding: emb,
      temperature: _d(j['temperature']),
      modelId: j['model_id'] as String,
      latencyMs: _dn(j['latency_ms']),
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'model_id': modelId,
    'temperature': temperature,
    'topk': [for (final t in topk) t.toJson()],
    'embedding': embedding,
    if (latencyMs != null) 'latency_ms': latencyMs,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// M2 — geometry_features.schema.json

class Ellipse {
  final double cx, cy, a, b, angleDeg;
  const Ellipse({required this.cx, required this.cy, required this.a, required this.b, required this.angleDeg});

  factory Ellipse.fromJson(Json j) =>
      Ellipse(cx: _d(j['cx']), cy: _d(j['cy']), a: _d(j['a']), b: _d(j['b']), angleDeg: _d(j['angle_deg']));
  Json toJson() => {'cx': cx, 'cy': cy, 'a': a, 'b': b, 'angle_deg': angleDeg};
}

class GeometryFeatures {
  final bool plateFound;
  final ContainerType container;
  final Ellipse? ellipse;
  final double? logAreaRatio;
  final double? plateRelSize;
  final double? tiltDeg;
  final double plateDiameterCm;
  final DiameterSource diameterSource;

  /// İsteğe bağlı (#35): log(yemek hacmi / tabak çapı³), derinlik modeliyle. Model yoksa null.
  final double? logVolumeRatio;

  /// İsteğe bağlı (#35): log(yemek taban alanı / tabak alanı), derinlik maskesiyle. Model yoksa null.
  final double? depthLogAreaRatio;
  final double? latencyMs;

  const GeometryFeatures({
    required this.plateFound,
    required this.container,
    this.ellipse,
    this.logAreaRatio,
    this.plateRelSize,
    this.tiltDeg,
    this.plateDiameterCm = 26,
    this.diameterSource = DiameterSource.defaultValue,
    this.logVolumeRatio,
    this.depthLogAreaRatio,
    this.latencyMs,
  });

  factory GeometryFeatures.fromJson(Json j) {
    _checkVersion(j, 'GeometryFeatures');
    return GeometryFeatures(
      plateFound: j['plate_found'] as bool,
      container: ContainerType.fromWire(j['container']),
      ellipse: j['ellipse'] == null ? null : Ellipse.fromJson(_obj(j['ellipse'])),
      logAreaRatio: _dn(j['log_area_ratio']),
      plateRelSize: _dn(j['plate_rel_size']),
      tiltDeg: _dn(j['tilt_deg']),
      plateDiameterCm: _dn(j['plate_diameter_cm']) ?? 26,
      diameterSource: DiameterSource.fromWire(j['diameter_source']),
      logVolumeRatio: _dn(j['log_volume_ratio']),
      depthLogAreaRatio: _dn(j['depth_log_area_ratio']),
      latencyMs: _dn(j['latency_ms']),
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'plate_found': plateFound,
    'container': container.wire,
    if (ellipse != null) 'ellipse': ellipse!.toJson(),
    'log_area_ratio': logAreaRatio,
    'plate_rel_size': plateRelSize,
    'tilt_deg': tiltDeg,
    'plate_diameter_cm': plateDiameterCm,
    'diameter_source': diameterSource.wire,
    if (logVolumeRatio != null) 'log_volume_ratio': logVolumeRatio,
    if (depthLogAreaRatio != null) 'depth_log_area_ratio': depthLogAreaRatio,
    if (latencyMs != null) 'latency_ms': latencyMs,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// M3 — gram_posterior.schema.json

class GramPosterior {
  final int classId;
  final double meanG, lo90G, hi90G, logMean, logStd;
  final int nUserLabels;
  final double? knnMeanG;
  final SliderStart? sliderStart;

  const GramPosterior({
    required this.classId,
    required this.meanG,
    required this.lo90G,
    required this.hi90G,
    required this.logMean,
    required this.logStd,
    required this.nUserLabels,
    this.knnMeanG,
    this.sliderStart,
  });

  factory GramPosterior.fromJson(Json j) {
    _checkVersion(j, 'GramPosterior');
    return GramPosterior(
      classId: j['class_id'] as int,
      meanG: _d(j['mean_g']),
      lo90G: _d(j['lo90_g']),
      hi90G: _d(j['hi90_g']),
      logMean: _d(j['log_mean']),
      logStd: _d(j['log_std']),
      nUserLabels: j['n_user_labels'] as int,
      knnMeanG: _dn(j['knn_mean_g']),
      sliderStart: j['slider_start'] == null ? null : SliderStart.fromWire(j['slider_start']),
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'class_id': classId,
    'mean_g': meanG,
    'lo90_g': lo90G,
    'hi90_g': hi90G,
    'log_mean': logMean,
    'log_std': logStd,
    'n_user_labels': nUserLabels,
    if (knnMeanG != null) 'knn_mean_g': knnMeanG,
    if (sliderStart != null) 'slider_start': sliderStart!.wire,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// M4 — policy_decision.schema.json

class PolicyContext {
  final double top1Prob, margin12, posteriorLogStd;
  final bool plateFound;

  /// Kullanıcının bu sınıftaki düzeltme oranı (0–1).
  final double pastCorrections;

  const PolicyContext({
    required this.top1Prob,
    required this.margin12,
    required this.plateFound,
    required this.posteriorLogStd,
    required this.pastCorrections,
  });

  factory PolicyContext.fromJson(Json j) => PolicyContext(
    top1Prob: _d(j['top1_prob']),
    margin12: _d(j['margin12']),
    plateFound: j['plate_found'] as bool,
    posteriorLogStd: _d(j['posterior_log_std']),
    pastCorrections: _d(j['past_corrections']),
  );

  Json toJson() => {
    'top1_prob': top1Prob,
    'margin12': margin12,
    'plate_found': plateFound,
    'posterior_log_std': posteriorLogStd,
    'past_corrections': pastCorrections,
  };
}

class PolicyDecision {
  final PolicyAction action;
  final PolicyContext context;
  final PolicySource? source;
  const PolicyDecision({required this.action, required this.context, this.source});

  factory PolicyDecision.fromJson(Json j) {
    _checkVersion(j, 'PolicyDecision');
    return PolicyDecision(
      action: PolicyAction.fromWire(j['action']),
      context: PolicyContext.fromJson(_obj(j['context'])),
      source: j['source'] == null ? null : PolicySource.fromWire(j['source']),
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'action': action.wire,
    'context': context.toJson(),
    if (source != null) 'source': source!.wire,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// M6 / M7 — meal_log.schema.json

/// Besin değerleri: 100 g için (M6 tablosu) ya da ölçeklenmiş (öğün kaydı).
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

  factory Nutrition.fromJson(Json j) => Nutrition(
    kcal: _d(j['kcal']),
    proteinG: _d(j['protein_g']),
    carbG: _d(j['carb_g']),
    fatG: _d(j['fat_g']),
    fiberG: _dn(j['fiber_g']),
  );

  Json toJson() => {
    'kcal': kcal,
    'protein_g': proteinG,
    'carb_g': carbG,
    'fat_g': fatG,
    if (fiberG != null) 'fiber_g': fiberG,
  };
}

/// Kullanıcının etkileşim maliyeti — M4 ödülünün efor kısmı.
class Interaction {
  final int taps;
  final double seconds;
  const Interaction({required this.taps, required this.seconds});

  factory Interaction.fromJson(Json j) => Interaction(taps: j['taps'] as int, seconds: _d(j['seconds']));
  Json toJson() => {'taps': taps, 'seconds': seconds};
}

class MealLog {
  final String id;
  final DateTime timestamp;

  /// null = "hiçbiri"; o zaman [freeTextName] dolu.
  final int? classId;
  final String? freeTextName;
  final double? predictedG;
  final double grams;
  final LabelType labelType;
  final bool? classCorrected;

  /// Sınıflandırıcının top-1 tahmini (kullanıcı başka sınıf ya da "hiçbiri" seçse de). `past_corrections` bununla
  /// sayılır. Fotoğrafsız (LLM ile yazılmış ya da eski) öğünde null.
  final int? top1ClassId;
  final Interaction? interaction;
  final Nutrition nutrition;
  final String? photoPath;

  const MealLog({
    required this.id,
    required this.timestamp,
    required this.classId,
    required this.grams,
    required this.labelType,
    required this.nutrition,
    this.freeTextName,
    this.predictedG,
    this.classCorrected,
    this.top1ClassId,
    this.interaction,
    this.photoPath,
  });

  factory MealLog.fromJson(Json j) {
    _checkVersion(j, 'MealLog');
    return MealLog(
      id: j['id'] as String,
      timestamp: DateTime.parse(j['timestamp'] as String),
      classId: j['class_id'] as int?,
      freeTextName: j['free_text_name'] as String?,
      predictedG: _dn(j['predicted_g']),
      grams: _d(j['grams']),
      labelType: LabelType.fromWire(j['label_type']),
      classCorrected: j['class_corrected'] as bool?,
      top1ClassId: j['top1_class_id'] as int?,
      interaction: j['interaction'] == null ? null : Interaction.fromJson(_obj(j['interaction'])),
      nutrition: Nutrition.fromJson(_obj(j['nutrition'])),
      photoPath: j['photo_path'] as String?,
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'id': id,
    'timestamp': timestamp.toIso8601String(),
    'class_id': classId,
    if (freeTextName != null) 'free_text_name': freeTextName,
    if (predictedG != null) 'predicted_g': predictedG,
    'grams': grams,
    'label_type': labelType.wire,
    if (classCorrected != null) 'class_corrected': classCorrected,
    if (top1ClassId != null) 'top1_class_id': top1ClassId,
    if (interaction != null) 'interaction': interaction!.toJson(),
    'nutrition': nutrition.toJson(),
    if (photoPath != null) 'photo_path': photoPath,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// M5: LLM ajanının gördüğü durum

/// Yerel saat, dakika hassasiyetinde, saat dilimi eki yok: `2026-12-20T13:05`.
/// Ajanın bağlamı ve `log_meal.timestamp` argümanı bu biçimi kullanır (model "dün akşam"ı buna göre hesaplar).
String localMinute(DateTime t) {
  String two(int n) => n.toString().padLeft(2, '0');
  return '${t.year.toString().padLeft(4, '0')}-${two(t.month)}-${two(t.day)}T${two(t.hour)}:${two(t.minute)}';
}

/// `agent_context.candidates[]`
class AgentCandidate {
  final int classId;
  final String name;
  final double prob;
  const AgentCandidate({required this.classId, required this.name, required this.prob});

  factory AgentCandidate.fromJson(Json j) =>
      AgentCandidate(classId: j['class_id'] as int, name: j['name'] as String, prob: _d(j['prob']));
  Json toJson() => {'class_id': classId, 'name': name, 'prob': prob};
}

/// `agent_context.selected`: seçili yemek ve ekrandaki gramaj.
class AgentSelection {
  final int classId;
  final String name;
  final double grams, lo90G, hi90G;
  const AgentSelection({
    required this.classId,
    required this.name,
    required this.grams,
    required this.lo90G,
    required this.hi90G,
  });

  factory AgentSelection.fromJson(Json j) => AgentSelection(
    classId: j['class_id'] as int,
    name: j['name'] as String,
    grams: _d(j['grams']),
    lo90G: _d(j['lo90_g']),
    hi90G: _d(j['hi90_g']),
  );
  Json toJson() => {'class_id': classId, 'name': name, 'grams': grams, 'lo90_g': lo90G, 'hi90_g': hi90G};
}

/// LLM ajanının her serbest metinde gördüğü durum. Eğitim verisindeki bağlamla birebir aynı biçimde yazılır
/// (`ml/src/kalori/m5_agent/dialogs.py`); biri değişirse fine-tune edilmiş model cihazda başka bir girdi görür.
class AgentContext {
  final DateTime now;
  final String? photoId;
  final List<AgentCandidate> candidates;
  final AgentSelection? selected;
  final double plateDiameterCm;

  const AgentContext({
    required this.now,
    required this.photoId,
    required this.candidates,
    required this.selected,
    required this.plateDiameterCm,
  });

  factory AgentContext.fromJson(Json j) {
    _checkVersion(j, 'AgentContext');
    return AgentContext(
      now: DateTime.parse(j['now'] as String),
      photoId: j['photo_id'] as String?,
      candidates: [for (final c in j['candidates'] as List) AgentCandidate.fromJson(_obj(c))],
      selected: j['selected'] == null ? null : AgentSelection.fromJson(_obj(j['selected'])),
      plateDiameterCm: _d(j['plate_diameter_cm']),
    );
  }

  Json toJson() => {
    'schema_version': schemaVersion,
    'now': localMinute(now),
    'photo_id': photoId,
    'candidates': [for (final c in candidates) c.toJson()],
    'selected': selected?.toJson(),
    'plate_diameter_cm': plateDiameterCm,
  };
}
