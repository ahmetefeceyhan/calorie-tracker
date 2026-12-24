import 'dart:math' as math;

import '../core/contracts.dart';
import '../core/ports.dart';
import 'llm_agent.dart';
import 'policy_context.dart';
import 'tools.dart';

/// Politika kararı ve karar anındaki bağlam; ödül öğün kaydedildikten sonra bununla verilir.
typedef AgentDecision = ({PolicyAction action, PolicyContext context});

/// Deterministik ajan — B planı VE varsayılan yol. Uygulamanın her akışı bununla çalışmalı.
/// FunctionGemma yalnızca serbest metin geldiğinde devreye girer; başarısız olursa buraya döner.
///
/// Akış (her dalın testi `test/m5_agent/state_machine_test.dart`):
/// 1. `classify_image` + `measure_geometry` + top-1 için `estimate_grams` → politika bir eylem seçer.
/// 2. Sınıf adımı: `show_topk` → kullanıcı seçer (başka sınıf → yeniden tahmin; "hiçbiri" → serbest metin yolu);
///    `auto_accept_top1` → top-1 sorulmadan kabul; `ask_plate` → tabak çapı sorulur, geometri yeniden ölçülür.
///    Bu üç eylem gramajı belirlemez: ardından gramaj adımı [gramStep] ile seçilir.
/// 3. Gramaj adımı: `quick_log` → "N g, kaydedeyim mi?" (hayır → geniş slider); `slider_narrow/wide` → slider.
/// 4. `log_meal` → `update_personal_model` (M3 etiketi + M4 ödülü).
///
/// Serbest metin yolu ("hiçbiri"): [llm] varsa metin önce ona gider ([_llmStep]): "pilav olması lazım" → o sınıfla
/// yeniden tahmin, "yarısını yedim" → doğrudan kayıt, "gözlemeydi" → `lookup_nutrition("gözleme")`. LLM yoksa ya da
/// düşerse ([LlmFallback]) deterministik yol: sınıf yok, M3 tahmini yok → `lookup_nutrition(name)`; bulunamazsa
/// kullanıcıya besin değeri bilinmeden kaydedilsin mi diye sorulur; gramaj yazılı sorulur. M3 bu öğünden öğrenmez.
///
/// [run] öğünün kimliğini döner; kullanıcı herhangi bir adımda iptal ederse null.
class StateMachineAgent {
  final AgentTools tools;
  final QuestionPolicy policy;

  /// `past_corrections` kaynağı (sınıf → oran). Uygulamada öğün günlüğünden hesaplanır ([pastCorrections]).
  final Future<double> Function(int classId) corrections;

  /// Politikanın kararı bildirilir; `update_personal_model` M4 ödülünü bununla verir.
  final void Function(AgentDecision decision)? onDecision;

  /// Serbest metni araç çağrılarına çeviren LLM ajanı (#28). null = yalnızca deterministik yol.
  final LlmAgent? llm;

  /// Dil modeli çalışırken true, bitince false ile çağrılır; arayüz "Düşünüyorum…" gösterir (çağrı saniyeler sürer).
  final void Function(bool thinking)? onThinking;

  /// LLM bağlamındaki yemek adları (uygulamada `ClassNames.of`).
  final String Function(int classId) className;

  /// Bağlamdaki `now`; testlerde sabitlenir.
  final DateTime Function() clock;

  /// Gramaj adımının eşikleri (`ml/configs/m4.yaml` `rules` ile aynı).
  static const quickLogLogStd = 0.10, wideLogStd = 0.35;

  /// Yazılı gramaj sorusu en fazla bu kadar tekrarlanır; sonra öğün yazılmaz.
  static const maxGramAttempts = 3;

  StateMachineAgent(
    this.tools,
    this.policy, {
    Future<double> Function(int classId)? corrections,
    this.onDecision,
    this.llm,
    this.onThinking,
    String Function(int classId)? className,
    DateTime Function()? clock,
  }) : corrections = corrections ?? ((_) async => PastCorrections.p0),
       className = className ?? ((id) => 'Sınıf $id'),
       clock = clock ?? DateTime.now;

  /// Sınıf belli olduktan sonra gramaj nasıl sorulacak (kural politikasının gramaj kısmı).
  static PolicyAction gramStep(GeometryFeatures geo, GramPosterior post) {
    if (!geo.plateFound) return PolicyAction.sliderWide;
    if (post.logStd < quickLogLogStd) return PolicyAction.quickLog;
    return post.logStd > wideLogStd ? PolicyAction.sliderWide : PolicyAction.sliderNarrow;
  }

  Future<String?> run(String photoId) async {
    final cls = await tools.classifyImage(photoId);
    var geo = await tools.measureGeometry(photoId);
    var classId = cls.topk.first.classId;
    var post = await tools.estimateGrams(photoId, classId);

    final ctx = policyContext(cls, geo, post, pastCorrections: await corrections(classId));
    var action = policy.decide(ctx);
    onDecision?.call((action: action, context: ctx));

    switch (action) {
      case PolicyAction.showTopk:
        final pick = await tools.showTopk(3);
        if (pick.freeText != null) {
          final viaLlm = await _llmStep(
            pick.freeText!,
            photoId: photoId,
            cls: cls,
            geo: geo,
            classId: classId,
            post: post,
          );
          return viaLlm == null ? _freeText(pick.freeText!) : viaLlm.call();
        }
        if (pick.classId == null) return null; // iptal
        if (pick.classId != classId) {
          classId = pick.classId!;
          post = await tools.estimateGrams(photoId, classId);
        }
        action = gramStep(geo, post);
      case PolicyAction.autoAcceptTop1:
        action = gramStep(geo, post);
      case PolicyAction.askPlate:
        if (await tools.askUser(AskKind.plateSize) == null) return null;
        final geoNew = await tools.measureGeometry(photoId);
        if (!identical(geoNew, geo)) {
          geo = geoNew;
          post = await tools.estimateGrams(photoId, classId);
        }
        action = gramStep(geo, post);
      case PolicyAction.quickLog || PolicyAction.sliderNarrow || PolicyAction.sliderWide:
        break;
    }

    final grams = switch (action) {
      PolicyAction.quickLog => await _quickLog(post),
      PolicyAction.sliderNarrow => await _slider(SliderWidth.narrow),
      _ => await _slider(SliderWidth.wide),
    };
    if (grams == null) return null;
    return _log(classId: classId, grams: grams);
  }

  Future<String> _log({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp}) async {
    final mealId = await tools.logMeal(
      classId: classId,
      grams: grams,
      eatenFraction: eatenFraction,
      timestamp: timestamp,
    );
    await tools.updatePersonalModel(mealId);
    return mealId;
  }

  Future<double?> _quickLog(GramPosterior post) async {
    final ok = await tools.askUser(AskKind.confirm, text: '${post.meanG.round()} g, kaydedeyim mi?');
    if (ok == null) return null;
    return ok == true ? post.meanG : _slider(SliderWidth.wide);
  }

  Future<double?> _slider(SliderWidth width) async =>
      (await tools.askUser(AskKind.slider, sliderWidth: width) as num?)?.toDouble();

  /// LLM'e sorar; uygulanabilir bir çağrı döndüyse öğünü tamamlayan adımı, düşerse null (→ deterministik yol).
  /// İlk çağrı belirleyicidir: `log_meal` → kaydet; `estimate_grams` → o sınıfla yeniden tahmin + gramaj adımı;
  /// `lookup_nutrition(name)` → deterministik yol LLM'in sadeleştirdiği adla. Diğer çağrılar bu adımda
  /// anlamsızdır (ör. `show_topk`: kullanıcı zaten listeyi reddetti) → düşme sayılır.
  Future<Future<String?> Function()?> _llmStep(
    String text, {
    required String photoId,
    required ClassifierOutput cls,
    required GeometryFeatures geo,
    required int classId,
    required GramPosterior post,
  }) async {
    final agent = llm;
    if (agent == null) return null;
    final ctx = AgentContext(
      now: clock(),
      photoId: photoId,
      candidates: [
        for (final t in cls.topk) AgentCandidate(classId: t.classId, name: className(t.classId), prob: t.prob),
      ],
      selected: AgentSelection(
        classId: classId,
        name: className(classId),
        grams: post.meanG,
        lo90G: post.lo90G,
        hi90G: post.hi90G,
      ),
      plateDiameterCm: geo.plateDiameterCm,
    );
    onThinking?.call(true);
    final LlmOutcome outcome;
    try {
      outcome = await agent.interpret(ctx, text);
    } finally {
      onThinking?.call(false);
    }
    if (outcome is! LlmCalls) return null;
    final call = outcome.calls.first;
    switch (call.tool) {
      case AgentTool.logMeal:
        final ts = call.string('timestamp');
        return () => _log(
          classId: call.classId,
          grams: call.number('grams')!,
          eatenFraction: call.number('eaten_fraction') ?? 1,
          timestamp: ts == null ? null : parseLocalMinute(ts),
        );
      case AgentTool.estimateGrams:
        final id = call.classId!;
        return () async {
          final p = await tools.estimateGrams(photoId, id);
          final grams = switch (gramStep(geo, p)) {
            PolicyAction.quickLog => await _quickLog(p),
            PolicyAction.sliderNarrow => await _slider(SliderWidth.narrow),
            _ => await _slider(SliderWidth.wide),
          };
          return grams == null ? null : _log(classId: id, grams: grams);
        };
      case AgentTool.lookupNutrition when call.string('name') != null:
        return () => _freeText(call.string('name')!);
      default:
        agent.stats.unusable++;
        return null;
    }
  }

  Future<String?> _freeText(String name) async {
    if (await tools.lookupNutrition(name: name) == null) {
      final ok = await tools.askUser(
        AskKind.confirm,
        text: '"$name" besin tablosunda yok. Kalorisi bilinmeden (0 kcal) kaydedeyim mi?',
      );
      if (ok != true) return null;
    }
    var prompt = '$name: yaklaşık kaç gram?';
    for (var i = 0; i < maxGramAttempts; i++) {
      final answer = await tools.askUser(AskKind.freeText, text: prompt);
      if (answer == null) return null;
      final grams = parseGramsText('$answer');
      if (grams != null) return _log(grams: grams);
      prompt = 'Gramı sayı olarak yazar mısın? (ör. 250)';
    }
    return null;
  }
}

/// "250", "250 g", "250,5 gr", "yaklaşık 300" → gram; 1–3000 dışında ya da sayı yoksa null.
double? parseGramsText(String s) {
  final m = RegExp(r'\d+(?:[.,]\d+)?').firstMatch(s);
  if (m == null) return null;
  final g = double.parse(m[0]!.replaceAll(',', '.'));
  return g >= 1 && g <= 3000 ? g : null;
}

/// M4 ödülü: `r = -(w_taps·taps + w_seconds·sn + w_log_err·|log hata| + w_class_corr·sınıf_düzeltmesi)`.
/// Formül ve ağırlıklar `ml/src/kalori/m4_policy/bandit.py` `reward()` ve `ml/configs/m4.yaml` ile aynı (M4, Rol C);
/// iki dildeki eşitlik aynı sayı ile iki test paketinde de doğrulanıyor.
double policyReward({
  required int taps,
  required double seconds,
  required double logErr,
  required bool classCorrected,
  double wTaps = 0.05,
  double wSeconds = 0.01,
  double wLogErr = 1.0,
  double wClassCorr = 1.0,
}) => -(wTaps * taps + wSeconds * seconds + wLogErr * logErr.abs() + wClassCorr * (classCorrected ? 1 : 0));

/// Gramaj tahmininin log hatası: `log(tabaktaki gram) − log(tahmin)`. Tahmin yoksa ("hiçbiri" yolu) 0.
double logError(double servedG, double? predictedG) =>
    predictedG == null || predictedG <= 0 || servedG <= 0 ? 0 : math.log(servedG) - math.log(predictedG);
