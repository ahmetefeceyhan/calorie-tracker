import '../core/contracts.dart';
import '../core/services.dart';
import '../data/meal_repository.dart';
import 'state_machine.dart';
import 'tools.dart';
import 'user_interaction.dart';

/// [AgentTools]'un gerçek implementasyonu: araç çağrılarını modüllere (ports), kullanıcıya
/// ([UserInteraction]) ve günlüğe ([MealRepository]) bağlar. Durum makinesi de LLM ajanı da bunu kullanır.
///
/// Bir fotoğraf için yapılan sınıflandırma ve geometri sonuçları önbellekte tutulur; aynı fotoğraf için
/// araç ikinci kez çağrılınca model yeniden çalışmaz. `tools.json`'daki `log_meal` ve `ask_user` fotoğraf
/// kimliği almaz: ikisi de en son sınıflandırılan ("etkin") fotoğrafa uygulanır.
class AppAgentTools implements AgentTools {
  final AppServices services;
  final UserInteraction ui;
  final MealRepository meals;
  final DateTime Function() _now;
  final String Function() _newId;

  /// Tabak çapı ve kaynağı ayarlardan okunur; ajan sorup değişirse ayarlara yazılır.
  double get plateDiameterCm => services.settings.plateDiameterCm;
  DiameterSource get diameterSource => services.settings.diameterSource;

  AppAgentTools({
    required this.services,
    required this.ui,
    required this.meals,
    DateTime Function()? now,
    String Function()? newId,
  }) : _now = now ?? DateTime.now,
       _newId = newId ?? _timestampId(now ?? DateTime.now);

  final _photoPaths = <String, String>{};
  final _cls = <String, ClassifierOutput>{};
  final _geo = <String, GeometryFeatures>{};
  final _mealPhotos = <String, String>{};
  final _servedGrams = <String, double>{};
  final _decisions = <String, AgentDecision>{};
  _Session? _session;

  /// Kameranın kaydettiği dosyayı araçların kullanacağı bir kimliğe bağlar.
  String registerPhoto(String path) {
    final id = 'photo-${_newId()}';
    _photoPaths[id] = path;
    return id;
  }

  /// Durum makinesinin politika kararı ([StateMachineAgent.onDecision]); etkin öğüne bağlanır ve
  /// `update_personal_model` M4 ödülünü bununla verir. LLM yolunda karar yoktur, ödül de verilmez.
  void recordDecision(AgentDecision decision) => _active.decision = decision;

  String _path(String photoId) =>
      _photoPaths[photoId] ?? (throw ArgumentError.value(photoId, 'photoId', 'kayıtlı fotoğraf yok'));

  _Session get _active => _session ?? (throw StateError('Önce classify_image çağrılmalı'));

  @override
  Future<ClassifierOutput> classifyImage(String photoId) async {
    final out = _cls[photoId] ??= await services.classifier.classify(_path(photoId));
    if (_session?.photoId != photoId) _session = _Session(photoId, _now());
    return out;
  }

  @override
  Future<GeometryFeatures> measureGeometry(String photoId) async =>
      _geo[photoId] ??= await services.geometry.measure(_path(photoId), plateDiameterCm: plateDiameterCm);

  @override
  Future<GramPosterior> estimateGrams(String photoId, int classId) async {
    final cls = await classifyImage(photoId);
    final geo = await measureGeometry(photoId);
    final post = services.portion.posterior(classId, cls, geo);
    _active
      ..classId = classId
      ..posterior = post;
    return post;
  }

  @override
  Future<TopkChoice> showTopk(int k) async {
    final s = _active;
    final options = _cls[s.photoId]!.topk.take(k).toList();
    s.taps++;
    final choice = await ui.pickClass(options);
    if (choice == null) return (classId: null, freeText: null);
    if (choice.classId != null) s.classId = choice.classId;
    if (choice.freeText != null) {
      s
        ..classId = null
        ..freeText = choice.freeText;
    }
    return choice;
  }

  @override
  Future<Object?> askUser(AskKind kind, {String? text, SliderWidth? sliderWidth}) async {
    final s = _active;
    s.taps++;
    switch (kind) {
      case AskKind.plateSize:
        final cm = await ui.askPlateDiameterCm(plateDiameterCm);
        if (cm != null && cm != plateDiameterCm) {
          services.settings
            ..plateDiameterCm = cm
            ..diameterSource = DiameterSource.userSetting;
          await services.saveSettings();
          _geo.remove(s.photoId); // geometri tabak çapına bağlı → yeniden ölçülmeli
        }
        return cm;
      case AskKind.slider:
        final post = s.posterior ?? (throw StateError('Slider için önce estimate_grams çağrılmalı'));
        final r = await ui.askGrams(post, sliderWidth ?? SliderWidth.wide);
        if (r == null) return null;
        s
          ..labelType = r.labelType
          ..eatenFraction = r.eatenFraction;
        return r.grams;
      case AskKind.confirm:
        final ok = await ui.confirm(text ?? '');
        if (ok == true) s.labelType = LabelType.sliderUntouched; // tahmini olduğu gibi kabul etti
        return ok;
      case AskKind.freeText:
        return ui.askFreeText(text ?? '');
    }
  }

  @override
  Future<Nutrition?> lookupNutrition({int? classId, String? name}) async {
    if (classId != null) return services.nutrition.per100g(classId);
    if (name != null) return services.nutrition.per100gByName(name);
    return null;
  }

  @override
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp}) async {
    final s = _active;
    final cid = classId ?? s.classId;
    // Açık argüman (LLM: "yarısını yedim") önceliklidir; yoksa slider ekranında seçilen oran.
    final fraction = eatenFraction != 1 ? eatenFraction : s.eatenFraction;
    final eaten = grams * fraction;
    final per100 = await lookupNutrition(classId: cid, name: s.freeText);
    final top1 = _cls[s.photoId]?.topk.first.classId;

    final meal = MealLog(
      id: _newId(),
      timestamp: timestamp ?? _now(),
      classId: cid,
      freeTextName: cid == null ? s.freeText : null,
      // "Hiçbiri" yolunda tahmin top-1 sınıfına aitti; bu yemeğin tahmini yok.
      predictedG: cid == null ? null : s.posterior?.meanG,
      grams: eaten,
      // Etiket türü bilinmiyorsa (ör. LLM gramajı doğrudan verdi) en zayıf etiket: M3 onu az ağırlıklandırır.
      labelType: s.labelType ?? LabelType.sliderUntouched,
      classCorrected: top1 != null && cid != top1,
      top1ClassId: top1,
      interaction: Interaction(taps: s.taps, seconds: _now().difference(s.startedAt).inMilliseconds / 1000),
      // Adla da bulunamayan yemekte besin değeri bilinmiyor; şimdilik 0 yazılıyor (#20: kullanıcıya sorulacak).
      nutrition: per100?.scaledTo(eaten) ?? const Nutrition(kcal: 0, proteinG: 0, carbG: 0, fatG: 0),
      photoPath: _photoPaths[s.photoId],
    );
    await meals.save(meal);
    _mealPhotos[meal.id] = s.photoId;
    _servedGrams[meal.id] = grams;
    if (s.decision != null) _decisions[meal.id] = s.decision!;
    return meal.id;
  }

  @override
  Future<void> updatePersonalModel(String mealId) async {
    final meal = await meals.byId(mealId) ?? (throw ArgumentError.value(mealId, 'mealId', 'öğün yok'));
    final photoId = _mealPhotos[mealId];
    final cls = _cls[photoId];
    final geo = _geo[photoId];
    final served = _servedGrams[mealId] ?? meal.grams;
    // "Hiçbiri" yolu veya fotoğrafı olmayan (içe aktarılmış) öğün: M3'e etiket olmaz.
    if (meal.classId != null && cls != null && geo != null) {
      // M3 tabaktaki porsiyonu öğrenir: yenilen oran değil, fotoğraftaki gramaj.
      services.portion.update(meal.classId!, cls, geo, served, meal.labelType);
    }
    final decision = _decisions.remove(mealId);
    if (decision != null) {
      final r = policyReward(
        taps: meal.interaction?.taps ?? 0,
        seconds: meal.interaction?.seconds ?? 0,
        logErr: logError(served, meal.predictedG),
        classCorrected: meal.classCorrected ?? false,
      );
      services.policy.reward(decision.action, decision.context, r);
    }
    await services.saveModels();
  }
}

/// Bir fotoğrafın sınıflandırılmasından günlüğe yazılmasına kadarki etkileşim.
class _Session {
  final String photoId;
  final DateTime startedAt;
  int? classId;
  String? freeText;
  GramPosterior? posterior;
  LabelType? labelType;
  double eatenFraction = 1;
  int taps = 0;
  AgentDecision? decision;
  _Session(this.photoId, this.startedAt);
}

String Function() _timestampId(DateTime Function() now) {
  var n = 0;
  return () => '${now().microsecondsSinceEpoch.toRadixString(36)}-${(n++).toRadixString(36)}';
}
