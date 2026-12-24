import 'dart:async';
import 'dart:convert';

import '../core/contracts.dart';
import 'tools.dart';

/// M5 — LLM ajanı (#28): serbest metni `contracts/tools.json` araç çağrılarına çevirir.
///
/// Model (FunctionGemma 270M, `.litertlm`) [LlmBackend] arkasındadır; bu dosya modelden bağımsızdır ve onun her
/// başarısızlığını yakalar. Kural: LLM yalnızca bir YARDIMCIDIR. Şu durumların hepsinde [LlmFallback] döner ve
/// çağıran (StateMachineAgent) deterministik yola devam eder:
///   - model yok / yüklenemedi ([FallbackReason.notLoaded], [FallbackReason.loadError])
///   - süre aşıldı ([timeout], varsayılan 10 sn) ([FallbackReason.timeout]). Galaxy Tab S6 Lite'ta (GPU) çağrı başına
///     medyan 4,7 sn, en kötü 6,7 sn ölçüldü (#34); 10 sn bunun üstünde pay bırakır, kullanıcı beklerken
///     "Düşünüyorum…" görür (StateMachineAgent.onThinking)
///   - model hata fırlattı ([FallbackReason.error])
///   - çağrı tools.json'a ya da bağlama uymuyor ([FallbackReason.invalidCall])
///   - hiçbir araç çağrılmadı ([FallbackReason.noCall])
///   - zaman aşımına uğramış önceki üretim hâlâ sürüyor ([FallbackReason.busy]); ikinci üretim başlatılmaz, çünkü
///     `Future.timeout` modeli durdurmaz ve iki üretim üst üste belleği ikiye katlar
///   - model art arda [maxConsecutiveFailures] kez zaman aşımı/hata verdi ya da bellek baskısı geldi ([release]):
///     o oturumda bir daha çağrılmaz ([FallbackReason.disabled])
/// Düşmeler [stats]'ta sayılır (rapor metriği: durum makinesine düşme oranı, #34).
class LlmAgent {
  final LlmBackend backend;
  final ToolSchemas schemas;
  final Duration timeout;
  final int maxConsecutiveFailures;
  final LlmStats stats = LlmStats();

  Future<void>? _inflight;
  int _consecutiveFailures = 0;
  bool _disabled = false;

  LlmAgent(this.backend, this.schemas, {this.timeout = const Duration(seconds: 10), this.maxConsecutiveFailures = 3});

  /// Model bu oturumda kapatıldı mı (art arda hata ya da bellek baskısı).
  bool get disabled => _disabled;

  /// Bellek baskısında (işletim sistemi uyarısı) modeli bırakır ve oturumun geri kalanında kapatır.
  /// Sürmekte olan bir üretim varsa onun bitmesi beklenir.
  Future<void> release() async {
    _disabled = true;
    await _inflight;
    await backend.close();
  }

  /// Modelin girdisi: bağlam tek satır JSON (eğitim verisiyle birebir aynı, `docs/AJAN_DIYALOG.md`).
  static String contextLine(AgentContext ctx) => jsonEncode(ctx.toJson());

  Future<LlmOutcome> interpret(AgentContext ctx, String userText) async {
    final outcome = await _interpret(ctx, userText);
    stats.record(outcome);
    return outcome;
  }

  Future<LlmOutcome> _interpret(AgentContext ctx, String userText) async {
    if (_disabled) return const LlmFallback(FallbackReason.disabled);
    if (_inflight != null) return const LlmFallback(FallbackReason.busy);
    if (!backend.isReady) return const LlmFallback(FallbackReason.notLoaded);
    final List<RawToolCall> raw;
    final generation = Future.sync(() => backend.generate(contextLine(ctx), userText));
    // Zaman aşımından sonra da üretim bitene kadar "meşgul": sonucu ve hatası yutulur.
    final done = generation.then<void>((_) {}, onError: (Object _) {});
    _inflight = done;
    unawaited(done.whenComplete(() => _inflight = null));
    try {
      raw = await generation.timeout(timeout);
    } on TimeoutException {
      return _failure(const LlmFallback(FallbackReason.timeout));
    } on LlmLoadException catch (e) {
      return _failure(LlmFallback(FallbackReason.loadError, '$e'));
    } catch (e) {
      return _failure(LlmFallback(FallbackReason.error, '$e'));
    }
    // Model cevap verdi: çağrı geçersiz olsa da model çalışıyor demektir.
    _consecutiveFailures = 0;
    if (raw.isEmpty) return const LlmFallback(FallbackReason.noCall);
    final calls = <ToolCall>[];
    for (final r in raw) {
      final problem = schemas.validate(r.name, r.arguments) ?? _checkContext(r, ctx);
      if (problem != null) return LlmFallback(FallbackReason.invalidCall, problem);
      final silent = _unmentionedClass(r, ctx, userText);
      if (silent != null) return LlmFallback(FallbackReason.unmentionedClass, silent);
      calls.add(ToolCall(AgentTool.values.firstWhere((t) => t.wire == r.name), r.arguments));
    }
    return LlmCalls(calls);
  }

  /// Sessiz yanlış yemek koruması (yalnız cihazda; eğitim verisi denetimine girmez).
  ///
  /// Model seçili yemekten başka bir sınıf seçtiyse o yemeğin adı kullanıcının metninde geçmeli. Fine-tune edilmiş
  /// modelin test setindeki hatalarında ad doğru, `class_id` yanlış aday oluyordu ("pilav olması lazım" → taze
  /// fasulye). Aday bağlamda olduğu için şemadan ve bağlamdan geçer, yanlış yemek sessizce kaydedilirdi.
  /// Test setinde bu tür 3 hatanın 3'ünü yakalar, 72 doğru çağrının hiçbirini reddetmez (`llm_agent_test.dart`).
  static String? _unmentionedClass(RawToolCall c, AgentContext ctx, String userText) {
    final id = c.arguments['class_id'];
    if (id == null || id == ctx.selected?.classId) return null;
    final name = ctx.candidates.where((x) => x.classId == id).firstOrNull?.name;
    if (name == null || mentionsName(name, userText)) return null;
    return '${c.name}: class_id $id ($name) metinde geçmiyor';
  }

  LlmFallback _failure(LlmFallback f) {
    if (++_consecutiveFailures >= maxConsecutiveFailures) _disabled = true;
    return f;
  }

  /// Şemanın göremediği tutarlılık: sınıf ve fotoğraf bağlamdakiler, zaman damgası okunabilir.
  /// Python'daki `dialogs.validate_record` ile aynı kurallar.
  static String? _checkContext(RawToolCall c, AgentContext ctx) {
    final args = c.arguments;
    final known = {for (final x in ctx.candidates) x.classId, if (ctx.selected != null) ctx.selected!.classId};
    if (args.containsKey('class_id') && !known.contains(args['class_id'])) {
      return '${c.name}: class_id ${args['class_id']} bağlamda yok';
    }
    if (args.containsKey('photo_id') && args['photo_id'] != ctx.photoId) {
      return '${c.name}: photo_id bağlamdakiyle aynı değil';
    }
    final ts = args['timestamp'];
    if (ts != null && parseLocalMinute(ts as String) == null) return '${c.name}: timestamp okunamadı: $ts';
    return null;
  }
}

/// Modelin ham çıktısı: ad + argümanlar (flutter_edge_ai'nin fonksiyon çağrısı yanıtı buna çevrilir).
typedef RawToolCall = ({String name, Map<String, Object?> arguments});

/// Cihazdaki dil modeli. Uygulamada FunctionGemma (flutter_edge_ai), testlerde sahtesi.
abstract interface class LlmBackend {
  /// Model yüklü ve çağrılabilir mi. Yüklenmemişse ajan modeli hiç çağırmadan düşer.
  bool get isReady;

  /// [contextLine] + [userText] → sıradaki araç çağrıları (boş liste = araç yok).
  /// Yükleme sorunu [LlmLoadException], diğer her hata olduğu gibi fırlatılır.
  Future<List<RawToolCall>> generate(String contextLine, String userText);

  /// Modeli bellekten bırakır.
  Future<void> close();
}

class LlmLoadException implements Exception {
  final String message;
  const LlmLoadException(this.message);
  @override
  String toString() => 'LlmLoadException: $message';
}

/// Doğrulanmış bir araç çağrısı.
class ToolCall {
  final AgentTool tool;
  final Map<String, Object?> arguments;
  const ToolCall(this.tool, this.arguments);

  int? get classId => arguments['class_id'] as int?;
  double? number(String key) => (arguments[key] as num?)?.toDouble();
  String? string(String key) => arguments[key] as String?;

  @override
  String toString() => '${tool.wire}(${jsonEncode(arguments)})';
}

sealed class LlmOutcome {
  const LlmOutcome();
}

class LlmCalls extends LlmOutcome {
  final List<ToolCall> calls;
  const LlmCalls(this.calls);
}

class LlmFallback extends LlmOutcome {
  final FallbackReason reason;
  final String? detail;
  const LlmFallback(this.reason, [this.detail]);
  @override
  String toString() => 'LlmFallback(${reason.name}${detail == null ? '' : ': $detail'})';
}

enum FallbackReason { notLoaded, loadError, timeout, error, invalidCall, unmentionedClass, noCall, busy, disabled }

/// Düşme sayaçları (#34 raporu: "durum makinesine düşme oranı" ve nedenleri).
class LlmStats {
  int calls = 0;
  final Map<FallbackReason, int> fallbacks = {};

  /// Geçerli ama o adımda uygulanamayan çağrılar (ör. "hiçbiri" sonrası `show_topk`); deterministik yola düşülür.
  int unusable = 0;

  void record(LlmOutcome o) {
    calls++;
    if (o is LlmFallback) fallbacks[o.reason] = (fallbacks[o.reason] ?? 0) + 1;
  }

  int get fallbackCount => fallbacks.values.fold(unusable, (a, b) => a + b);
  double get fallbackRate => calls == 0 ? 0 : fallbackCount / calls;
}

/// `contracts/tools.json` parametre şemaları; çağrıları Python'daki `dialogs.validate_call` ile aynı kurallarla
/// denetler: araç adı, zorunlu argümanlar, bilinmeyen argüman yok, tip (integer/number/string), enum, aralık.
class ToolSchemas {
  final Map<String, Map<String, Object?>> _params;
  ToolSchemas._(this._params);

  factory ToolSchemas.parse(String toolsJson) {
    final tools = ((jsonDecode(toolsJson) as Map)['tools'] as List).cast<Map<String, Object?>>();
    return ToolSchemas._({for (final t in tools) t['name']! as String: (t['parameters']! as Map).cast()});
  }

  /// Uymuyorsa nedenini, uyuyorsa null döner.
  String? validate(String name, Map<String, Object?> args) {
    final schema = _params[name];
    if (schema == null) return 'bilinmeyen araç: $name';
    final props = ((schema['properties'] as Map?) ?? const {}).cast<String, Map<String, Object?>>();
    for (final r in ((schema['required'] as List?) ?? const []).cast<String>()) {
      if (!args.containsKey(r)) return '$name: eksik argüman $r';
    }
    for (final MapEntry(:key, :value) in args.entries) {
      final p = props[key];
      if (p == null) return '$name: bilinmeyen argüman $key';
      final problem = _checkValue(p, value);
      if (problem != null) return '$name.$key: $problem';
    }
    return null;
  }

  static String? _checkValue(Map<String, Object?> p, Object? v) {
    final allowed = p['enum'] as List?;
    if (allowed != null && !allowed.contains(v)) return '$v izinli değil ($allowed)';
    switch (p['type']) {
      case 'integer':
        // JSON'da 2.0 da tamsayıdır (jsonschema ile aynı).
        if (v is! num || v != v.roundToDouble()) return 'tamsayı olmalı: $v';
      case 'number':
        if (v is! num) return 'sayı olmalı: $v';
      case 'string':
        if (v is! String) return 'metin olmalı: $v';
    }
    if (v is num) {
      final lo = p['minimum'] as num?, hi = p['maximum'] as num?;
      if (lo != null && v < lo) return '$v < $lo';
      if (hi != null && v > hi) return '$v > $hi';
    }
    return null;
  }
}

/// `2026-12-20T13:05` → yerel DateTime; biçim uymuyorsa null. [localMinute]'ın tersi.
DateTime? parseLocalMinute(String s) {
  final m = RegExp(r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$').firstMatch(s);
  if (m == null) return null;
  final p = [for (var i = 1; i <= 5; i++) int.parse(m[i]!)];
  final t = DateTime(p[0], p[1], p[2], p[3], p[4]);
  // 2026-02-30 gibi taşan tarihleri reddet.
  return t.month == p[1] && t.day == p[2] && t.hour == p[3] ? t : null;
}

/// Yemek adının bir kelimesi (en az 4 harf) metinde, Türkçe ekleri tolere ederek geçiyor mu: kelimelerin ilk
/// 5 harfi (kısaysa tamamı) karşılaştırılır, büyük/küçük harf ve Türkçe karakter farkı yok sayılır.
/// "Pirinç pilavı" ↔ "pilav olması lazım", "Kebap" ↔ "kebaptı bu", "Yaprak sarma" ↔ "sarma yedim".
bool mentionsName(String name, String text) {
  final said = _words(text);
  for (final w in _words(name)) {
    if (w.length < 4) continue;
    final k = w.length < 5 ? w.length : 5;
    if (said.any((t) => t.length >= k && t.substring(0, k) == w.substring(0, k))) return true;
  }
  return false;
}

List<String> _words(String s) {
  const from = 'çğıöşüâîûÇĞİIÖŞÜ', to = 'cgiosuaiucgiiosu';
  final b = StringBuffer();
  for (final ch in s.split('')) {
    final i = from.indexOf(ch);
    b.write(i >= 0 ? to[i] : ch.toLowerCase());
  }
  return b.toString().split(RegExp(r'[^a-z0-9]+')).where((w) => w.isNotEmpty).toList();
}
