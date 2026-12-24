import 'dart:convert';
import 'dart:io';

import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';

import 'llm_agent.dart';

/// M5 — cihazdaki FunctionGemma 270M (`.litertlm`, flutter_edge_ai + LiteRT-LM) için [LlmBackend] (#28).
///
/// Girdi, eğitimdekiyle aynı (`ml/src/kalori/m5_agent/finetune_functiongemma.py`):
///   - sistem (developer) mesajı: [developerPrompt]; araç bildirimleri `tools.json`'dan ([toolsFromContract]),
///   - kullanıcı mesajı: `contextLine + "\n" + userText`.
/// FunctionGemma tek turludur: her istek yeni bir sohbet açar, geçmiş taşınmaz.
///
/// Yükleme tembeldir. Model ilk [generate]'te kurulur ve açılır; açılamazsa [LlmLoadException] fırlatılır,
/// [isReady] false'a döner ve ajan bir daha denemeden durum makinesine düşer. Dosya açılıştan sonra inerse
/// (indirme ekranı) yeniden başlatma gerekmez.
class EdgeAiBackend implements LlmBackend {
  /// Eğitimdeki `DEVELOPER_PROMPT` ile birebir aynı.
  static const developerPrompt = 'You are a model that can do function calling with the following functions';

  final String modelPath;
  final List<Tool> tools;
  final int maxTokens;

  /// İstenen hızlandırıcı (null = kütüphanenin varsayılanı). İstenen açılamazsa motor CPU'ya düşer; gerçekte
  /// kullanılan [activeBackend]'dedir.
  final PreferredBackend? preferredBackend;

  /// Ayarlardaki "dil modeli" anahtarı; her istekte okunur, kapatılınca model çağrılmaz.
  final bool Function() enabled;

  InferenceModel? _model;
  Future<InferenceModel>? _loading;
  bool _failed = false;

  EdgeAiBackend({
    required this.modelPath,
    required String toolsJson,
    this.maxTokens = 1024,
    this.preferredBackend,
    bool Function()? enabled,
  }) : tools = toolsFromContract(toolsJson),
       enabled = enabled ?? (() => true);

  /// Açık, dosya inmiş ve daha önce yüklenirken hata vermemiş.
  @override
  bool get isReady => !_failed && enabled() && File(modelPath).existsSync();

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) async {
    final model = await _load();
    final chat = await model.openChat(
      tools: tools,
      supportsFunctionCalls: true,
      modelType: ModelType.functionGemma,
      systemInstruction: developerPrompt,
      temperature: 0,
      topK: 1,
    );
    try {
      await chat.addQueryChunk(Message(text: '$contextLine\n$userText', isUser: true));
      return callsFromResponse(await chat.generateChatResponse());
    } finally {
      await chat.close();
    }
  }

  Future<InferenceModel> _load() {
    if (_model case final m?) return Future.value(m);
    return _loading ??= () async {
      try {
        await FlutterEdgeAi.initialize(inferenceEngines: [const LiteRtLmEngine()]);
        await FlutterEdgeAi.installModel(
          modelType: ModelType.functionGemma,
          fileType: ModelFileType.litertlm,
        ).fromFile(modelPath).install();
        return _model = await FlutterEdgeAi.getActiveModel(maxTokens: maxTokens, preferredBackend: preferredBackend);
      } catch (e) {
        _failed = true;
        throw LlmLoadException('$e');
      } finally {
        _loading = null;
      }
    }();
  }

  /// Model yüklendiyse gerçekte kullanılan hızlandırıcı.
  PreferredBackend? get activeBackend => _model?.activeBackend;

  @override
  Future<void> close() async {
    await _model?.close();
    _model = null;
  }
}

/// `contracts/tools.json` → flutter_edge_ai araç bildirimleri. Python'daki `tool_declarations()` ile aynı dönüşüm:
/// tipi yazılmamış enum parametrelerine `"type": "string"` eklenir, `required` yoksa boş liste olur, `returns` atılır.
List<Tool> toolsFromContract(String toolsJson) {
  final list = ((jsonDecode(toolsJson) as Map)['tools'] as List).cast<Map<String, Object?>>();
  return [
    for (final t in list)
      Tool(
        name: t['name']! as String,
        description: t['description']! as String,
        parameters: _withTypes((jsonDecode(jsonEncode(t['parameters'])) as Map).cast<String, dynamic>()),
      ),
  ];
}

Map<String, dynamic> _withTypes(Map<String, dynamic> params) {
  for (final p in ((params['properties'] as Map?) ?? const {}).values) {
    if (p is Map && p.containsKey('enum') && !p.containsKey('type')) p['type'] = 'string';
  }
  params.putIfAbsent('required', () => <String>[]);
  return params;
}

/// Modelin cevabı → ham araç çağrıları. Metin (ya da düşünce) cevabı "araç yok" demektir; ajan durum makinesine düşer.
List<RawToolCall> callsFromResponse(ModelResponse r) => switch (r) {
  FunctionCallResponse(:final name, :final args) => [(name: name, arguments: _plain(args))],
  ParallelFunctionCallResponse(:final calls) => [for (final c in calls) (name: c.name, arguments: _plain(c.args))],
  _ => const [],
};

Map<String, Object?> _plain(Map<String, dynamic> args) => Map<String, Object?>.from(args);
