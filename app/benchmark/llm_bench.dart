// #34 — Dil modelinin (FunctionGemma 270M, .litertlm) cihazda denenmesi: yükleme süresi, çağrı gecikmesi, bellek,
// durum makinesine düşme oranı ve test setinde doğruluk.
//
// Önkoşul: assets/models/manifest.json'da `m5_functiongemma` kaydı (#28). Telefonu bağla, app/ klasöründe:
//   flutter run --profile -t benchmark/llm_bench.dart -d <cihaz>
// Hızlandırıcı seçimi: --dart-define=LLM_BACKEND=gpu (ya da cpu, npu; verilmezse kütüphanenin varsayılanı).
// "Çalıştır"a bas. Test seti (data/m5_agent/dialogs_test.jsonl, 72 örnek) uygulamadaki yoldan geçer: AgentContext →
// LlmAgent → EdgeAiBackend. Sonuç ekranda ve konsolda; "Kopyala" ile panoya alınır.
//   - Özet → docs/rapor/09-degerlendirme.md (dil modeli bölümü).
//   - `PRED` satırları → pred_device.jsonl; Python'daki metrikle karşılaştırma:
//       python -m kalori.m5_agent.evaluate data/m5_agent/dialogs_test.jsonl pred_device.jsonl
// Pil: çalıştırmadan önce ve sonra pil yüzdesini not et (Android'de `adb shell dumpsys battery`).
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart' show PreferredBackend;
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m5_agent/edge_ai_backend.dart';
import 'package:kalori_ajan/m5_agent/llm_agent.dart';
import 'package:kalori_ajan/m7_app/models/model_downloader.dart';
import 'package:kalori_ajan/m7_app/models/model_manifest.dart';
import 'package:material_ui/material_ui.dart';

import 'llm_cases.g.dart';

/// Uygulamadaki LlmAgent zaman aşımı; bunu aşan çağrılar uygulamada düşer.
const _appTimeout = Duration(seconds: 10); // LlmAgent varsayılanı

void main() => runApp(const MaterialApp(home: LlmBenchPage()));

class LlmBenchPage extends StatefulWidget {
  const LlmBenchPage({super.key});

  @override
  State<LlmBenchPage> createState() => _LlmBenchPageState();
}

class _LlmBenchPageState extends State<LlmBenchPage> {
  bool _busy = false;
  final _log = StringBuffer();

  void _say(String s) {
    // ignore: avoid_print
    print(s);
    setState(() => _log.writeln(s));
  }

  Future<void> _run() async {
    setState(() {
      _busy = true;
      _log.clear();
    });
    try {
      await _bench();
    } on Object catch (e, st) {
      _say('HATA: $e\n$st');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _bench() async {
    _say('# #34 dil modeli denemesi');
    _say(
      'cihaz: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}, ${Platform.numberOfProcessors} çekirdek',
    );
    _say('RSS başlangıç: ${_mb(ProcessInfo.currentRss)}');

    final manifest = await ModelManifest.load(rootBundle);
    final spec = manifest.models.where((m) => m.id == ModelIds.llm).firstOrNull;
    if (spec == null) throw StateError('manifest.json\'da ${ModelIds.llm} yok (#28)');
    final dl = ModelDownloader(await modelsDirectory());
    if (!await dl.isReady(spec)) {
      _say('indiriliyor: ${spec.file} (${_mb(spec.bytes)})…');
      await dl.download(spec);
    }
    final toolsJson = await rootBundle.loadString('assets/contracts/tools.json');
    const wanted = String.fromEnvironment('LLM_BACKEND');
    final preferred = PreferredBackend.values.where((b) => b.name == wanted).firstOrNull;
    final backend = _Recording(
      EdgeAiBackend(modelPath: dl.fileFor(spec).path, toolsJson: toolsJson, preferredBackend: preferred),
    );
    // Doğruluk için uzun zaman aşımı; uygulamadaki 10 sn'yi aşanlar ayrıca sayılır.
    final agent = LlmAgent(backend, ToolSchemas.parse(toolsJson), timeout: const Duration(minutes: 2));

    final cases = [
      for (final l in const LineSplitter().convert(dialogsTestJsonl))
        if (l.trim().isNotEmpty) jsonDecode(l) as Map<String, Object?>,
    ];

    // İlk çağrı modeli yükler: yükleme + ilk cevap ayrı ölçülür, ortalamaya girmez.
    final first = Stopwatch()..start();
    await agent.interpret(AgentContext.fromJson((cases.first['context']! as Map).cast()), 'evet');
    _say('yükleme + ilk çağrı: ${first.elapsedMilliseconds} ms, RSS ${_mb(ProcessInfo.currentRss)}');
    _say('hızlandırıcı: istenen ${preferred?.name ?? 'varsayılan'}, kullanılan ${backend.inner.activeBackend?.name}');
    agent.stats.calls = 0;
    agent.stats.fallbacks.clear();

    final ms = <int>[];
    final preds = <String>[];
    var nameOk = 0, overApp = 0;
    for (final c in cases) {
      final ctx = AgentContext.fromJson((c['context']! as Map).cast());
      final sw = Stopwatch()..start();
      final outcome = await agent.interpret(ctx, c['user_text']! as String);
      ms.add(sw.elapsedMilliseconds);
      if (sw.elapsed > _appTimeout) overApp++;
      final raw = backend.last;
      final gold = [for (final g in (c['calls']! as List).cast<Map<String, Object?>>()) g['name']];
      if (raw != null && [for (final r in raw) r.name].join(',') == gold.join(',')) nameOk++;
      preds.add(
        jsonEncode(
          raw == null
              ? {'id': c['id'], 'output': ''}
              : {
                  'id': c['id'],
                  'calls': [
                    for (final r in raw) {'name': r.name, 'arguments': r.arguments},
                  ],
                },
        ),
      );
      if (outcome is LlmFallback && outcome.reason != FallbackReason.noCall) {
        _say('${c['id']} düştü: $outcome');
      }
    }

    ms.sort();
    int q(double p) => ms[((ms.length - 1) * p).round()];
    final n = cases.length;
    final s = agent.stats;
    _say('');
    _say('| ölçüm | değer |');
    _say('|---|---|');
    _say('| örnek | $n |');
    _say('| gecikme medyan / p90 / en kötü | ${q(.5)} / ${q(.9)} / ${ms.last} ms |');
    _say('| 10 sn\'yi aşan (uygulamada düşer) | $overApp (${_pct(overApp, n)}) |');
    _say('| araç adları doğru (name_acc) | ${_pct(nameOk, n)} |');
    _say('| durum makinesine düşme (çağrı yok dahil) | ${_pct(s.fallbackCount, s.calls)} |');
    for (final MapEntry(:key, :value) in s.fallbacks.entries) {
      _say('|   ${key.name} | $value |');
    }
    _say('| RSS son / en yüksek | ${_mb(ProcessInfo.currentRss)} / ${_mb(ProcessInfo.maxRss)} |');
    _say('');
    for (final p in preds) {
      _say('PRED $p');
    }
    await backend.inner.close();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Dil modeli denemesi (#34)')),
    body: Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(12),
          child: Row(
            children: [
              FilledButton(onPressed: _busy ? null : _run, child: Text(_busy ? 'Çalışıyor…' : 'Çalıştır')),
              const SizedBox(width: 12),
              OutlinedButton(
                onPressed: _log.isEmpty ? null : () => Clipboard.setData(ClipboardData(text: _log.toString())),
                child: const Text('Kopyala'),
              ),
            ],
          ),
        ),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(12),
            child: SelectableText(_log.toString(), style: const TextStyle(fontFamily: 'monospace', fontSize: 12)),
          ),
        ),
      ],
    ),
  );
}

/// Backend'in son ham çıktısını saklar (doğrulamadan önce): Python metriği ham çağrıları kendi denetler.
class _Recording implements LlmBackend {
  final EdgeAiBackend inner;
  List<RawToolCall>? last;
  _Recording(this.inner);

  @override
  bool get isReady => inner.isReady;

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) async {
    last = null;
    return last = await inner.generate(contextLine, userText);
  }

  @override
  Future<void> close() => inner.close();
}

String _mb(int bytes) => '${(bytes / (1 << 20)).toStringAsFixed(0)} MB';
String _pct(int k, int n) => n == 0 ? '-' : '${(100 * k / n).toStringAsFixed(1)}%';
