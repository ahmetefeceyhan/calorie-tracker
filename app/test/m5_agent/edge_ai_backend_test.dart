import 'dart:io';

import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m5_agent/edge_ai_backend.dart';

/// Cihazdaki dil modeli adaptörünün saf kısımları: araç bildirimleri ve cevap → çağrı dönüşümü.
/// Modelin kendisi testte yüklenmez (yerel kütüphane gerektirir); cihazda denenir (#34).
void main() {
  final toolsJson = File('../contracts/tools.json').readAsStringSync();

  test('tools.json → araç bildirimleri: eğitimdeki tool_declarations() ile aynı dönüşüm', () {
    final tools = {for (final t in toolsFromContract(toolsJson)) t.name: t};
    expect(tools.keys, hasLength(8));
    final ask = (tools['ask_user']!.parameters['properties'] as Map).cast<String, Map<String, dynamic>>();
    expect(ask['kind'], {
      'enum': ['plate_size', 'slider', 'confirm', 'free_text'],
      'type': 'string',
    });
    expect(ask['slider_width']!['type'], 'string');
    expect(tools['lookup_nutrition']!.parameters['required'], isEmpty);
    expect(tools['estimate_grams']!.parameters['required'], ['photo_id', 'class_id']);
    expect(tools['log_meal']!.parameters.containsKey('returns'), isFalse);
  });

  test('tek ve paralel çağrı ham çağrılara çevrilir; metin cevabı "araç yok" demek', () {
    final one = callsFromResponse(const FunctionCallResponse(name: 'show_topk', args: {'k': 3}));
    expect(one.single.name, 'show_topk');
    expect(one.single.arguments, {'k': 3});
    final both = callsFromResponse(
      const ParallelFunctionCallResponse(
        calls: [
          FunctionCallResponse(name: 'lookup_nutrition', args: {'name': 'cacık'}),
          FunctionCallResponse(name: 'log_meal', args: {'grams': 200}),
        ],
      ),
    );
    expect(both.map((c) => c.name), ['lookup_nutrition', 'log_meal']);
    expect(callsFromResponse(const TextResponse('Bu mesaj için bir işlem yapmam gerekmiyor.')), isEmpty);
  });

  test('sistem mesajı eğitimdeki DEVELOPER_PROMPT ile aynı', () {
    final py = File('../ml/src/kalori/m5_agent/finetune_functiongemma.py').readAsStringSync();
    expect(py, contains('DEVELOPER_PROMPT = "${EdgeAiBackend.developerPrompt}"'));
  });

  test('isReady: dosya inmiş ve ayarlardan açıksa; değilse ajan modeli hiç çağırmaz', () {
    final dir = Directory.systemTemp.createTempSync('edge_ai');
    addTearDown(() => dir.deleteSync(recursive: true));
    final path = '${dir.path}/m5.litertlm';
    var on = true;
    final backend = EdgeAiBackend(modelPath: path, toolsJson: toolsJson, enabled: () => on);
    expect(backend.isReady, isFalse, reason: 'dosya henüz inmedi');
    File(path).writeAsBytesSync([0]);
    expect(backend.isReady, isTrue);
    on = false;
    expect(backend.isReady, isFalse, reason: 'ayarlardan kapatıldı');
  });
}
