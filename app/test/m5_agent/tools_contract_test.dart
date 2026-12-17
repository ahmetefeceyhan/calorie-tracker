import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';

/// `contracts/tools.json` ↔ Dart araç tanımları. Biri değişirse burası kırılır.
void main() {
  // `flutter test` app/ içinden çalışır → contracts/ bir üst klasörde.
  final tools = ((jsonDecode(File('../contracts/tools.json').readAsStringSync()) as Map)['tools'] as List)
      .cast<Map<String, dynamic>>();
  Map<String, dynamic> tool(String name) => tools.firstWhere((t) => t['name'] == name);
  Map<String, dynamic> params(String name) => tool(name)['parameters'] as Map<String, dynamic>;
  List<Object?> enumOf(String toolName, String param) =>
      ((params(toolName)['properties'] as Map)[param] as Map)['enum'] as List<Object?>;

  test('araç adları birebir aynı', () {
    expect(AgentTool.values.map((t) => t.wire).toSet(), tools.map((t) => t['name']).toSet());
  });

  for (final t in AgentTool.values) {
    test('${t.wire}: zorunlu parametreler aynı', () {
      expect(t.requiredParams.toSet(), ((params(t.wire)['required'] as List?) ?? const []).toSet());
    });
  }

  test('ask_user.kind ve slider_width değerleri aynı', () {
    expect(AskKind.values.map((k) => k.wire), enumOf('ask_user', 'kind'));
    expect(SliderWidth.values.map((w) => w.wire), enumOf('ask_user', 'slider_width'));
  });
}
