import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import '../../benchmark/llm_cases.g.dart';

/// Cihazdaki dil modeli denemesi (`benchmark/llm_bench.dart`) test setini koda gömülü taşır (telefonda depo yok).
/// Gömülü kopya `data/m5_agent/dialogs_test.jsonl` ile aynı kalmalı.
void main() {
  test('gömülü test seti data/m5_agent/dialogs_test.jsonl ile aynı', () {
    final source = File('../data/m5_agent/dialogs_test.jsonl').readAsStringSync();
    if (Platform.environment['UPDATE_LLM_CASES'] == '1') {
      final f = File('benchmark/llm_cases.g.dart');
      final head = f.readAsStringSync().split("r'''").first;
      f.writeAsStringSync("${head}r'''$source''';\n");
      return;
    }
    expect(dialogsTestJsonl, source, reason: 'yeniden üret: UPDATE_LLM_CASES=1 flutter test $_self');
  });
}

const _self = 'test/m5_agent/llm_bench_cases_test.dart';
