import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m3_personal/bayes.dart';

List<double> _vec(Object? v) => (v! as List).cast<num>().map((e) => e.toDouble()).toList();

void main() {
  test('M3 Dart portu Python ile aynı sonucu verir', () {
    // `flutter test` app/ içinden çalışır → contracts/ bir üst klasörde.
    final g =
        jsonDecode(File('../contracts/examples/m3_update_golden.json').readAsStringSync()) as Map<String, dynamic>;
    final prior = g['prior'] as Map<String, dynamic>;
    final noiseVar = (g['noise_var'] as num).toDouble();

    final m = BayesLinear(_vec(prior['mean']), _vec(prior['cov_diag']));
    for (final o in (g['observations'] as List).cast<Map<String, dynamic>>()) {
      m.update(_vec(o['x']), (o['log_g'] as num).toDouble(), noiseVar);
    }

    final exp = _vec((g['expected'] as Map<String, dynamic>)['mean']);
    for (var i = 0; i < exp.length; i++) {
      expect(m.mean[i], closeTo(exp[i], 1e-9));
    }
  });
}
