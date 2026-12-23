import 'dart:math' as math;

/// Python: ml/src/kalori/m3_personal/bayes.py — BayesLinear'ın birebir portu.
/// Golden test: test/m3_personal/bayes_golden_test.dart (contracts/examples/m3_update_golden.json).
class BayesLinear {
  final List<List<double>> lam; // Λ = Σ⁻¹
  final List<double> eta; // η = Λm

  BayesLinear(List<double> priorMean, List<double> priorCovDiag)
    : lam = List.generate(
        priorMean.length,
        (i) => List.generate(priorMean.length, (j) => i == j ? 1 / priorCovDiag[i] : 0.0),
      ),
      eta = List.generate(priorMean.length, (i) => priorMean[i] / priorCovDiag[i]);

  /// Kaydedilmiş durumdan (bilgi formu) kurar; boyutlar tutarsızsa [ArgumentError].
  BayesLinear.fromState(List<List<double>> lam, List<double> eta)
    : lam = [for (final row in lam) List<double>.of(row)],
      eta = List<double>.of(eta) {
    if (lam.length != eta.length || lam.any((r) => r.length != eta.length)) {
      throw ArgumentError('bilgi matrisi ${lam.length}x? ile η ${eta.length} uyuşmuyor');
    }
  }

  int get d => eta.length;

  void update(List<double> x, double y, double noiseVar) {
    for (var i = 0; i < d; i++) {
      for (var j = 0; j < d; j++) {
        lam[i][j] += x[i] * x[j] / noiseVar;
      }
      eta[i] += x[i] * y / noiseVar;
    }
  }

  List<List<double>> get cov => invert(lam);

  List<double> get mean {
    final c = cov;
    return List.generate(d, (i) => _dot(c[i], eta));
  }

  (double, double) predict(List<double> x) {
    final c = cov;
    final m = List.generate(d, (i) => _dot(c[i], eta));
    final cx = List.generate(d, (i) => _dot(c[i], x));
    return (_dot(x, m), _dot(x, cx));
  }

  static double _dot(List<double> a, List<double> b) {
    var s = 0.0;
    for (var i = 0; i < a.length; i++) {
      s += a[i] * b[i];
    }
    return s;
  }

  /// Gauss-Jordan (kısmi pivotlu). d ≤ ~30 için yeterli.
  static List<List<double>> invert(List<List<double>> a) {
    final n = a.length;
    final m = [
      for (var i = 0; i < n; i++) [...a[i], for (var j = 0; j < n; j++) i == j ? 1.0 : 0.0],
    ];
    for (var col = 0; col < n; col++) {
      var piv = col;
      for (var r = col + 1; r < n; r++) {
        if (m[r][col].abs() > m[piv][col].abs()) piv = r;
      }
      final tmp = m[col];
      m[col] = m[piv];
      m[piv] = tmp;
      final p = m[col][col];
      for (var j = 0; j < 2 * n; j++) {
        m[col][j] /= p;
      }
      for (var r = 0; r < n; r++) {
        if (r == col) continue;
        final f = m[r][col];
        if (f == 0) continue;
        for (var j = 0; j < 2 * n; j++) {
          m[r][j] -= f * m[col][j];
        }
      }
    }
    return [for (final row in m) row.sublist(n)];
  }
}

const z90 = 1.6448536269514722;
double expD(double x) => math.exp(x);
