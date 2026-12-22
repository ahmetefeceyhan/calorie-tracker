// M4 (Rol C): kural politikası ve LinTS. Python karşılığı: ml/src/kalori/m4_policy/bandit.py
import 'dart:math' as math;

import '../core/contracts.dart';
import '../core/ports.dart';

PolicyAction rulePolicy({
  required double top1Prob,
  required bool plateFound,
  required double posteriorLogStd,
  double autoAcceptConf = 0.85,
  double quickLogLogStd = 0.10,
  double wideLogStd = 0.35,
}) {
  if (top1Prob < autoAcceptConf) return PolicyAction.showTopk;
  if (!plateFound) return PolicyAction.sliderWide;
  if (posteriorLogStd < quickLogLogStd) return PolicyAction.quickLog;
  return posteriorLogStd > wideLogStd ? PolicyAction.sliderWide : PolicyAction.sliderNarrow;
}

/// Bandit hazır olana kadar kullanılan politika. Öğrenmez: [reward] boştur.
class RulePolicy implements QuestionPolicy {
  const RulePolicy();

  @override
  PolicyAction decide(PolicyContext ctx) =>
      rulePolicy(top1Prob: ctx.top1Prob, plateFound: ctx.plateFound, posteriorLogStd: ctx.posteriorLogStd);

  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) {}

  @override
  Map<String, Object?> toJson() => const {'type': 'rules', 'version': 1};

  @override
  void restore(Map<String, Object?> state) {} // öğrenmez, durumu yok
}

const _dim = 6;

List<double> _contextVector(PolicyContext c) => [
  1.0,
  c.top1Prob,
  c.margin12,
  c.plateFound ? 1.0 : 0.0,
  c.posteriorLogStd,
  c.pastCorrections,
];

/// Gauss–Jordan (kısmi pivotlu) ile tersi; tekilse null.
List<List<double>>? _inverse(List<List<double>> m) {
  final n = m.length;
  final a = [
    for (var i = 0; i < n; i++) [...m[i], for (var j = 0; j < n; j++) i == j ? 1.0 : 0.0],
  ];
  for (var c = 0; c < n; c++) {
    var p = c;
    for (var r = c + 1; r < n; r++) {
      if (a[r][c].abs() > a[p][c].abs()) p = r;
    }
    if (a[p][c].abs() < 1e-12) return null;
    final t = a[c];
    a[c] = a[p];
    a[p] = t;
    final d = a[c][c];
    for (var j = 0; j < 2 * n; j++) {
      a[c][j] /= d;
    }
    for (var r = 0; r < n; r++) {
      if (r == c) continue;
      final f = a[r][c];
      if (f == 0) continue;
      for (var j = 0; j < 2 * n; j++) {
        a[r][j] -= f * a[c][j];
      }
    }
  }
  return [for (final row in a) row.sublist(n)];
}

/// Alt üçgen Cholesky; pozitif tanımlı değilse null.
List<List<double>>? _cholesky(List<List<double>> m) {
  final n = m.length;
  final l = [for (var i = 0; i < n; i++) List<double>.filled(n, 0)];
  for (var i = 0; i < n; i++) {
    for (var j = 0; j <= i; j++) {
      var sum = m[i][j];
      for (var k = 0; k < j; k++) {
        sum -= l[i][k] * l[j][k];
      }
      if (i == j) {
        if (sum <= 0) return null;
        l[i][j] = math.sqrt(sum);
      } else {
        l[i][j] = sum / l[j][j];
      }
    }
  }
  return l;
}

/// Lineer Thompson sampling (her eylem için ayrı ridge regresyonu). İlk [warmup] öğün kural politikası.
///
/// θ ~ N(B⁻¹f, v²B⁻¹) → θ = B⁻¹f + v·chol(B⁻¹)·z. [normal] standart normal kaynağıdır (golden testte sabit z
/// verilir; varsayılan: [seed] ile Box–Muller). Her `decide` eylem başına 6 normal tüketir, eylem sırası
/// `PolicyAction.values`. Python: `LinTS.sample_theta`.
class LinTSPolicy implements QuestionPolicy {
  LinTSPolicy({
    this.v = 0.5,
    this.warmup = 10,
    this.lam = 1.0,
    this.autoAcceptConf = 0.85,
    this.quickLogLogStd = 0.10,
    this.wideLogStd = 0.35,
    int? seed,
    double Function()? normal,
  }) : _rng = math.Random(seed) {
    if (!(lam > 0) || !lam.isFinite) throw ArgumentError('lam > 0 olmalı: $lam');
    _normal = normal ?? _boxMuller;
    _reset();
  }

  static const _type = 'm4_bandit';
  static const _version = 1;

  final double v;
  final int warmup;
  final double autoAcceptConf, quickLogLogStd, wideLogStd;
  final double lam;
  final math.Random _rng;
  late final double Function() _normal;

  late Map<PolicyAction, List<List<double>>> _b;
  late Map<PolicyAction, List<double>> _f;
  int _t = 0;

  /// Son `decide` kararının kaynağı (ısınma: rules).
  PolicySource lastSource = PolicySource.rules;

  /// Şimdiye kadarki ödüllü güncelleme sayısı.
  int get updates => _t;

  double _boxMuller() {
    final u1 = 1.0 - _rng.nextDouble(); // (0, 1]
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * _rng.nextDouble());
  }

  void _reset() {
    _t = 0;
    _b = {
      for (final a in PolicyAction.values)
        a: [
          for (var i = 0; i < _dim; i++) [for (var j = 0; j < _dim; j++) i == j ? lam : 0.0],
        ],
    };
    _f = {for (final a in PolicyAction.values) a: List<double>.filled(_dim, 0)};
  }

  /// θ örneği; B sayısal olarak bozulduysa (tekil/pozitif tanımsız) ya da z sonlu değilse null → `decide` kurala düşer.
  List<double>? _sampleTheta(PolicyAction a) {
    final inv = _inverse(_b[a]!);
    if (inv == null) return null;
    final sym = [
      for (var i = 0; i < _dim; i++) [for (var j = 0; j < _dim; j++) (inv[i][j] + inv[j][i]) / 2],
    ];
    final l = _cholesky(sym);
    if (l == null) return null;
    final z = [for (var i = 0; i < _dim; i++) _normal()];
    if (z.any((e) => !e.isFinite)) return null;
    return [
      for (var i = 0; i < _dim; i++) _dot(sym[i], _f[a]!) + v * _dot(l[i].sublist(0, i + 1), z.sublist(0, i + 1)),
    ];
  }

  static double _dot(List<double> a, List<double> b) {
    var s = 0.0;
    for (var i = 0; i < a.length; i++) {
      s += a[i] * b[i];
    }
    return s;
  }

  PolicyAction _rules(PolicyContext ctx) {
    lastSource = PolicySource.rules;
    return rulePolicy(
      top1Prob: ctx.top1Prob,
      plateFound: ctx.plateFound,
      posteriorLogStd: ctx.posteriorLogStd,
      autoAcceptConf: autoAcceptConf,
      quickLogLogStd: quickLogLogStd,
      wideLogStd: wideLogStd,
    );
  }

  /// Öğrenmez (B/f/sayaç değişmez); yan etkisi yalnız `lastSource` ve rastgelelik tüketimi. Isınmada, bağlam sonlu
  /// değilse ya da B sayısal olarak bozulmuşsa kural politikasına düşer (soru akışı asla durmaz).
  @override
  PolicyAction decide(PolicyContext ctx) {
    final x = _contextVector(ctx);
    if (_t < warmup || x.any((e) => !e.isFinite)) return _rules(ctx);
    PolicyAction? best;
    var bestVal = double.negativeInfinity;
    for (final a in PolicyAction.values) {
      final theta = _sampleTheta(a);
      if (theta == null) return _rules(ctx);
      final val = _dot(x, theta);
      if (val > bestVal) {
        best = a;
        bestVal = val;
      }
    }
    if (best == null) return _rules(ctx);
    lastSource = PolicySource.bandit;
    return best;
  }

  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) {
    final x = _contextVector(ctx);
    if (!r.isFinite || x.any((e) => !e.isFinite)) {
      throw ArgumentError('ödül ve bağlam sonlu olmalı: r=$r, x=$x');
    }
    final b = _b[action]!, f = _f[action]!;
    for (var i = 0; i < _dim; i++) {
      for (var j = 0; j < _dim; j++) {
        b[i][j] += x[i] * x[j];
      }
      f[i] += r * x[i];
    }
    _t++;
  }

  @override
  Map<String, Object?> toJson() => {
    'type': _type,
    'version': _version,
    'lam': lam,
    't': _t,
    'actions': {
      for (final a in PolicyAction.values)
        a.wire: {
          'B': [for (final row in _b[a]!) List<double>.of(row)],
          'f': List<double>.of(_f[a]!),
        },
    },
  };

  /// Geçersiz/uyumsuz durumda sıfırlar (atmaz): sürüm, tür, sayaç, boyut, sonluluk, B simetrik ve pozitif tanımlı.
  @override
  void restore(Map<String, Object?> state) {
    final parsed = _parse(state);
    if (parsed == null) {
      _reset();
      return;
    }
    _t = parsed.$1;
    _b = parsed.$2;
    _f = parsed.$3;
  }

  (int, Map<PolicyAction, List<List<double>>>, Map<PolicyAction, List<double>>)? _parse(Map<String, Object?> s) {
    try {
      if (s['type'] != _type || s['version'] != _version) return null;
      final tRaw = s['t'], lamRaw = s['lam'], actions = s['actions'];
      // JSON'da 3 ile 3.0 aynı sayıdır (web/JS): tam sayı değerli num kabul edilir.
      if (tRaw is! num || !tRaw.isFinite || tRaw != tRaw.truncate() || tRaw < 0) return null;
      if (lamRaw is! num || (lamRaw - lam).abs() > 1e-12 || actions is! Map) return null;
      final t = tRaw.toInt();
      final b = <PolicyAction, List<List<double>>>{};
      final f = <PolicyAction, List<double>>{};
      for (final a in PolicyAction.values) {
        final entry = actions[a.wire];
        if (entry is! Map) return null;
        final rows = entry['B'], fv = entry['f'];
        if (rows is! List || rows.length != _dim || fv is! List || fv.length != _dim) return null;
        final m = <List<double>>[];
        for (final r in rows) {
          if (r is! List || r.length != _dim) return null;
          m.add([for (final e in r) (e as num).toDouble()]);
        }
        final vec = [for (final e in fv) (e as num).toDouble()];
        if (m.any((r) => r.any((e) => !e.isFinite)) || vec.any((e) => !e.isFinite)) return null;
        for (var i = 0; i < _dim; i++) {
          for (var j = i + 1; j < _dim; j++) {
            if ((m[i][j] - m[j][i]).abs() > 1e-9 * (1 + m[i][j].abs())) return null;
          }
        }
        if (_cholesky(m) == null) return null;
        b[a] = m;
        f[a] = vec;
      }
      return (t, b, f);
    } on Object {
      // JSON'dan gelen beklenmeyen tip/biçim: durum sıfırlanır (restore sözleşmesi: atmaz)
      return null;
    }
  }
}
