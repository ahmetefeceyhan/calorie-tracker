import 'dart:math' as math;

/// Python: ml/src/kalori/m3_personal/knn.py — `KnnMemory` ve `combine`'ın birebir portu.
///
/// Tabak bulunamayan öğünde alan oranı yoktur. Sorguda alan varken komşuda yoksa komşu, alanı bu kadar (log) farklıymış
/// gibi uzak sayılır: bilinmeyen alan, tutan alandan iyi görünmesin.
const missingAreaGap = 0.25;

/// Alan düzeltmesi bu kadar (log) ile sınırlı: sahte tabak tespitinde log alan oranı −11'e kadar iner ve düzeltmesiz
/// komşu tahmini onlarca kat patlar. exp(0.7) ≈ 2 kat. Mesafe cezası ham farktan hesaplanır.
const maxAreaShift = 0.7;

/// Sınıf başına bellek üst sınırı: 768 boyutlu satırlar durum JSON'unu şişirir (≈6 KB/satır; en kötü 25 sınıf x 20 ≈ 3 MB).
const defaultMaxPerClass = 20;

/// Normalize embedding bu kadar ondalığa yuvarlanır (durum küçülsün). Python: `EMB_DECIMALS`, `_round`.
const embDecimals = 5;

/// Sınıfta bellekte (sorgu için kullanılabilir) en az bu kadar kayıt yoksa k-NN devreye girmez (G-011).
/// Python: `MIN_RECORDS`.
const defaultMinRecords = 3;
final _scale = math.pow(10.0, embDecimals).toDouble();

class _Item {
  final List<double> emb; // normalize
  final double? logArea;
  final double logG;
  const _Item(this.emb, this.logArea, this.logG);
}

/// Deterministik yuvarlama (Python ile aynı): floor(v·10^d + 0.5) / 10^d.
double _round(double v) => (v * _scale + 0.5).floorToDouble() / _scale;

List<double>? _normalized(List<double> emb) {
  var s = 0.0;
  for (final v in emb) {
    s += v * v;
  }
  final norm = math.sqrt(s);
  if (emb.isEmpty || !norm.isFinite || norm <= 0) return null;
  return [for (final v in emb) v / norm];
}

/// Kullanıcının aynı sınıftaki geçmiş öğünleri: embedding (kosinüs) + log alan oranıyla eşleşir.
class KnnMemory {
  final int k;
  final double wArea;
  final int maxItems;
  final int minRecords;
  final Map<int, List<_Item>> _items = {};

  KnnMemory({this.k = 3, this.wArea = 2.0, int maxPerClass = defaultMaxPerClass, this.minRecords = defaultMinRecords})
    : maxItems = maxPerClass,
      assert(maxPerClass >= 1) {
    if (k < 1) throw ArgumentError.value(k, 'k', '>= 1 olmalı');
    if (minRecords < 1 || minRecords > maxPerClass) {
      throw ArgumentError.value(minRecords, 'minRecords', '1 <= minRecords <= maxPerClass olmalı');
    }
  }

  /// Bellekteki embedding boyutu (boşsa null).
  int? get dim => _items.values.expand((m) => m).firstOrNull?.emb.length;

  /// Bellekteki sınıf kimlikleri.
  Iterable<int> get classes => _items.keys;

  int count(int c) => _items[c]?.length ?? 0;

  void clear() => _items.clear();

  /// `add`'in doğrulaması, durumu değiştirmeden: bozuk embedding (sonsuz/NaN/sıfır/taban altı), gram ya da alan →
  /// ArgumentError. `PersonalPortionModel.update` Bayes'i güncellemeden ÖNCE bunu çağırır (atomik güncelleme).
  static void validate(List<double> emb, double? logAreaRatio, double grams, {int? expectedDim}) {
    if (_normalized(emb) == null) throw ArgumentError('k-NN: embedding sonlu ve sıfırdan farklı olmalı');
    if (expectedDim != null && emb.length != expectedDim) {
      throw ArgumentError('k-NN: embedding boyutu $expectedDim olmalı, ${emb.length} geldi');
    }
    if (!(grams > 0 && grams.isFinite)) throw ArgumentError.value(grams, 'grams', 'pozitif ve sonlu olmalı');
    if (logAreaRatio != null && !logAreaRatio.isFinite) throw ArgumentError.value(logAreaRatio, 'logAreaRatio');
  }

  /// Geçersiz embedding/gram/alan ya da bellekle farklı boyut → ArgumentError (durum değişmez).
  void add(int c, List<double> emb, double? logAreaRatio, double grams) {
    validate(emb, logAreaRatio, grams, expectedDim: dim);
    _addNormalized(c, [for (final v in _normalized(emb)!) _round(v)], logAreaRatio, math.log(grams));
  }

  void _addNormalized(int c, List<double> e, double? area, double logG) {
    final mem = _items.putIfAbsent(c, () => []);
    mem.add(_Item(e, area, logG));
    if (mem.length > maxItems) mem.removeRange(0, mem.length - maxItems);
  }

  /// (log-gram tahmini, kullanılan komşu sayısı) ya da komşu yoksa null. Sorgu embedding'i geçersizse ya da boyutu
  /// bellektekilerden farklıysa komşu yok sayılır.
  (double, int)? query(int c, List<double> emb, double? logAreaRatio) {
    final mem = _items[c];
    final e = _normalized(emb);
    if (mem == null || mem.length < minRecords || e == null || mem.first.emb.length != e.length) return null;
    final known = logAreaRatio != null;
    final shift = List<double>.filled(mem.length, 0);
    final dist = List<double>.filled(mem.length, 0);
    for (var i = 0; i < mem.length; i++) {
      final m = mem[i];
      final raw = known && m.logArea != null ? logAreaRatio - m.logArea! : 0.0;
      shift[i] = raw.clamp(-maxAreaShift, maxAreaShift).toDouble();
      final gap = m.logArea != null ? raw.abs() : missingAreaGap;
      var dot = 0.0;
      for (var j = 0; j < e.length; j++) {
        dot += e[j] * m.emb[j];
      }
      dist[i] = 1 - dot + (known ? wArea * gap : 0.0);
    }
    // Eşitlikte ekleme sırası (Python: argsort kind="stable").
    final order = List<int>.generate(mem.length, (i) => i)
      ..sort((a, b) {
        final byDist = dist[a].compareTo(dist[b]);
        return byDist != 0 ? byDist : a.compareTo(b);
      });
    final idx = order.take(k).toList();
    var wSum = 0.0, acc = 0.0;
    for (final i in idx) {
      final w = 1.0 / (dist[i] + 1e-3);
      wSum += w;
      acc += w * (mem[i].logG + shift[i]);
    }
    return (acc / wSum, idx.length);
  }

  /// `[sınıf, embedding (normalize), log_alan | null, log_gram]` satırları.
  Map<String, Object?> toJson() => {
    'items': [
      for (final c in (_items.keys.toList()..sort()))
        for (final m in _items[c]!) [c, List<double>.of(m.emb), m.logArea, m.logG],
    ],
  };

  /// Geçersiz/bozuk durumda null (atmaz): boyut tutarsızlığı, sonsuz/NaN, sıfır embedding, negatif sınıf.
  static KnnMemory? fromJson(
    Map<String, Object?> state, {
    int k = 3,
    double wArea = 2.0,
    int maxPerClass = defaultMaxPerClass,
    int minRecords = defaultMinRecords,
  }) {
    try {
      final rows = state['items'];
      if (rows is! List) return null;
      final memory = KnnMemory(k: k, wArea: wArea, maxPerClass: maxPerClass, minRecords: minRecords);
      int? dim;
      for (final row in rows) {
        if (row is! List || row.length != 4) return null;
        final c = row[0];
        if (c is! int || c < 0) return null;
        final emb = [for (final v in row[1] as List) (v as num).toDouble()];
        dim ??= emb.length;
        // Kayıtlı vektör olduğu gibi yüklenir (yeniden normalize/yuvarlama yok): canlı ve geri yüklenen bellek aynı kalır.
        if (_normalized(emb) == null || emb.length != dim) return null;
        final e = emb;
        final area = row[2] == null ? null : (row[2] as num).toDouble();
        final logG = (row[3] as num).toDouble();
        if (!logG.isFinite || (area != null && !area.isFinite)) return null;
        memory._addNormalized(c, e, area, logG);
      }
      return memory;
    } on TypeError {
      return null; // beklenmeyen tip/biçim: bellek sıfırlanır
    }
  }
}

/// Posterior ile k-NN'i ters-varyans ağırlıklı birleştirir (log-gram). Python: `combine`.
double combine(double postLogMean, double postLogStd, double knnLog, int n, {double knnVarPer = 0.06}) {
  final vKnn = knnVarPer / math.max(n, 1) + 0.02;
  final w = (1 / (postLogStd * postLogStd)) / (1 / (postLogStd * postLogStd) + 1 / vKnn);
  return w * postLogMean + (1 - w) * knnLog;
}
