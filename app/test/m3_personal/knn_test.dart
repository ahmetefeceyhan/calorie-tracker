import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m3_personal/knn.dart';

const e1 = [1.0, 0.0], e2 = [0.0, 1.0];

void _addAll(KnnMemory m, int c, List<double> grams) {
  for (final g in grams) {
    m.add(c, e1, null, g);
  }
}

void main() {
  test('alan biliniyorsa komşunun gramı düzeltilir; biri bilinmiyorsa olduğu gibi kullanılır', () {
    final m = KnnMemory(minRecords: 1)..add(0, e1, -1.0, 100.0);
    final (logG, n) = m.query(0, e1, -0.5)!;
    expect(n, 1);
    expect(math.exp(logG), closeTo(100 * math.exp(0.5), 1e-9));
    final none = KnnMemory(minRecords: 1)..add(0, e1, null, 100.0);
    expect(math.exp(none.query(0, e1, -1.0)!.$1), closeTo(100.0, 1e-9));
    expect(math.exp(m.query(0, e1, null)!.$1), closeTo(100.0, 1e-9));
  });

  test('alan düzeltmesi sınırlıdır (sahte tabak tespiti tahmini patlatmaz) ama mesafe ham farktan hesaplanır', () {
    final m = KnnMemory(k: 1, minRecords: 1)..add(0, e1, -11.0, 100.0);
    expect(math.exp(m.query(0, e1, -1.0)!.$1), closeTo(100 * math.exp(maxAreaShift), 1e-9));
    expect(math.exp(m.query(0, e1, -20.0)!.$1), closeTo(100 * math.exp(-maxAreaShift), 1e-9));
    final far = KnnMemory(k: 1, minRecords: 1)
      ..add(0, e1, -8.0, 100.0)
      ..add(0, e1, -1.2, 300.0);
    expect(math.exp(far.query(0, e1, -1.0)!.$1), closeTo(300 * math.exp(0.2), 1e-9));
  });

  test('tabaksız komşu, aynı yakınlıktaki alanı eşleşen komşuyu yenemez', () {
    final m = KnnMemory(k: 1, minRecords: 1)
      ..add(0, e1, null, 300.0)
      ..add(0, e1, -1.0, 100.0);
    expect(math.exp(m.query(0, e1, -1.0)!.$1), closeTo(100.0, 1e-9));
  });

  test('sınıf başına yalnız en son maxPerClass kayıt tutulur; başka sınıf sızmaz', () {
    final m = KnnMemory(k: 1, maxPerClass: 3, minRecords: 1);
    for (final g in [100.0, 110.0, 120.0, 130.0]) {
      m.add(0, e1, null, g);
    }
    expect(m.count(0), 3);
    expect(math.exp(m.query(0, e1, null)!.$1), closeTo(110.0, 1e-9)); // eşitlikte en eski kalan
    expect(m.query(1, e1, null), isNull);
  });

  test('toJson → fromJson aynı sorguları verir; bozuk durum null döner (atmaz)', () {
    final m = KnnMemory(k: 2, minRecords: 1)
      ..add(0, const [0.6, 0.8], -1.0, 150.0)
      ..add(0, e2, null, 90.0)
      ..add(1, e1, -0.5, 300.0);
    final back = KnnMemory.fromJson(jsonDecode(jsonEncode(m.toJson())) as Map<String, Object?>, k: 2, minRecords: 1)!;
    expect(back.toJson(), m.toJson()); // bit düzeyinde aynı: canlı ve geri yüklenen bellek ayrışmaz
    expect(back.query(0, const [0.8, 0.6], -0.9), m.query(0, const [0.8, 0.6], -0.9));
    expect(back.query(2, e1, null), isNull);
    final bads = <Map<String, Object?>>[
      {
        'items': [
          [0, e1, null, double.nan],
        ],
      },
      {
        'items': [
          [
            0,
            [0.0, 0.0],
            null,
            1.0,
          ],
        ],
      },
      {
        'items': [
          [
            0,
            [1.0],
            null,
            1.0,
            5,
          ],
        ],
      },
      {
        'items': [
          [0, e1, null, 1.0],
          [
            0,
            [1.0, 0.0, 0.0],
            null,
            1.0,
          ],
        ],
      },
      {
        'items': [
          [-1, e1, null, 1.0],
        ],
      },
      {'items': 'x'},
      <String, Object?>{},
    ];
    for (final b in bads) {
      expect(KnnMemory.fromJson(b), isNull, reason: '$b');
    }
  });

  test('add: geçersiz embedding ya da gram durumu bozmadan reddedilir', () {
    final m = KnnMemory(minRecords: 1);
    expect(() => m.add(0, const [0.0, 0.0], null, 100.0), throwsArgumentError);
    expect(() => m.add(0, const [double.nan, 1.0], null, 100.0), throwsArgumentError);
    expect(() => m.add(0, e1, null, 0.0), throwsArgumentError);
    expect(m.count(0), 0);
  });

  test('sorguda embedding boyutu uyuşmuyorsa ya da geçersizse komşu yok sayılır', () {
    final m = KnnMemory(minRecords: 1)..add(0, e1, null, 100.0);
    expect(m.query(0, const [1.0, 0.0, 0.0], null), isNull);
    expect(m.query(0, const [0.0, 0.0], null), isNull);
  });

  test('birleşim: ters-varyans ağırlığı Python combine ile aynı', () {
    // post_log_std=0.3 (var .09), n=2 → v_knn = .06/2 + .02 = .05 → w = (1/.09)/((1/.09)+(1/.05))
    final w = (1 / 0.09) / (1 / 0.09 + 1 / 0.05);
    expect(combine(5.0, 0.3, 6.0, 2), closeTo(w * 5.0 + (1 - w) * 6.0, 1e-12));
  });

  test('embedding yuvarlanır (durum küçük kalsın): 5 ondalık, Python ile aynı kural', () {
    final m = KnnMemory(minRecords: 1)..add(0, const [1.0, 2.0, 3.0], null, 100.0);
    final row = ((m.toJson()['items']! as List).first as List)[1] as List;
    for (final v in row) {
      expect(((v as double) * 1e5).roundToDouble(), closeTo(v * 1e5, 1e-6));
    }
    expect(row.first, closeTo(1 / math.sqrt(14), 1e-5));
  });

  test('eşit mesafede komşular ekleme sırasıyla seçilir (k=3, 4 eşit kayıt)', () {
    final m = KnnMemory(k: 3);
    _addAll(m, 0, [100.0, 110.0, 120.0, 130.0]);
    final (logG, n) = m.query(0, e1, null)!;
    expect(n, 3);
    expect(math.exp(logG), closeTo(math.exp((math.log(100) + math.log(110) + math.log(120)) / 3), 1e-9));
  });

  test('k kayıt sayısından büyükse hepsi kullanılır', () {
    final m = KnnMemory(k: 5, minRecords: 1);
    _addAll(m, 0, [100.0, 200.0]);
    expect(m.query(0, e1, null)!.$2, 2);
  });

  test('boyutları karışık embedding ve sonlu olmayan alan reddedilir, bellek değişmez', () {
    final m = KnnMemory(minRecords: 1)..add(0, e1, null, 100.0);
    expect(() => m.add(1, const [1.0, 0.0, 0.0], null, 100.0), throwsArgumentError);
    expect(() => m.add(0, e1, double.nan, 100.0), throwsArgumentError);
    expect(() => m.add(0, e1, double.infinity, 100.0), throwsArgumentError);
    expect(m.count(0), 1);
    expect(m.count(1), 0);
  });

  test('taban altı (underflow) embedding add\'de reddedilir; validate aynı kararı verir', () {
    final tiny = List<double>.filled(2, 1e-200);
    expect(() => KnnMemory(minRecords: 1).add(0, tiny, null, 100.0), throwsArgumentError);
    expect(() => KnnMemory.validate(tiny, null, 100.0), throwsArgumentError);
    expect(() => KnnMemory.validate(e1, -1.0, 100.0), returnsNormally);
  });

  test('fromJson tip hatalarında null döner (sınıf double, embedding liste değil, gram string)', () {
    for (final row in <List<Object?>>[
      [1.5, e1, null, 1.0],
      [0, 'x', null, 1.0],
      [0, e1, null, 'a'],
      [0, e1, 'a', 1.0],
    ]) {
      expect(
        KnnMemory.fromJson({
          'items': [row],
        }),
        isNull,
        reason: '$row',
      );
    }
  });

  test('k >= 1 olmalı', () {
    expect(() => KnnMemory(k: 0, minRecords: 1), throwsArgumentError);
  });

  test('sınıfta 3\'ten az kayıt varsa komşu tahmini yok (G-011); 3 olunca var', () {
    final m = KnnMemory();
    _addAll(m, 0, [100.0, 110.0]);
    expect(m.query(0, e1, null), isNull);
    m.add(0, e1, null, 120.0);
    expect(m.query(0, e1, null)!.$2, 3);
  });

  test('eşik: bellekteki kayıt sayısına bakar, k\'ya değil (minRecords ayarlanabilir)', () {
    final m = KnnMemory(k: 1);
    _addAll(m, 0, [100.0, 110.0]);
    expect(m.query(0, e1, null), isNull);
    final low = KnnMemory(k: 1, minRecords: 1)..add(0, e1, null, 100.0);
    expect(low.query(0, e1, null), isNotNull);
  });

  test('minRecords 1..maxPerClass dışında kurucu reddeder', () {
    expect(() => KnnMemory(minRecords: 0), throwsArgumentError);
    expect(() => KnnMemory(minRecords: 21), throwsArgumentError);
  });

  test('geri yüklenen 2 kayıtlı bellek eşiği bekler; 3. kayıttan sonra komşu verir', () {
    final m = KnnMemory(minRecords: 1);
    _addAll(m, 0, [100.0, 110.0]);
    final back = KnnMemory.fromJson(jsonDecode(jsonEncode(m.toJson())) as Map<String, Object?>)!;
    expect(back.query(0, e1, null), isNull);
    back.add(0, e1, null, 120.0);
    expect(back.query(0, e1, null), isNotNull);
  });
}
