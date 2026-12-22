import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m2_geometry/geometry.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

/// Dart portu, Python prototipiyle (ml/src/kalori/m2_geometry/features.py) aynı görüntüde aynı özellikleri vermeli.
/// Golden'ı üreten: ml/tests/make_m2_golden.py. Toleranslar golden dosyasında (GrabCut rastgele başlar).
void main() {
  const dir = '../contracts/examples';
  final golden = jsonDecode(File('$dir/m2_geometry_golden.json').readAsStringSync()) as Map<String, dynamic>;
  final tol = (golden['tolerance'] as Map<String, dynamic>).map((k, v) => MapEntry(k, (v as num).toDouble()));

  for (final c in (golden['cases'] as List).cast<Map<String, dynamic>>()) {
    final image = c['image'] as String;
    test('golden: $image', () {
      final exp = c['expected'] as Map<String, dynamic>;
      final mat = cv.imread('$dir/$image', flags: cv.IMREAD_COLOR);
      expect(mat.isEmpty, isFalse);
      final r = extractGeometry(mat);
      final f = r.features;
      // ignore: avoid_print
      print('$image: ${jsonEncode(f.toJson())} food_rel=${r.foodRelSize.toStringAsFixed(4)}');

      expect(f.plateFound, exp['plate_found']);
      expect(f.container.wire, exp['container']);
      expect(r.foodRelSize, closeTo(_d(exp['food_rel_size']), _d(exp['food_rel_size']) * tol['food_rel_size_rel']!));
      // #36: ayrı kaplar (sayı, sıra, merkez, tür, kırpma kutusu, alan oranı)
      final plates = extractPlates(mat, cands: r.candidates);
      final expPlates = (exp['plates'] as List).cast<Map<String, dynamic>>();
      expect(plates.length, expPlates.length, reason: 'kap sayısı');
      for (var i = 0; i < plates.length; i++) {
        final got = plates[i], want = expPlates[i], we = want['ellipse'] as Map<String, dynamic>;
        expect(got.plate.cx, closeTo(_d(we['cx']), tol['center_px']!));
        expect(got.plate.cy, closeTo(_d(we['cy']), tol['center_px']!));
        expect(got.container.wire, want['container']);
        expect(got.logAreaRatio, closeTo(_d(want['log_area_ratio']), tol['log_area_ratio']!));
        final wb = (want['box'] as List).cast<num>();
        final gb = [got.box.$1, got.box.$2, got.box.$3, got.box.$4];
        for (var k = 0; k < 4; k++) {
          expect((gb[k] - wb[k]).abs(), lessThanOrEqualTo(tol['box_px']!), reason: 'kutu $k');
        }
      }
      if (exp['plate_found'] != true) {
        expect(f.ellipse, isNull);
        expect(f.logAreaRatio, isNull);
        return;
      }
      final e = exp['ellipse'] as Map<String, dynamic>;
      expect(f.ellipse!.cx, closeTo(_d(e['cx']), tol['center_px']!));
      expect(f.ellipse!.cy, closeTo(_d(e['cy']), tol['center_px']!));
      expect(f.ellipse!.a, closeTo(_d(e['a']), _d(e['a']) * tol['axis_rel']!));
      expect(f.ellipse!.b, closeTo(_d(e['b']), _d(e['b']) * tol['axis_rel']!));
      expect(_angleDiff(f.ellipse!.angleDeg, _d(e['angle_deg'])), lessThan(tol['angle_deg']!));
      expect(f.tiltDeg, closeTo(_d(exp['tilt_deg']), tol['tilt_deg']!));
      expect(f.logAreaRatio, closeTo(_d(exp['log_area_ratio']), tol['log_area_ratio']!));
      expect(
        f.plateRelSize,
        closeTo(_d(exp['plate_rel_size']), _d(exp['plate_rel_size']) * tol['plate_rel_size_rel']!),
      );
    });
  }

  test('estimator dosyadan okur (isolate) ve sözleşme JSON\'u gidip gelir', () async {
    const est = OpenCvGeometryEstimator(diameterSource: DiameterSource.userSetting);
    final f = await est.measure('$dir/m2_scene_plate.png', plateDiameterCm: 24);
    expect(f.plateFound, isTrue);
    expect(f.plateDiameterCm, 24);
    expect(f.diameterSource, DiameterSource.userSetting);
    expect(f.latencyMs, isNotNull);
    final back = GeometryFeatures.fromJson(jsonDecode(jsonEncode(f.toJson())) as Map<String, dynamic>);
    expect(back.tiltDeg, f.tiltDeg);
  });

  test('tabak yoksa hata vermez', () {
    final gray = cv.Mat.fromScalar(240, 320, cv.MatType.CV_8UC3, cv.Scalar.all(90));
    final f = extractGeometry(gray).features;
    expect(f.plateFound, isFalse);
    expect(f.container, ContainerType.none);
  });

  test('elips maskesi: piksel sayısı ≈ πab, döndürmede de', () {
    for (final angle in [0.0, 30.0, 90.0]) {
      final e = PlateEllipse(160, 120, 80, 50, angle, 80, 50);
      final m = ellipseMask(240, 320, e);
      final n = m.fold<int>(0, (s, v) => s + v);
      expect(n, closeTo(math.pi * 80 * 50, math.pi * 80 * 50 * 0.01), reason: 'açı $angle');
    }
  });

  test('k-means deterministik ve iki rengi ayırır', () {
    const h = 20, w = 30;
    final f = Float64List(h * w * 3);
    for (var i = 0; i < h * w; i++) {
      final right = (i % w) >= w ~/ 2;
      f[i * 3] = right ? 90 : 20;
      f[i * 3 + 1] = right ? 160 : 120;
      f[i * 3 + 2] = 128;
    }
    final a = kmeansLabels(f, h, w, 2), b = kmeansLabels(f, h, w, 2);
    expect(a, b);
    expect(a[0], isNot(a[w - 1]));
    expect(a.where((l) => l == a[0]).length, h * w ~/ 2);
  });
}

double _d(Object? v) => (v as num).toDouble();

/// Elips açısı 180° periyodik.
double _angleDiff(double a, double b) {
  final d = (a - b).abs() % 180;
  return math.min(d, 180 - d);
}
