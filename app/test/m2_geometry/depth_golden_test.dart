import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m2_geometry/depth.dart';
import 'package:kalori_ajan/m2_geometry/geometry.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

/// #35: Dart hacim hesabı Python `food_volume_features` (ml/src/kalori/m2_geometry/depth_scale.py) ile aynı sonucu
/// vermeli. Golden'ı üreten: ml/tests/make_m2_depth_golden.py (sentetik eğik tabak + üstünde tümsek yemek).
void main() {
  const dir = '../contracts/examples';
  final g = jsonDecode(File('$dir/m2_depth_golden.json').readAsStringSync()) as Map<String, dynamic>;
  final w = g['width'] as int, h = g['height'] as int;
  final tol = _d(g['tolerance_abs']);

  test('golden: hacim özellikleri Python ile aynı', () {
    final raw = File('$dir/m2_depth_scene.f32').readAsBytesSync();
    expect(raw.length, w * h * 4);
    final depth = Float32List(w * h);
    final bd = ByteData.sublistView(raw);
    for (var i = 0; i < depth.length; i++) {
      depth[i] = bd.getFloat32(i * 4, Endian.little);
    }
    final m = cv.imread('$dir/m2_depth_scene_mask.png', flags: cv.IMREAD_GRAYSCALE);
    expect((m.rows, m.cols), (h, w));
    final food = Uint8List.fromList([for (final v in m.data) v > 0 ? 1 : 0]);

    final p = g['plate'] as Map<String, dynamic>;
    final plate = PlateEllipse(
      _d(p['cx']),
      _d(p['cy']),
      _d(p['a']),
      _d(p['b']),
      _d(p['angle']),
      _d(p['w']),
      _d(p['h']),
    );
    final f = foodVolumeFeatures(plate, food, depth, h, w, _d(g['f_px']), depthMaskH: _d(g['depth_mask_h']));
    // ignore: avoid_print
    print('depth golden: $f');
    expect(f, isNotNull);
    final exp = (g['expected'] as Map<String, dynamic>).map((k, v) => MapEntry(k, _d(v)));
    expect(f!.keys.toSet(), exp.keys.toSet());
    for (final e in exp.entries) {
      expect(f[e.key], closeTo(e.value, tol), reason: e.key);
    }
    // Kenarı 2 cm yüksek tabak: tabana göre hacim (fdm_) gerçeğe yakın; uygulama kenara göreyi (dm_) kullanır.
    expect(f['fdm_log_vol_rel'], closeTo(_d(g['true_log_vol_rel']), 0.15));
    expect(f['vdm_log_vol_rel'], f['dm_log_vol_rel']);
  });

  test('düzlem: eğik düzlemin normali bulunur, aykırı noktalar atılır', () {
    final rnd = math.Random(1);
    final nTrue = [0.0, -math.sin(0.5), -math.cos(0.5)]; // kameraya bakan normal
    final pts = <List<double>>[];
    for (var i = 0; i < 400; i++) {
      final x = rnd.nextDouble() - 0.5, y = rnd.nextDouble() - 0.5;
      // n·(p − c) = 0, c = (0, 0, 1)
      final z = 1 - (nTrue[1] * y) / nTrue[2];
      pts.add([x, y, i % 10 == 0 ? z - 0.3 : z]); // %10 aykırı
    }
    final r = fitPlane(pts)!;
    final dot = r.$2[0] * nTrue[0] + r.$2[1] * nTrue[1] + r.$2[2] * nTrue[2];
    expect(dot, closeTo(1, 1e-6));
  });

  group('extractGeometry + derinlik', () {
    final img = cv.imread('$dir/m2_scene_plate.png', flags: cv.IMREAD_COLOR);

    // Kameradan 1 m'de düz masa; [bump] > 0 ise görüntü ortasında kameraya doğru tümsek (yemek).
    DepthFn fake(double bump) => (cv.Mat m) {
      final hh = m.rows, ww = m.cols, sg = 0.12 * math.max(hh, ww);
      return Float32List.fromList([
        for (var i = 0; i < hh * ww; i++)
          1.0 - bump * math.exp(-(math.pow(i % ww - ww / 2, 2) + math.pow(i ~/ ww - hh / 2, 2)) / (2 * sg * sg)),
      ]);
    };

    test('derinliksiz: hacim alanları null', () {
      final f = extractGeometry(img).features;
      expect(f.plateFound, isTrue);
      expect(f.logVolumeRatio, isNull);
      expect(f.depthLogAreaRatio, isNull);
    });

    test('düz derinlik: tabak düzleminden yüksek piksel yok → null, geometri aynı', () {
      final a = extractGeometry(img).features, b = extractGeometry(img, depth: fake(0)).features;
      expect(b.logVolumeRatio, isNull);
      expect(b.logAreaRatio, closeTo(a.logAreaRatio!, 0.01)); // GrabCut rastgele başlar: çalıştırmalar arası küçük fark
    });

    test('tümsek: hacim ve alan dolu, tümsek büyüdükçe hacim artar', () {
      final lo = extractGeometry(img, depth: fake(0.04)).features;
      final hi = extractGeometry(img, depth: fake(0.08)).features;
      // ignore: avoid_print
      print('tümsek: ${lo.logVolumeRatio} → ${hi.logVolumeRatio}, alan ${lo.depthLogAreaRatio}');
      expect(lo.logVolumeRatio, isNotNull);
      expect(lo.depthLogAreaRatio, isNotNull);
      expect(hi.logVolumeRatio!, greaterThan(lo.logVolumeRatio!));
      expect(lo.toJson().containsKey('log_volume_ratio'), isTrue);
    });

    test('derinlik hata verirse geometri yine döner', () {
      final f = extractGeometry(img, depth: (_) => throw StateError('model yok')).features;
      expect(f.plateFound, isTrue);
      expect(f.logVolumeRatio, isNull);
    });

    test('model dosyası yoksa tahminci derinliksiz çalışır', () async {
      const est = OpenCvGeometryEstimator(depthModelPath: 'yok/m2_depth_dyn8.tflite');
      final f = await est.measure('$dir/m2_scene_plate.png', plateDiameterCm: 26);
      expect(f.plateFound, isTrue);
      expect(f.logVolumeRatio, isNull);
    });
  });

  test('odak: 35 mm eşdeğerinden piksel', () {
    // 4032×3024, 26 mm-eş → ~3029 px (Python focal_px ile aynı formül)
    expect(focalPx(4032, 3024), closeTo(26 * 5040 / 43.27, 1e-9));
  });
}

double _d(Object? v) => (v as num).toDouble();
