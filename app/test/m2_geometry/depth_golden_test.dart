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
    // Sentetik sahnenin gerçek hacmine de yakın (ölçek bağımsız hacim ~%4).
    expect(f['dm_log_vol_rel'], closeTo(_d(g['true_log_vol_rel']), 0.1));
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

  test('odak: 35 mm eşdeğerinden piksel', () {
    // 4032×3024, 26 mm-eş → ~3029 px (Python focal_px ile aynı formül)
    expect(focalPx(4032, 3024), closeTo(26 * 5040 / 43.27, 1e-9));
  });
}

double _d(Object? v) => (v as num).toDouble();
