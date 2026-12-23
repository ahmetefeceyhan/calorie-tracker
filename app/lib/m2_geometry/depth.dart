// M2 — #35: derinlikle yemek hacmi. ml/src/kalori/m2_geometry/depth_scale.py'nin Dart portu.
//
// Derinlik modeli (Depth Anything V2 Metric Indoor Small, LiteRT) tabak kenarından 3B düzlem uydurmaya, yemek
// piksellerinin düzlemden yüksekliğine ve hacme kullanılır. Hacim tabak çapının küpüne bölünür: modelin ölçek hatası
// sadeleşir. Python ile aynı sonucu verdiği contracts/examples/m2_depth_golden.json ile test edilir.
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'geometry.dart';

/// Modelin sabit girdisi (export_depth.py): yatay 518×392.
const kDepthInH = 392;
const kDepthInW = 518;

/// Derinlik maskesi: tabak düzleminden en az bu kadar (× tabak çapı) yüksek pikseller yemek (FPB taraması).
const kDepthMaskH = 0.02;

/// Taban: bu elipsin içindeki yemeksiz piksellerin medyan yüksekliği; kenardan en fazla çapın [kFloorMax] katı aşağıda.
const kFloorBand = 0.80;
const kFloorMax = 0.15;

/// Derinlik bu halkadan (tabak kenarı) okunur.
const kRimBandIn = 0.85;
const kRimBandOut = 1.0;

/// EXIF yoksa: telefon ana kamerasının tipik 35 mm eşdeğeri; 35 mm karesinin köşegeni 43,27 mm.
const kDefaultF35mm = 26.0;
const kFullFrameDiagMm = 43.27;

/// Odak uzaklığı (piksel), 35 mm eşdeğerinden: f = f35 · köşegen / 43,27.
double focalPx(int width, int height, {double f35mm = kDefaultF35mm}) =>
    f35mm * math.sqrt(width * width + height * height) / kFullFrameDiagMm;

/// LiteRT derinlik modeli. [estimate] BGR görüntüyle aynı boyutta derinlik (metre, satır sırasıyla) döndürür.
/// Ön/son işleme Python `tflite_input` / `tflite_output` ile aynı: dikeyse 90° saat yönünde döndür, INTER_AREA ile
/// 518×392, RGB, [0,1]; çıktıyı geri döndür, INTER_LINEAR ile görüntü boyutuna.
class LiteRtDepthModel {
  LiteRtDepthModel(File modelFile, {int threads = 4})
    : _it = Interpreter.fromFile(
        modelFile,
        options: InterpreterOptions()
          ..addDelegate(XNNPackDelegate(options: XNNPackDelegateOptions(numThreads: threads))),
      ) {
    _it.allocateTensors();
  }

  final Interpreter _it;

  Float32List estimate(cv.Mat bgr) {
    final portrait = bgr.rows > bgr.cols;
    final src = portrait ? cv.rotate(bgr, cv.ROTATE_90_CLOCKWISE) : bgr;
    final small = cv.resize(src, (kDepthInW, kDepthInH), interpolation: cv.INTER_AREA);
    final rgb = cv.cvtColor(small, cv.COLOR_BGR2RGB).data;
    final x = Float32List(kDepthInH * kDepthInW * 3);
    for (var i = 0; i < x.length; i++) {
      x[i] = rgb[i] / 255.0;
    }
    _it.getInputTensor(0).data = x.buffer.asUint8List(x.offsetInBytes, x.lengthInBytes);
    _it.invoke();
    final raw = _it.getOutputTensor(0).data;
    final out = Float32List.view(raw.buffer, raw.offsetInBytes, kDepthInH * kDepthInW);
    var d = cv.Mat.fromList(kDepthInH, kDepthInW, cv.MatType.CV_32FC1, Float32List.fromList(out));
    if (portrait) d = cv.rotate(d, cv.ROTATE_90_COUNTERCLOCKWISE);
    final r = cv.resize(d, (bgr.cols, bgr.rows), interpolation: cv.INTER_LINEAR);
    final bytes = r.data;
    return Float32List.fromList(Float32List.view(bytes.buffer, bytes.offsetInBytes, bgr.rows * bgr.cols));
  }

  void close() => _it.close();
}

/// Python `food_volume_features` (taban düzeltmesi dahil): [food] {0,1} renk maskesi, [depth] metre; ikisi de
/// h×w, [plate] aynı ölçekte.
/// Anahtarlar: height_rel, log_vol_rel, log_area_rel, height_signed ve derinlik maskesiyle dm_ önekli aynıları.
/// Halka ya da yemek pikseli yetersizse null.
Map<String, double>? foodVolumeFeatures(
  PlateEllipse plate,
  Uint8List food,
  Float32List depth,
  int h,
  int w,
  double fPx, {
  double depthMaskH = kDepthMaskH,
}) {
  final cx0 = (w - 1) / 2, cy0 = (h - 1) / 2;
  final n = h * w;
  bool ok(int i) => depth[i].isFinite && depth[i] > 0;
  final outer = ellipseMask(h, w, plate, kRimBandOut), inner = ellipseMask(h, w, plate, kRimBandIn);

  var ringIdx = <int>[];
  final ringNoFood = <int>[];
  for (var i = 0; i < n; i++) {
    if (outer[i] > 0 && inner[i] == 0 && ok(i)) {
      ringIdx.add(i);
      if (food[i] == 0) ringNoFood.add(i);
    }
  }
  if (ringNoFood.length >= 30) ringIdx = ringNoFood; // renk maskesi halkaya taşmışsa tüm halka
  if (ringIdx.length < 30) return null;

  List<double> point(int i) {
    final z = depth[i].toDouble();
    return [((i % w) - cx0) * z / fPx, ((i ~/ w) - cy0) * z / fPx, z];
  }

  final plane = fitPlane([for (final i in ringIdx) point(i)]);
  if (plane == null) return null;
  final (c, nrm) = plane;
  final zr = _median([for (final i in ringIdx) depth[i].toDouble()]);
  final d = 2 * plate.a * zr / fPx;

  final in95 = ellipseMask(h, w, plate, 0.95), in80 = ellipseMask(h, w, plate, kFloorBand);
  final idx = <int>[], hs = <double>[], area = <double>[], floorHs = <double>[];
  for (var i = 0; i < n; i++) {
    if (in95[i] == 0 || !ok(i)) continue;
    final p = point(i);
    final hSigned = (p[0] - c[0]) * nrm[0] + (p[1] - c[1]) * nrm[1] + (p[2] - c[2]) * nrm[2];
    final len = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    final cos = ((p[0] * nrm[0] + p[1] * nrm[1] + p[2] * nrm[2]) / len).abs().clamp(0.2, 1.0);
    final z = depth[i].toDouble();
    idx.add(i);
    hs.add(hSigned);
    area.add((z / fPx) * (z / fPx) / cos);
    if (in80[i] > 0 && food[i] == 0) floorHs.add(hSigned);
  }
  // Taban (iPhone denemesi): gerçek tabakta kenar tabandan 1-3 cm yüksek; yassı yemek kenar düzleminin altında kalır
  // ve derinlik maskesi boş çıkar. FPB'de tabana göre ölçmek sıralamayı bozduğu için yalnız kenara göre maske BOŞSA
  // kullanılır (fdm_). Yemeksiz iç piksel azsa taban = kenar.
  final floor = floorHs.length >= 30 ? _median(floorHs).clamp(-kFloorMax * d, 0.0).toDouble() : 0.0;
  final hf = [for (final x in hs) x - floor];
  final inRim = ellipseMask(h, w, plate, kRimBandIn); // yükseltilmiş kenar derinlik maskesine girmesin
  final plateArea = math.pi * d * d / 4;

  Map<String, double> stats(bool Function(int k) sel, String prefix, List<double> ht) {
    var cnt = 0;
    var sa = 0.0, sh = 0.0, shs = 0.0;
    for (var k = 0; k < idx.length; k++) {
      if (!sel(k)) continue;
      cnt++;
      sa += area[k];
      sh += math.max(ht[k], 0.0) * area[k];
      shs += hs[k] * area[k]; // kenara göre: kâsede yemek ağzın altındadır
    }
    if (cnt < 20) return {};
    return {
      '${prefix}height_rel': sh / sa / d,
      '${prefix}log_vol_rel': math.log(math.max(sh, 1e-12) / (d * d * d)),
      '${prefix}log_area_rel': math.log(sa / plateArea),
      '${prefix}height_signed': shs / sa / d,
    };
  }

  final out = stats((k) => food[idx[k]] > 0, '', hs);
  if (out.isEmpty) return null;
  out.addAll(stats((k) => hs[k] > depthMaskH * d, 'dm_', hs));
  final fdm = stats((k) => inRim[idx[k]] > 0 && hf[k] > depthMaskH * d, 'fdm_', hf);
  out.addAll(fdm);
  // uygulamanın kullandığı: kenara göre derinlik maskesi, boşsa tabana göre
  for (final k in const ['log_vol_rel', 'log_area_rel']) {
    final v = out['dm_$k'] ?? fdm['fdm_$k'];
    if (v != null) out['vdm_$k'] = v;
  }
  out['floor_rel'] = floor / d;
  return out;
}

/// Python `_fit_plane`: sağlam düzlem (en küçük özdeğerin özvektörü = SVD'nin son sağ tekil vektörü), her turda
/// medyan mutlak sapmanın 2,5/0,6745 katından uzak noktalar atılır; normal kameraya (orijine) bakar.
(List<double>, List<double>)? fitPlane(List<List<double>> pts, {int iters = 2}) {
  var keep = List<bool>.filled(pts.length, true);
  late List<double> c, nrm;
  for (var it = 0; it <= iters; it++) {
    final kept = [
      for (var i = 0; i < pts.length; i++)
        if (keep[i]) pts[i],
    ];
    if (kept.length < 20) return null;
    c = [0.0, 0.0, 0.0];
    for (final p in kept) {
      for (var j = 0; j < 3; j++) {
        c[j] += p[j];
      }
    }
    for (var j = 0; j < 3; j++) {
      c[j] /= kept.length;
    }
    final cov = List.generate(3, (_) => List<double>.filled(3, 0));
    for (final p in kept) {
      for (var a = 0; a < 3; a++) {
        for (var b = 0; b < 3; b++) {
          cov[a][b] += (p[a] - c[a]) * (p[b] - c[b]);
        }
      }
    }
    nrm = smallestEigenvector(cov);
    final r = [for (final p in pts) ((p[0] - c[0]) * nrm[0] + (p[1] - c[1]) * nrm[1] + (p[2] - c[2]) * nrm[2]).abs()];
    final mad =
        _median([
          for (var i = 0; i < pts.length; i++)
            if (keep[i]) r[i],
        ]) +
        1e-9;
    keep = [for (final x in r) x <= 2.5 * mad / 0.6745 + 1e-6];
  }
  if (nrm[0] * -c[0] + nrm[1] * -c[1] + nrm[2] * -c[2] < 0) nrm = [-nrm[0], -nrm[1], -nrm[2]];
  return (c, nrm);
}

/// Simetrik 3×3 matrisin en küçük özdeğerine ait birim özvektörü (Jacobi dönüşümleri).
List<double> smallestEigenvector(List<List<double>> m) {
  final a = [for (final row in m) List<double>.from(row)];
  final v = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
  ];
  for (var sweep = 0; sweep < 50; sweep++) {
    final off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off < 1e-30) break;
    for (final (p, q) in const [(0, 1), (0, 2), (1, 2)]) {
      if (a[p][q].abs() < 1e-300) continue;
      final theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      final t = theta == 0 ? 1.0 : theta.sign / (theta.abs() + math.sqrt(theta * theta + 1));
      final cs = 1 / math.sqrt(t * t + 1), sn = t * cs;
      for (var k = 0; k < 3; k++) {
        final akp = a[k][p], akq = a[k][q];
        a[k][p] = cs * akp - sn * akq;
        a[k][q] = sn * akp + cs * akq;
      }
      for (var k = 0; k < 3; k++) {
        final apk = a[p][k], aqk = a[q][k];
        a[p][k] = cs * apk - sn * aqk;
        a[q][k] = sn * apk + cs * aqk;
      }
      for (var k = 0; k < 3; k++) {
        final vkp = v[k][p], vkq = v[k][q];
        v[k][p] = cs * vkp - sn * vkq;
        v[k][q] = sn * vkp + cs * vkq;
      }
    }
  }
  var best = 0;
  for (var i = 1; i < 3; i++) {
    if (a[i][i] < a[best][best]) best = i;
  }
  final e = [v[0][best], v[1][best], v[2][best]];
  final len = math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  return [e[0] / len, e[1] / len, e[2] / len];
}

double _median(List<double> v) {
  final s = [...v]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2;
}
