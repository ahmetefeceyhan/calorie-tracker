// M2 — Tabak ve yemek geometrisi: ml/src/kalori/m2_geometry/features.py'nin opencv_dart portu (#30).
//
// Adımlar, sabitler ve sayısal ayrıntılar (yuvarlama, sıralama, eşitlikte seçim) Python'la BİREBİR aynıdır;
// ikisi contracts/examples/m2_geometry_golden.json ile karşılaştırılır (test/m2_geometry/).
// Bir tarafı değiştiren diğerini de değiştirir ve golden'ı yeniden üretir (ml/tests/make_m2_golden.py).
//
// Tek fark: GrabCut GMM'leri cv::theRNG ile başlatır; Python tohumu ayarlar, opencv_dart bunu dışa açmıyor.
// Bu yüzden maske birkaç piksel oynayabilir (log alan oranında ~0,01); golden toleransı bunu kapsar.
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;

import '../core/contracts.dart';
import '../core/ports.dart';
import 'depth.dart';

const kWorkSide = 640; // tabak bulma çözünürlüğü (uzun kenar)
const kMaskSide = 320; // GrabCut çözünürlüğü
const kMinPlateRel = 0.02; // yandan çekimde tabak küçük görünür
const kMaxPlateRel = 0.95;
const kMinAxisRatio = 0.35;
const kSupportMin = 0.45;
const kRimIn = 0.82;
const kRimOut = 0.94;
const kColorThrMin = 27.0;
const kLWeight = 0.15;
const kLWeightLenient = 0.35;
const kColorThrMinLenient = 12.0;
const kRimSameThr = 15.0;
const kTexThr = 14.0;
const kRegionIouMin = 0.86;

/// Elips çevresinin en az bu kadarı kadrajda olmalı (kadrajı taşan dev elips = masa kenarı).
const kMinInside = 0.7;

/// Bölge konturunun en fazla bu kadarı kadraj kenarında olabilir.
const kRegionMaxBorder = 0.35;

/// Bu uzunluktan kısa yaylardan elips önerilmez.
const kArcMinPts = 80;

/// Konturun uydurulan elipse ortalama uzaklığı (yarıçap oranı) üst sınırı; elips ≈ 0,02, dörtgen/kaşık ≈ 0,1+.
const kMaxFitErr = 0.08;

/// Konturun en küçük döndürülmüş dikdörtgenini doldurma oranı üst sınırı: elips ≈ 0,79, tepsi ≥ 0,96 (#21).
const kMaxRectFill = 0.90;

/// #36 çoklu kap: ek kabın puanı ve alanı en iyinin en az bu katı; en fazla [kMaxPlates] kap.
const kMultiRelScore = 0.5;
const kMultiRelArea = 0.15;
const kMaxPlates = 4;
const kKmeansStep = 2;
const kKmeansIters = 20;
const kKmeansEps = 1.0;

// GrabCut maske değerleri (OpenCV).
const _gcBgd = 0, _gcFgd = 1, _gcPrBgd = 2, _gcPrFgd = 3;
const _ccStatArea = 4;
const _cv32S = 4;

/// `GeometryEstimator`: fotoğrafı okur, hesabı ayrı isolate'te yapar (UI donmasın).
class OpenCvGeometryEstimator implements GeometryEstimator {
  const OpenCvGeometryEstimator({this.diameterSource = DiameterSource.defaultValue, this.depthModelPath});

  /// Tabak çapının nereden geldiği (ayarlardaki çap → `userSetting`). Sonuca olduğu gibi yazılır.
  final DiameterSource diameterSource;

  /// #35: derinlik modeli (m2_depth_dyn8.tflite). Verilmezse ya da dosya yoksa hacim alanları null kalır.
  final String? depthModelPath;

  @override
  Future<GeometryFeatures> measure(String imagePath, {required double plateDiameterCm}) {
    final source = diameterSource;
    final modelPath = depthModelPath;
    return Isolate.run(() {
      final img = cv.imread(imagePath, flags: cv.IMREAD_COLOR);
      if (img.isEmpty) throw ArgumentError('Görüntü okunamadı: $imagePath');
      LiteRtDepthModel? model;
      if (modelPath != null && File(modelPath).existsSync()) {
        try {
          model = LiteRtDepthModel(File(modelPath));
        } catch (_) {
          model = null; // derinlik isteğe bağlı: yüklenemezse geometri yine döner
        }
      }
      try {
        return extractGeometry(
          img,
          plateDiameterCm: plateDiameterCm,
          diameterSource: source,
          depth: model?.estimate,
        ).features;
      } finally {
        model?.close();
      }
    });
  }
}

/// Derinlik kaynağı: BGR görüntü → aynı boyutta derinlik (metre, satır sırasıyla). [LiteRtDepthModel.estimate].
typedef DepthFn = Float32List Function(cv.Mat bgr);

/// Tabak elipsi. [w], [h]: OpenCV `RotatedRect` yarı eksenleri ([angle] yönündeki ve ona dik); [a] ≥ [b].
class PlateEllipse {
  PlateEllipse(this.cx, this.cy, this.a, this.b, this.angle, this.w, this.h, {this.score = 0, this.support = 0});

  factory PlateEllipse.fromRotatedRect(cv.RotatedRect r) {
    final w = r.size.width, h = r.size.height;
    return PlateEllipse(r.center.x, r.center.y, math.max(w, h) / 2, math.min(w, h) / 2, r.angle, w / 2, h / 2);
  }

  final double cx, cy, a, b, angle, w, h;
  double score, support;

  double get area => math.pi * a * b;

  PlateEllipse scaled(double s) =>
      PlateEllipse(cx * s, cy * s, a * s, b * s, angle, w * s, h * s, score: score, support: support);

  Ellipse toContract() => Ellipse(cx: cx, cy: cy, a: a, b: b, angleDeg: angle);
}

/// [extractGeometry] sonucu: sözleşme nesnesi + test ve hata ayıklama için ara değerler.
class GeometryResult {
  const GeometryResult(this.features, this.candidates, this.foodPx, this.foodRelSize);
  final GeometryFeatures features;
  final List<PlateEllipse> candidates;
  final int foodPx;
  final double foodRelSize;
}

/// Python `extract()` karşılığı. [bgr]: 8 bit, 3 kanal (OpenCV BGR).
GeometryResult extractGeometry(
  cv.Mat bgr, {
  double plateDiameterCm = 26,
  DiameterSource diameterSource = DiameterSource.defaultValue,
  DepthFn? depth,
}) {
  final sw = Stopwatch()..start();
  final h = bgr.rows, w = bgr.cols;
  final cands = findPlates(bgr);
  final plate = cands.isEmpty ? null : cands.first;
  final mask = foodMask(bgr, plate);
  var foodPx = 0;
  for (final v in mask) {
    foodPx += v;
  }
  final vol = plate == null || depth == null ? null : depthVolume(bgr, plate, mask, depth);
  final features = plate == null
      ? GeometryFeatures(
          plateFound: false,
          container: ContainerType.none,
          plateDiameterCm: plateDiameterCm,
          diameterSource: diameterSource,
          latencyMs: sw.elapsedMicroseconds / 1000,
        )
      : GeometryFeatures(
          plateFound: true,
          container: _innerRim(cands, plate, bgr) != null ? ContainerType.bowl : ContainerType.plate,
          ellipse: plate.toContract(),
          logAreaRatio: math.log(math.max(foodPx.toDouble(), 1.0) / plate.area),
          plateRelSize: plate.area / (h * w),
          tiltDeg: tiltDeg(plate),
          logVolumeRatio: vol?['vdm_log_vol_rel'],
          depthLogAreaRatio: vol?['vdm_log_area_rel'],
          plateDiameterCm: plateDiameterCm,
          diameterSource: diameterSource,
          latencyMs: sw.elapsedMicroseconds / 1000,
        );
  return GeometryResult(features, cands, foodPx, foodPx / (h * w));
}

/// #35, Python `eval_volume._compute` ile aynı: derinlik ve hacim [kWorkSide] çözünürlükte; renk maskesi oraya
/// INTER_NEAREST ile küçültülür. Odak EXIF'siz varsayılan (26 mm-eş). Derinlik hata verirse null (geometri yine döner).
Map<String, double>? depthVolume(cv.Mat bgr, PlateEllipse plate, Uint8List mask, DepthFn depth) {
  final (small, s) = _resize(bgr, kWorkSide);
  final hh = small.rows, ww = small.cols;
  try {
    final d = depth(small);
    final m = s == 1.0
        ? mask
        : _bytes(cv.resize(_mat8(bgr.rows, bgr.cols, mask), (ww, hh), interpolation: cv.INTER_NEAREST));
    return foodVolumeFeatures(plate.scaled(s), m, d, hh, ww, focalPx(ww, hh));
  } catch (_) {
    return null;
  }
}

/// #36: görüntüdeki ayrı bir kap. [box] (x0, y0, x1, y1) M1'e verilecek kırpma (orijinal piksel).
class PlateItem {
  const PlateItem(this.plate, this.box, this.container, this.logAreaRatio, this.plateRelSize, this.tiltDeg);
  final PlateEllipse plate;
  final (int, int, int, int) box;
  final ContainerType container;
  final double logAreaRatio, plateRelSize, tiltDeg;
}

/// Python `extract_plates`: her ayrı kap için geometri; ilki [extractGeometry]'nin tabağı. Tabak yoksa boş.
/// [cands] verilirse ([GeometryResult.candidates]) tabak bulma tekrarlanmaz.
List<PlateItem> extractPlates(cv.Mat bgr, {List<PlateEllipse>? cands}) {
  final cs = cands ?? findPlates(bgr);
  return [for (final p in selectPlates(cs)) _plateItem(bgr, cs, p)];
}

PlateItem _plateItem(cv.Mat bgr, List<PlateEllipse> cands, PlateEllipse p) {
  final h = bgr.rows, w = bgr.cols;
  var px = 0;
  for (final v in foodMask(bgr, p)) {
    px += v;
  }
  return PlateItem(
    p,
    plateBox(p, h, w),
    _innerRim(cands, p, bgr) != null ? ContainerType.bowl : ContainerType.plate,
    math.log(math.max(px.toDouble(), 1.0) / p.area),
    p.area / (h * w),
    tiltDeg(p),
  );
}

/// Python `select_plates`: puana göre sıralı adaylardan birbirinden ayrı kaplar; ilki her zaman en iyi aday.
/// Ek aday puanı/alanı yeterliyse ve seçilenlerle iç içe değilse (merkezi diğerinin içinde değil) alınır.
List<PlateEllipse> selectPlates(List<PlateEllipse> cands) {
  final out = <PlateEllipse>[];
  for (final e in cands) {
    if (out.length >= kMaxPlates) break;
    if (out.isNotEmpty && (e.score < kMultiRelScore * out.first.score || e.area < kMultiRelArea * out.first.area)) {
      continue;
    }
    if (out.any((k) => insideEllipse(k, e.cx, e.cy) || insideEllipse(e, k.cx, k.cy))) continue;
    out.add(e);
  }
  return out;
}

bool insideEllipse(PlateEllipse e, double x, double y) {
  final ang = e.angle * math.pi / 180;
  final dx = x - e.cx, dy = y - e.cy;
  final u = dx * math.cos(ang) + dy * math.sin(ang), v = -dx * math.sin(ang) + dy * math.cos(ang);
  final uw = u / math.max(e.w, 1e-6), vh = v / math.max(e.h, 1e-6);
  return uw * uw + vh * vh <= 1;
}

/// Python `plate_box`: elipsi saran eksen hizalı kutu, her yana çapın [margin] katı pay; görüntüye kırpılmış.
(int, int, int, int) plateBox(PlateEllipse e, int h, int w, {double margin = 0.08}) {
  final ang = e.angle * math.pi / 180;
  double hyp(double a, double b) => math.sqrt(a * a + b * b);
  final hw = hyp(e.w * math.cos(ang), e.h * math.sin(ang)), hh = hyp(e.w * math.sin(ang), e.h * math.cos(ang));
  final pad = margin * 2 * e.a;
  final x0 = (e.cx - hw - pad).floor(), x1 = (e.cx + hw + pad).ceil();
  final y0 = (e.cy - hh - pad).floor(), y1 = (e.cy + hh + pad).ceil();
  return (math.max(x0, 0), math.max(y0, 0), math.min(x1, w), math.min(y1, h));
}

double tiltDeg(PlateEllipse e) => math.acos((e.b / e.a).clamp(0.0, 1.0)) * 180 / math.pi;

// ---------------------------------------------------------------------------------------------------------------
// Tabak bulma

/// Puana göre sıralı, tekilleştirilmiş tabak adayları (orijinal görüntü koordinatlarında).
List<PlateEllipse> findPlates(cv.Mat bgr) {
  final (small, s) = _resize(bgr, kWorkSide);
  final gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY);
  final edges = _edges(gray);
  final hh = gray.rows, ww = gray.cols;
  final edgesDil = _bytes(_dilate(edges, 5));
  final (contours, _) = cv.findContours(_dilate(edges, 3), cv.RETR_LIST, cv.CHAIN_APPROX_NONE);
  final cands = <PlateEllipse>[];
  for (final c in contours) {
    if (c.length < 40 || _rectFill(c) > kMaxRectFill) continue;
    // Tüm kontur + yay parçaları (Python `_arc_segments`): tabağa değen peçete konturu bozar, tabak yayı yine elips verir.
    final xy = _ints(cv.Mat.fromVec(c), c.length * 2);
    for (final seg in arcSegments(xy)) {
      final e = _edgeCandidate(seg, edgesDil, hh, ww);
      if (e != null) cands.add(e);
    }
  }
  cands.addAll(_regionCandidates(small));
  final sorted = _stableSortByScoreDesc(cands);
  return [for (final e in _dedupe(sorted)) e.scaled(1 / s)];
}

/// Kontur noktaları (x,y çiftleri) → [tüm kontur, yarı uzunlukta ve çeyrek adımlı yay pencereleri] (başa sarar).
List<Int32List> arcSegments(Int32List xy) {
  final n = xy.length ~/ 2;
  final segs = <Int32List>[xy];
  if (n >= 2 * kArcMinPts) {
    final len = n ~/ 2, step = n ~/ 4;
    for (var i = 0; i < n; i += step) {
      final seg = Int32List(len * 2);
      for (var j = 0; j < len; j++) {
        final k = (i + j) % n;
        seg[2 * j] = xy[2 * k];
        seg[2 * j + 1] = xy[2 * k + 1];
      }
      segs.add(seg);
    }
  }
  return segs;
}

/// Noktaların elipse ortalama uzaklığı: |r - 1|, r = elips normuna göre yarıçap (Python `_fit_err`).
double fitErr(Int32List xy, PlateEllipse e) {
  final ang = e.angle * (math.pi / 180);
  final c = math.cos(ang), s = math.sin(ang);
  final w = math.max(e.w, 1e-6), h = math.max(e.h, 1e-6);
  final n = xy.length ~/ 2;
  var sum = 0.0;
  for (var i = 0; i < n; i++) {
    final dx = xy[2 * i] - e.cx, dy = xy[2 * i + 1] - e.cy;
    final u = (dx * c + dy * s) / w, v = (-dx * s + dy * c) / h;
    sum += (math.sqrt(u * u + v * v) - 1).abs();
  }
  return sum / n;
}

PlateEllipse? _edgeCandidate(Int32List xy, Uint8List edgesDil, int hh, int ww) {
  final pts = cv.VecPoint.fromMat(cv.Mat.fromList(xy.length ~/ 2, 1, cv.MatType.CV_32SC(2), xy));
  final e = PlateEllipse.fromRotatedRect(cv.fitEllipse(pts));
  if (e.b <= 0 || e.b / e.a < kMinAxisRatio) return null;
  final rel = math.pi * e.a * e.b / (hh * ww);
  if (rel < kMinPlateRel || rel > kMaxPlateRel) return null;
  if (fitErr(xy, e) > kMaxFitErr) return null;
  e.support = _support(edgesDil, hh, ww, e);
  if (e.support < kSupportMin) return null;
  e.score = e.support * math.sqrt(rel) * _centrality(e, hh, ww);
  return e;
}

/// Kontur alanı / en küçük döndürülmüş dikdörtgenin alanı (Python `_rect_fill`).
double _rectFill(cv.VecPoint c) {
  final r = cv.minAreaRect(c);
  return cv.contourArea(c) / (r.size.width * r.size.height + 1e-6);
}

double _centrality(PlateEllipse e, int hh, int ww) {
  final dx = (e.cx - ww / 2) / ww, dy = (e.cy - hh / 2) / hh;
  return 1 - math.sqrt(dx * dx + dy * dy);
}

List<PlateEllipse> _stableSortByScoreDesc(List<PlateEllipse> xs) {
  final idx = List<int>.generate(xs.length, (i) => i)
    ..sort((i, j) {
      final c = xs[j].score.compareTo(xs[i].score);
      return c != 0 ? c : i.compareTo(j);
    });
  return [for (final i in idx) xs[i]];
}

List<PlateEllipse> _dedupe(List<PlateEllipse> cands) {
  final keep = <PlateEllipse>[];
  for (final e in cands) {
    if (keep.every((k) => (e.cx - k.cx).abs() + (e.cy - k.cy).abs() > 0.1 * k.a || (e.a - k.a).abs() > 0.1 * k.a)) {
      keep.add(e);
    }
  }
  return keep;
}

cv.Mat _edges(cv.Mat gray) {
  final g = cv.gaussianBlur(gray, (5, 5), 0);
  final v = _medianU8(_bytes(g));
  final lo = math.max(0.0, 0.66 * v).toInt(), hi = math.min(255.0, 1.33 * v).toInt();
  return cv.canny(g, math.max(lo, 20).toDouble(), math.max(hi, 60).toDouble());
}

/// Elips çevresinden 180 nokta; kaçı genişletilmiş kenar haritası üstünde (kadraj dışı payı ile cezalı).
double _support(Uint8List edgesDil, int hh, int ww, PlateEllipse e) {
  const n = 180;
  const step = 2 * math.pi / n;
  final ang = e.angle * (math.pi / 180);
  final ca = math.cos(ang), sa = math.sin(ang);
  var inside = 0, hits = 0;
  for (var i = 0; i < n; i++) {
    final t = i * step;
    final ct = math.cos(t), st = math.sin(t);
    final x = e.cx + e.w * ct * ca - e.h * st * sa;
    final y = e.cy + e.w * ct * sa + e.h * st * ca;
    if (x >= 0 && x < ww && y >= 0 && y < hh) {
      inside++;
      if (edgesDil[y.toInt() * ww + x.toInt()] > 0) hits++;
    }
  }
  final frac = inside / n;
  if (frac < kMinInside) return 0;
  return hits / inside * math.sqrt(frac);
}

/// Renk kümelemesi → büyük, delikli (yemek), elipse benzeyen bölgeler (Python `_region_candidates`).
List<PlateEllipse> _regionCandidates(cv.Mat small) {
  final hh = small.rows, ww = small.cols, npx = hh * ww;
  final lab = _bytes(cv.cvtColor(cv.gaussianBlur(small, (7, 7), 0), cv.COLOR_BGR2Lab));
  final feats = Float64List(npx * 3);
  for (var i = 0; i < npx; i++) {
    feats[i * 3] = lab[i * 3] * 0.5;
    feats[i * 3 + 1] = lab[i * 3 + 1].toDouble();
    feats[i * 3 + 2] = lab[i * 3 + 2].toDouble();
  }
  final out = <PlateEllipse>[];
  for (final k in const [3, 4]) {
    final labels = kmeansLabels(feats, hh, ww, k);
    for (var c = 0; c < k; c++) {
      final bin = Uint8List(npx);
      for (var i = 0; i < npx; i++) {
        if (labels[i] == c) bin[i] = 1;
      }
      final m = _open(_mat8(hh, ww, bin), 5);
      final (n, cc, stats) = _components(m);
      for (var i = 1; i < n; i++) {
        if (stats[i * 5 + _ccStatArea] < kMinPlateRel * hh * ww * 0.5) continue;
        final comp = Uint8List(npx);
        var compSum = 0;
        for (var p = 0; p < npx; p++) {
          if (cc[p] == i) {
            comp[p] = 1;
            compSum++;
          }
        }
        final e = _regionEllipse(comp, compSum, hh, ww);
        if (e != null) out.add(e);
      }
    }
  }
  return out;
}

PlateEllipse? _regionEllipse(Uint8List comp, int compSum, int hh, int ww) {
  final (cnts, _) = cv.findContours(_mat8(hh, ww, comp), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  if (cnts.isEmpty) return null;
  var best = 0;
  var bestArea = cv.contourArea(cnts[0]);
  for (var j = 1; j < cnts.length; j++) {
    final a = cv.contourArea(cnts[j]);
    if (a > bestArea) {
      best = j;
      bestArea = a;
    }
  }
  if (_rectFill(cnts[best]) > kMaxRectFill) return null; // tepsi / masa örtüsü / kutu
  final filledMat = cv.Mat.zeros(hh, ww, cv.MatType.CV_8UC1);
  cv.drawContours(filledMat, cnts, best, cv.Scalar.all(1), thickness: -1);
  final filled = _bytes(filledMat);
  // Noktalar tek tek gezilMEZ: opencv_dart'ta VecPoint[i] her nokta için C++ `new` ile bellek ayırıp Dart'ın
  // `free`'siyle bırakıyor; Windows'ta bu yığını bozup süreci çökertiyor (0xC0000005). Toplu kopya: Mat (CV_32SC2).
  final xy = _ints(cv.Mat.fromVec(cnts[best]), cnts[best].length * 2);
  final total = xy.length ~/ 2;
  final fit = <int>[];
  var onBorder = 0;
  for (var j = 0; j < total; j++) {
    final x = xy[2 * j], y = xy[2 * j + 1];
    if (x <= 1 || y <= 1 || x >= ww - 2 || y >= hh - 2) {
      onBorder++;
    } else {
      fit
        ..add(x)
        ..add(y);
    }
  }
  final nFit = fit.length ~/ 2;
  if (nFit < 30 || onBorder / total > kRegionMaxBorder) return null;
  var filledSum = 0;
  for (final v in filled) {
    filledSum += v;
  }
  if ((filledSum - compSum) / filledSum < 0.015) return null;
  final fitPts = cv.VecPoint.fromMat(cv.Mat.fromList(nFit, 1, cv.MatType.CV_32SC(2), fit));
  final e = PlateEllipse.fromRotatedRect(cv.fitEllipse(fitPts));
  final rel = math.pi * e.a * e.b / (hh * ww);
  if (e.b <= 0 || e.b / e.a < kMinAxisRatio || rel < kMinPlateRel || rel > kMaxPlateRel) return null;
  final em = ellipseMask(hh, ww, e);
  var inter = 0, union = 0, emSum = 0;
  for (var p = 0; p < em.length; p++) {
    final a = em[p] > 0, f = filled[p] > 0;
    if (a) emSum++;
    if (a && f) inter++;
    if (a || f) union++;
  }
  final iou = inter / (union + 1e-6);
  final inside = emSum / (math.pi * e.a * e.b + 1e-6);
  if (iou < kRegionIouMin || inside < kMinInside) return null;
  e.support = iou;
  e.score = iou * math.sqrt(rel) * _centrality(e, hh, ww);
  return e;
}

/// Deterministik k-means (Python `_kmeans` ile aynı): fit her [kKmeansStep]. pikselde, başlangıç = 1. özniteliğe
/// göre sıralayıp k eşit gruba bölme, Lloyd adımları; sonda tüm pikseller en yakın merkeze. [feats]: H*W*3.
Int32List kmeansLabels(Float64List feats, int hh, int ww, int k) {
  final sub = <int>[]; // alt örnek piksel indeksleri, satır sırasıyla (numpy [::2, ::2])
  for (var y = 0; y < hh; y += kKmeansStep) {
    for (var x = 0; x < ww; x += kKmeansStep) {
      sub.add(y * ww + x);
    }
  }
  final ns = sub.length;
  final order = List<int>.generate(ns, (i) => i)
    ..sort((i, j) {
      final c = feats[sub[i] * 3].compareTo(feats[sub[j] * 3]);
      return c != 0 ? c : i.compareTo(j);
    });
  var centers = Float64List(k * 3);
  for (var c = 0; c < k; c++) {
    final b0 = ns * c ~/ k, b1 = ns * (c + 1) ~/ k;
    var s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (var r = b0; r < b1; r++) {
      final p = sub[order[r]] * 3;
      s0 += feats[p];
      s1 += feats[p + 1];
      s2 += feats[p + 2];
    }
    final cnt = b1 - b0;
    centers[c * 3] = s0 / cnt;
    centers[c * 3 + 1] = s1 / cnt;
    centers[c * 3 + 2] = s2 / cnt;
  }
  for (var it = 0; it < kKmeansIters; it++) {
    final sums = Float64List(k * 3);
    final counts = Int32List(k);
    for (final p in sub) {
      final c = _nearest(feats, p * 3, centers, k);
      sums[c * 3] += feats[p * 3];
      sums[c * 3 + 1] += feats[p * 3 + 1];
      sums[c * 3 + 2] += feats[p * 3 + 2];
      counts[c]++;
    }
    final next = Float64List.fromList(centers);
    var shift = 0.0;
    for (var c = 0; c < k; c++) {
      if (counts[c] > 0) {
        for (var d = 0; d < 3; d++) {
          next[c * 3 + d] = sums[c * 3 + d] / counts[c];
        }
      }
      final d0 = next[c * 3] - centers[c * 3];
      final d1 = next[c * 3 + 1] - centers[c * 3 + 1];
      final d2 = next[c * 3 + 2] - centers[c * 3 + 2];
      shift = math.max(shift, math.sqrt(d0 * d0 + d1 * d1 + d2 * d2));
    }
    centers = next;
    if (shift < kKmeansEps) break;
  }
  final labels = Int32List(hh * ww);
  for (var p = 0; p < hh * ww; p++) {
    labels[p] = _nearest(feats, p * 3, centers, k);
  }
  return labels;
}

/// En yakın merkez; eşitlikte küçük indeks.
int _nearest(Float64List f, int o, Float64List centers, int k) {
  var best = 0;
  var bestD = double.infinity;
  for (var c = 0; c < k; c++) {
    final d0 = f[o] - centers[c * 3], d1 = f[o + 1] - centers[c * 3 + 1], d2 = f[o + 2] - centers[c * 3 + 2];
    final d = d0 * d0 + d1 * d1 + d2 * d2;
    if (d < bestD) {
      best = c;
      bestD = d;
    }
  }
  return best;
}

/// Tabakla eş merkezli, belirgin biçimde küçük ikinci elips ve iki yanında aynı renk = kase iç çeperi.
PlateEllipse? _innerRim(List<PlateEllipse> cands, PlateEllipse plate, cv.Mat bgr) {
  final (small, s) = _resize(bgr, kMaskSide);
  final hh = small.rows, ww = small.cols;
  final lab = _bytes(cv.cvtColor(small, cv.COLOR_BGR2Lab));
  final lw = _f32(kLWeight);
  for (final e in cands) {
    if (identical(e, plate)) continue;
    final dc = math.sqrt(math.pow(e.cx - plate.cx, 2) + math.pow(e.cy - plate.cy, 2));
    final ratio = e.a / plate.a;
    if (dc < 0.08 * plate.a && ratio > 0.55 && ratio < 0.88) {
      final es = e.scaled(s);
      final in97 = ellipseMask(hh, ww, es, 0.97), in88 = ellipseMask(hh, ww, es, 0.88);
      final out112 = ellipseMask(hh, ww, es, 1.12), out103 = ellipseMask(hh, ww, es, 1.03);
      final inside = <List<double>>[[], [], []], outside = <List<double>>[[], [], []];
      for (var p = 0; p < hh * ww; p++) {
        final List<List<double>>? dst = in97[p] > 0 && in88[p] == 0
            ? inside
            : (out112[p] > 0 && out103[p] == 0 ? outside : null);
        if (dst == null) continue;
        dst[0].add(_f32(lab[p * 3] * lw));
        dst[1].add(lab[p * 3 + 1].toDouble());
        dst[2].add(lab[p * 3 + 2].toDouble());
      }
      if (inside[0].isNotEmpty && outside[0].isNotEmpty) {
        var sq = 0.0;
        for (var ch = 0; ch < 3; ch++) {
          final d = _median(inside[ch]) - _median(outside[ch]);
          sq += d * d;
        }
        if (math.sqrt(sq) < kRimSameThr) return e;
      }
    }
  }
  return null;
}

// ---------------------------------------------------------------------------------------------------------------
// Yemek maskesi

/// {0,1} maske, orijinal çözünürlükte (satır sırasıyla H*W). Python `food_mask` ile aynı tohumlar ve GrabCut.
Uint8List foodMask(cv.Mat bgr, PlateEllipse? plate, {int iters = 3}) {
  final (small, s) = _resize(bgr, kMaskSide);
  final hh = small.rows, ww = small.cols, npx = hh * ww;
  Uint8List small2orig(Uint8List m) {
    final r = cv.resize(_mat8(hh, ww, m), (bgr.cols, bgr.rows), interpolation: cv.INTER_NEAREST);
    return _bytes(r);
  }

  if (plate == null) {
    final gc = Uint8List(npx)..fillRange(0, npx, _gcPrBgd);
    for (var y = hh ~/ 6; y < 5 * hh ~/ 6; y++) {
      gc.fillRange(y * ww + ww ~/ 6, y * ww + 5 * ww ~/ 6, _gcPrFgd);
    }
    // Python: gc[:H//20], gc[-H//20:] … — `-H//20` = (-H)//20, yani alt/sağ şerit ceil(H/20) kalınlığında.
    final top = hh ~/ 20, left = ww ~/ 20, bottom = (hh + 19) ~/ 20, right = (ww + 19) ~/ 20;
    for (var y = 0; y < hh; y++) {
      for (var x = 0; x < ww; x++) {
        if (y < top || y >= hh - bottom || x < left || x >= ww - right) gc[y * ww + x] = _gcBgd;
      }
    }
    return small2orig(_grabcut(small, gc, iters));
  }

  final p = plate.scaled(s);
  final innerM = ellipseMask(hh, ww, p, kRimIn), outerM = ellipseMask(hh, ww, p, kRimOut);
  final inner = List<bool>.generate(npx, (i) => innerM[i] > 0);
  final ring = List<bool>.generate(npx, (i) => outerM[i] > 0 && !inner[i]);
  final lab = _bytes(cv.cvtColor(small, cv.COLOR_BGR2Lab));
  final ref = _reference(lab, ring, inner);
  final tex = _localStd(lab, hh, ww);

  final (dC, tC) = _distThr(lab, ref, inner, kLWeight, kColorThrMin);
  final (dL, tL) = _distThr(lab, ref, inner, kLWeightLenient, kColorThrMinLenient);
  var platePx = 0;
  for (final v in inner) {
    if (v) platePx++;
  }
  platePx = math.max(platePx, 1);
  final m98 = ellipseMask(hh, ww, p, 0.98);

  Uint8List run(bool Function(int) fg, bool Function(int) sure) {
    final gc = Uint8List(npx); // GC_BGD = 0
    var anyFg = false;
    for (var i = 0; i < npx; i++) {
      if (m98[i] > 0) gc[i] = _gcPrBgd;
      if (inner[i] && fg(i)) {
        gc[i] = _gcPrFgd;
        anyFg = true;
      }
      if (inner[i] && sure(i)) gc[i] = _gcFgd;
      if (ring[i] && dC[i] < tC * 0.5) gc[i] = _gcBgd;
    }
    if (!anyFg) return Uint8List(npx);
    return _grabcut(small, gc, iters);
  }

  var m = run((i) => dC[i] > tC || (dL[i] > tL && tex[i] > kTexThr), (i) => dC[i] > 2 * tC);
  var sum = 0;
  for (final v in m) {
    sum += v;
  }
  if (sum < 0.01 * platePx) m = run((i) => dL[i] > tL, (i) => dL[i] > 2 * tL);
  return small2orig(m);
}

/// Tabak kenar halkasının Lab rengi (float32, kanal başına medyan); halka boşsa iç bölgenin ortalaması.
List<double> _reference(Uint8List lab, List<bool> ring, List<bool> inner) {
  final vals = <List<double>>[[], [], []];
  final useRing = ring.contains(true);
  for (var i = 0; i < ring.length; i++) {
    if (useRing ? ring[i] : inner[i]) {
      for (var ch = 0; ch < 3; ch++) {
        vals[ch].add(lab[i * 3 + ch].toDouble());
      }
    }
  }
  return [
    for (final v in vals)
      useRing ? _f32(_median(v)) : _f32(v.isEmpty ? double.nan : v.reduce((a, b) => a + b) / v.length),
  ];
}

/// Referans renge Lab uzaklığı (float32, Python'daki gibi) ve Otsu eşiği (iç bölgede), alt sınırla.
(Float32List, double) _distThr(Uint8List lab, List<double> ref, List<bool> inner, double lWeight, double floor) {
  final n = inner.length;
  final lw = _f32(lWeight);
  final d = Float32List(n);
  final dIn = <int>[];
  for (var i = 0; i < n; i++) {
    final x0 = _f32(_f32(lab[i * 3] - ref[0]) * lw);
    final x1 = _f32(lab[i * 3 + 1] - ref[1]);
    final x2 = _f32(lab[i * 3 + 2] - ref[2]);
    final sq = _f32(_f32(_f32(x0 * x0) + _f32(x1 * x1)) + _f32(x2 * x2));
    d[i] = math.sqrt(sq); // Float32List'e yazmak float32'ye yuvarlar
    if (inner[i]) dIn.add(d[i].clamp(0.0, 255.0).toInt());
  }
  if (dIn.isEmpty) dIn.add(0);
  final (t, _) = cv.threshold(
    cv.Mat.fromList(dIn.length, 1, cv.MatType.CV_8UC1, dIn),
    0,
    255,
    cv.THRESH_BINARY + cv.THRESH_OTSU,
  );
  return (d, math.max(t, floor));
}

/// L kanalının 7x7 yerel standart sapması (float32, cv.blur; Python `_local_std`).
Float32List _localStd(Uint8List lab, int hh, int ww) {
  final n = hh * ww;
  final g = Float32List(n), g2 = Float32List(n);
  for (var i = 0; i < n; i++) {
    final v = lab[i * 3].toDouble();
    g[i] = v;
    g2[i] = v * v;
  }
  final m = _floats(cv.blur(cv.Mat.fromList(hh, ww, cv.MatType.CV_32FC1, g), (7, 7)), n);
  final m2 = _floats(cv.blur(cv.Mat.fromList(hh, ww, cv.MatType.CV_32FC1, g2), (7, 7)), n);
  final out = Float32List(n);
  for (var i = 0; i < n; i++) {
    out[i] = math.sqrt(math.max(_f32(m2[i] - _f32(m[i] * m[i])), 0.0));
  }
  return out;
}

Uint8List _grabcut(cv.Mat small, Uint8List gc, int iters) {
  final hh = small.rows, ww = small.cols, npx = hh * ww;
  final gcMat = _mat8(hh, ww, gc);
  try {
    cv.grabCut(
      small,
      gcMat,
      cv.Rect(0, 0, 0, 0),
      cv.Mat.zeros(1, 65, cv.MatType.CV_64FC1),
      cv.Mat.zeros(1, 65, cv.MatType.CV_64FC1),
      iters,
      mode: cv.GC_INIT_WITH_MASK,
    );
  } on Exception {
    // Python'daki gibi: GrabCut başarısızsa (tek tür tohum) tohum maskesi olduğu gibi kullanılır.
  }
  final res = _bytes(gcMat);
  final bin = Uint8List(npx);
  for (var i = 0; i < npx; i++) {
    if (res[i] == _gcFgd || res[i] == _gcPrFgd) bin[i] = 1;
  }
  final opened = _open(_mat8(hh, ww, bin), 3);
  final m = _bytes(opened);
  final (n, cc, stats) = _components(opened);
  if (n > 1) {
    var big = 0;
    for (var i = 1; i < n; i++) {
      big = math.max(big, stats[i * 5 + _ccStatArea]);
    }
    for (var i = 1; i < n; i++) {
      if (stats[i * 5 + _ccStatArea] < 0.03 * big) {
        for (var p = 0; p < npx; p++) {
          if (cc[p] == i) m[p] = 0;
        }
      }
    }
  }
  return m;
}

// ---------------------------------------------------------------------------------------------------------------
// Yardımcılar

/// Dolu elips maskesi (1 içeride): piksel MERKEZİ elipsin içindeyse. Python `_ellipse_mask` ile aynı.
Uint8List ellipseMask(int hh, int ww, PlateEllipse e, [double scaleR = 1.0]) {
  final m = Uint8List(hh * ww);
  final w = math.max(e.w * scaleR, 1e-6), h = math.max(e.h * scaleR, 1e-6);
  final r = math.max(w, h);
  final x0 = math.max(0, (e.cx - r).floor()), x1 = math.min(ww, (e.cx + r).ceil() + 1);
  final y0 = math.max(0, (e.cy - r).floor()), y1 = math.min(hh, (e.cy + r).ceil() + 1);
  final ang = e.angle * (math.pi / 180);
  final c = math.cos(ang), s = math.sin(ang);
  for (var y = y0; y < y1; y++) {
    final dy = y - e.cy;
    for (var x = x0; x < x1; x++) {
      final dx = x - e.cx;
      final u = dx * c + dy * s, v = -dx * s + dy * c;
      final uu = u / w, vv = v / h;
      if (uu * uu + vv * vv <= 1.0) m[y * ww + x] = 1;
    }
  }
  return m;
}

/// Uzun kenar [side] olacak şekilde INTER_AREA ile küçültür (büyütmez). Boyut Python `round` gibi (yarıda çifte).
(cv.Mat, double) _resize(cv.Mat img, int side) {
  final h = img.rows, w = img.cols;
  final s = side / math.max(h, w);
  if (s >= 1) return (img, 1.0);
  return (cv.resize(img, (_pyRound(w * s), _pyRound(h * s)), interpolation: cv.INTER_AREA), s);
}

int _pyRound(double x) {
  final f = x.floor();
  final d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f.isEven ? f : f + 1;
}

cv.Mat _dilate(cv.Mat src, int k) =>
    cv.dilate(src, cv.getStructuringElement(cv.MORPH_RECT, (k, k)), borderValue: cv.morphologyDefaultBorderValue());

cv.Mat _open(cv.Mat src, int k) => cv.morphologyEx(
  src,
  cv.MORPH_OPEN,
  cv.getStructuringElement(cv.MORPH_RECT, (k, k)),
  borderValue: cv.morphologyDefaultBorderValue(),
);

/// (bileşen sayısı, etiketler H*W, istatistikler n*5) — 8-komşuluk, Python varsayılanı.
(int, Int32List, Int32List) _components(cv.Mat bin) {
  final labels = cv.Mat.empty(), stats = cv.Mat.empty(), centroids = cv.Mat.empty();
  final n = cv.connectedComponentsWithStats(bin, labels, stats, centroids, 8, _cv32S, cv.CCL_DEFAULT);
  return (n, _ints(labels, bin.rows * bin.cols), _ints(stats, n * 5));
}

cv.Mat _mat8(int rows, int cols, Uint8List data) => cv.Mat.fromList(rows, cols, cv.MatType.CV_8UC1, data);

/// Mat'in baytlarının Dart'a KOPYASI (Mat serbest kalsa da geçerli).
Uint8List _bytes(cv.Mat m) => Uint8List.fromList(m.data);

Int32List _ints(cv.Mat m, int n) {
  final d = m.data;
  return Int32List.fromList(d.buffer.asInt32List(d.offsetInBytes, n));
}

Float32List _floats(cv.Mat m, int n) {
  final d = m.data;
  return Float32List.fromList(d.buffer.asFloat32List(d.offsetInBytes, n));
}

double _medianU8(Uint8List v) {
  final hist = List<int>.filled(256, 0);
  for (final x in v) {
    hist[x]++;
  }
  int at(int k) {
    var acc = 0;
    for (var i = 0; i < 256; i++) {
      acc += hist[i];
      if (acc > k) return i;
    }
    return 255;
  }

  final n = v.length;
  return n.isOdd ? at(n ~/ 2).toDouble() : (at(n ~/ 2 - 1) + at(n ~/ 2)) / 2;
}

double _median(List<double> v) {
  final s = [...v]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2;
}

final _f32buf = Float32List(1);

/// float32'ye yuvarlar (Python tarafı bu adımları float32 numpy dizileriyle yapıyor).
double _f32(double x) {
  _f32buf[0] = x;
  return _f32buf[0];
}
