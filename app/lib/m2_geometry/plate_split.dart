// M2 — #36: fotoğraftaki ayrı kapları ayrı fotoğraflara böler (Python `select_plates` + `plate_box`).
import 'dart:isolate';

import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:path/path.dart' as p;

import '../core/ports.dart';
import 'geometry.dart';

/// Her kap, elipsini saran kutuyla (çapın %8'i pay) kırpılıp fotoğrafın yanına `<ad>_kap<i>.jpg` olarak yazılır.
/// Kırpılan fotoğrafta o kap baskın olduğu için M1 ve M2 onu tek tabaklı fotoğraf gibi işler.
class OpenCvPlateSplitter implements PlateSplitter {
  const OpenCvPlateSplitter();

  @override
  Future<List<String>> split(String imagePath) => Isolate.run(() {
    try {
      final img = cv.imread(imagePath, flags: cv.IMREAD_COLOR);
      if (img.isEmpty) return const <String>[];
      final boxes = splitBoxes(img);
      if (boxes.length < 2) return const <String>[];
      final dir = p.dirname(imagePath), stem = p.basenameWithoutExtension(imagePath);
      return [for (var i = 0; i < boxes.length; i++) _write(img, boxes[i], p.join(dir, '${stem}_kap${i + 1}.jpg'))];
    } on Object {
      return const <String>[]; // bölünemiyorsa fotoğraf tek öğün olarak devam eder
    }
  });

  static String _write(cv.Mat img, (int, int, int, int) b, String path) {
    final (x0, y0, x1, y1) = b;
    final crop = img.region(cv.Rect(x0, y0, x1 - x0, y1 - y0));
    cv.imwrite(path, crop, params: cv.VecI32.fromList([cv.IMWRITE_JPEG_QUALITY, 92]));
    return path;
  }
}

/// Ayrı kapların kırpma kutuları (ilki ana tabak). Tek kap ya da hiç yoksa 0–1 öğe.
List<(int, int, int, int)> splitBoxes(cv.Mat bgr) => [
  for (final e in selectPlates(findPlates(bgr))) plateBox(e, bgr.rows, bgr.cols),
];
