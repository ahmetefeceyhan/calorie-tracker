import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m2_geometry/plate_split.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:path/path.dart' as p;

/// #36: üç kaplı golden sahnesi üç kırpmaya bölünür; tek tabaklı sahne bölünmez.
void main() {
  const dir = '../contracts/examples';
  final golden = jsonDecode(File('$dir/m2_geometry_golden.json').readAsStringSync()) as Map<String, dynamic>;
  final multi = (golden['cases'] as List).cast<Map<String, dynamic>>().firstWhere(
    (c) => c['image'] == 'm2_scene_multi.png',
  );
  final expPlates = ((multi['expected'] as Map<String, dynamic>)['plates'] as List).cast<Map<String, dynamic>>();

  late Directory tmp;
  setUp(() => tmp = Directory.systemTemp.createTempSync('kap'));
  tearDown(() => tmp.deleteSync(recursive: true));

  String copy(String name) => File('$dir/$name').copySync(p.join(tmp.path, name)).path;

  test('kutular Python plate_box ile aynı (±3 px)', () {
    final boxes = splitBoxes(cv.imread('$dir/m2_scene_multi.png', flags: cv.IMREAD_COLOR));
    expect(boxes, hasLength(expPlates.length));
    for (var i = 0; i < boxes.length; i++) {
      final w = (expPlates[i]['box'] as List).cast<num>();
      final g = [boxes[i].$1, boxes[i].$2, boxes[i].$3, boxes[i].$4];
      for (var k = 0; k < 4; k++) {
        expect((g[k] - w[k]).abs(), lessThanOrEqualTo(3), reason: 'kap $i kutu $k');
      }
    }
  });

  test('üç kap → üç kırpma dosyası, her biri kendi kutusu boyutunda', () async {
    final crops = await const OpenCvPlateSplitter().split(copy('m2_scene_multi.png'));
    expect(crops.map(p.basename), ['m2_scene_multi_kap1.jpg', 'm2_scene_multi_kap2.jpg', 'm2_scene_multi_kap3.jpg']);
    for (var i = 0; i < crops.length; i++) {
      final m = cv.imread(crops[i], flags: cv.IMREAD_COLOR);
      final w = (expPlates[i]['box'] as List).cast<num>();
      expect(m.cols, closeTo(w[2] - w[0], 6));
      expect(m.rows, closeTo(w[3] - w[1], 6));
    }
  });

  test('tek tabak ya da tabaksız → bölünmez, dosya yazılmaz', () async {
    for (final name in ['m2_scene_plate.png', 'm2_scene_none.png']) {
      expect(await const OpenCvPlateSplitter().split(copy(name)), isEmpty, reason: name);
    }
    expect(tmp.listSync().where((f) => f.path.contains('_kap')), isEmpty);
  });

  test('okunamayan dosya → boş liste, hata yok', () async {
    expect(await const OpenCvPlateSplitter().split(p.join(tmp.path, 'yok.jpg')), isEmpty);
  });
}
