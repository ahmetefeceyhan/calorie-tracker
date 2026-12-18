import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:kalori_ajan/m1_recognition/preprocess.dart';

/// Dart ön işlemesi, eğitimde kullanılan Python'unkiyle (PIL Image.BOX) aynı sonucu vermeli.
/// Kırılırsa sınıflandırıcı telefonda SESSİZCE daha kötü çalışır. Golden'ı üreten: ml/tests/test_m1_preprocess.py
void main() {
  test('M1 ön işleme Python golden ile uyuşuyor', () {
    const dir = '../contracts/examples';
    final g = jsonDecode(File('$dir/m1_preprocess_golden.json').readAsStringSync()) as Map<String, dynamic>;
    final image = img.decodePng(File('$dir/${g['input_png'] as String}').readAsBytesSync())!;
    final x = preprocessForM1(image);
    expect(x.length, kM1InputSize * kM1InputSize * 3);

    final mean = [0.0, 0.0, 0.0];
    for (var i = 0; i < x.length; i++) {
      mean[i % 3] += x[i];
    }
    final n = kM1InputSize * kM1InputSize;
    final want = (g['channel_mean'] as List).cast<num>();
    for (var c = 0; c < 3; c++) {
      expect(mean[c] / n, closeTo(want[c].toDouble(), 0.01), reason: 'kanal $c ortalaması');
    }
    for (final s in (g['samples'] as List).cast<Map<String, dynamic>>()) {
      final base = ((s['y'] as int) * kM1InputSize + (s['x'] as int)) * 3;
      final rgb = (s['rgb'] as List).cast<num>();
      for (var c = 0; c < 3; c++) {
        // Kutu sınırları kütüphaneler arasında biraz farklı; Python tarafında ölçülen en büyük fark < 0.02.
        expect(x[base + c], closeTo(rgb[c].toDouble(), 0.03), reason: 'piksel (${s['y']},${s['x']}) kanal $c');
      }
    }
  });

  test('EXIF yönü uygulanır ve alfa kanalı atılır', () {
    final rgba = img.Image(width: 40, height: 20, numChannels: 4);
    img.fill(rgba, color: img.ColorRgba8(255, 0, 0, 128));
    final x = preprocessForM1(rgba);
    expect(x.length, kM1InputSize * kM1InputSize * 3);
    expect(x[0], closeTo(1.0, 1e-6));
    expect(x[1], closeTo(0.0, 1e-6));
  });
}
