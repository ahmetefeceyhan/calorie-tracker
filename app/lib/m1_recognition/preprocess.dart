import 'dart:io';
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// M1 girdisi — contracts/preprocessing.json (v2). Python karşılığı: ml/src/kalori/m1_recognition/common.py::resize224.
///
/// EXIF yönü → tüm görüntü 224x224, kutu ortalaması (average), kırpma yok → RGB [0,1], NHWC float32.
/// Normalizasyon, temperature ve softmax .tflite grafının içinde; burada YAPILMAZ.
/// Golden: contracts/examples/m1_preprocess_golden.json (test/m1_recognition/preprocess_golden_test.dart).
const int kM1InputSize = 224;

Float32List preprocessForM1(img.Image image) {
  final oriented = img.bakeOrientation(image);
  final rgb = oriented.format == img.Format.uint8 && oriented.numChannels == 3
      ? oriented
      : oriented.convert(format: img.Format.uint8, numChannels: 3);
  final r = img.copyResize(
    rgb,
    width: kM1InputSize,
    height: kM1InputSize,
    interpolation: img.Interpolation.average,
  );
  final out = Float32List(kM1InputSize * kM1InputSize * 3);
  var i = 0;
  for (var y = 0; y < kM1InputSize; y++) {
    for (var x = 0; x < kM1InputSize; x++) {
      final p = r.getPixel(x, y);
      out[i++] = p.r / 255.0;
      out[i++] = p.g / 255.0;
      out[i++] = p.b / 255.0;
    }
  }
  return out;
}

/// Dosyadan oku + çöz + ön işle. Ayrı isolate'te çağrılır (12 MP JPEG'i çözmek ana iş parçacığını dondurur).
Float32List preprocessFileForM1(String path) {
  final image = img.decodeImage(File(path).readAsBytesSync());
  if (image == null) throw FormatException('Görüntü çözülemedi: $path');
  return preprocessForM1(image);
}
