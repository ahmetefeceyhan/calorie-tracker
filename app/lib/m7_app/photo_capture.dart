import 'dart:io';

import 'package:image_picker/image_picker.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

enum PhotoOrigin { camera, gallery }

/// Fotoğrafı alır ve uygulamanın kendi klasörüne kaydeder. Testlerde sahtesi kullanılır.
abstract interface class PhotoCapture {
  /// Kaydedilen dosyanın yolu; kullanıcı vazgeçerse null.
  Future<String?> capture(PhotoOrigin origin);
}

/// `image_picker` ile sistem kamerası / galeri. Seçilen dosya `<belgeler>/photos/` altına kopyalanır:
/// galerideki asıl dosya silinse ya da geçici kamera dosyası temizlense de öğünün fotoğrafı kalır
/// (M3 güncellemesi ve dışa aktarma bu yolu kullanır).
class ImagePickerCapture implements PhotoCapture {
  final ImagePicker _picker;
  final Future<Directory> Function() _photosDir;

  ImagePickerCapture({ImagePicker? picker, Future<Directory> Function()? photosDir})
    : _picker = picker ?? ImagePicker(),
      _photosDir = photosDir ?? _defaultPhotosDir;

  static Future<Directory> _defaultPhotosDir() async =>
      Directory(p.join((await getApplicationDocumentsDirectory()).path, 'photos'));

  /// Sınıflandırıcı 224 piksellik girdi alır; 1600 piksel geometri (tabak elipsi) için yeterli, dosyayı küçük tutar.
  static const maxSidePx = 1600.0;

  @override
  Future<String?> capture(PhotoOrigin origin) async {
    final picked = await _picker.pickImage(
      source: origin == PhotoOrigin.camera ? ImageSource.camera : ImageSource.gallery,
      maxWidth: maxSidePx,
      maxHeight: maxSidePx,
      imageQuality: 90,
    );
    if (picked == null) return null;
    final dir = await _photosDir();
    await dir.create(recursive: true);
    final ext = p.extension(picked.path).isEmpty ? '.jpg' : p.extension(picked.path);
    final dest = p.join(dir.path, '${DateTime.now().microsecondsSinceEpoch}$ext');
    await picked.saveTo(dest);
    return dest;
  }
}
