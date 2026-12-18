import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

/// Yedek dosyasını cihazdan çıkarma / geri alma. Testlerde sahtesi kullanılır.
abstract interface class BackupIO {
  /// [content]'i [fileName] adıyla kullanıcıya verir (paylaşım menüsü: Dosyalar'a kaydet, e-posta…).
  Future<void> share(String fileName, String content);

  /// Kullanıcının seçtiği JSON dosyasının içeriği; vazgeçerse null.
  Future<String?> pickJson();
}

class PlatformBackupIO implements BackupIO {
  const PlatformBackupIO();

  @override
  Future<void> share(String fileName, String content) async {
    final file = File(p.join((await getTemporaryDirectory()).path, fileName));
    await file.writeAsString(content);
    await SharePlus.instance.share(ShareParams(files: [XFile(file.path, mimeType: 'application/json')]));
  }

  @override
  Future<String?> pickJson() async {
    final files = await FilePicker.pickFiles(type: FileType.custom, allowedExtensions: ['json']);
    if (files.isEmpty) return null;
    return utf8.decode(await files.single.readAsBytes());
  }
}
