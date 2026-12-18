import 'dart:async';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import 'model_manifest.dart';

/// Model dosyalarını indirir ve SHA-256 ile doğrular. Dosyalar `<dir>/<file>`'a yazılır.
///
/// - İndirme önce `<file>.part`'a yapılır; özet tutarsa adı değiştirilir. Yarım ya da bozuk dosya asla
///   asıl adla kalmaz.
/// - Doğrulanmış dosyanın yanına `<file>.sha256` yazılır. Açılışta yüzlerce MB'lık dosyanın özeti yeniden
///   hesaplanmaz: boyut ve bu not tutarsa dosya hazır sayılır.
class ModelDownloader {
  final Directory dir;
  final http.Client client;

  ModelDownloader(this.dir, {http.Client? client}) : client = client ?? http.Client();

  File fileFor(ModelSpec m) => File(p.join(dir.path, m.file));
  File _note(ModelSpec m) => File('${fileFor(m).path}.sha256');

  /// Dosya var, boyutu doğru ve daha önce bu özetle doğrulanmışsa true.
  Future<bool> isReady(ModelSpec m) async {
    final f = fileFor(m), note = _note(m);
    if (!await f.exists() || !await note.exists()) return false;
    return await f.length() == m.bytes && (await note.readAsString()).trim() == m.sha256;
  }

  /// İndirir ve doğrular. [onProgress] 0..1 arası. Özet tutmazsa [ModelDownloadException] fırlatır ve dosya silinir.
  Future<File> download(ModelSpec m, {void Function(double)? onProgress}) async {
    await dir.create(recursive: true);
    final part = File('${fileFor(m).path}.part');
    final res = await client.send(http.Request('GET', Uri.parse(m.url)));
    if (res.statusCode != 200) {
      throw ModelDownloadException('${m.title}: sunucu ${res.statusCode} döndü');
    }
    final total = res.contentLength ?? m.bytes;
    final sink = part.openWrite();
    final digestSink = _DigestSink();
    final hasher = sha256.startChunkedConversion(digestSink);
    var received = 0;
    try {
      await for (final chunk in res.stream) {
        sink.add(chunk);
        hasher.add(chunk);
        received += chunk.length;
        if (total > 0) onProgress?.call((received / total).clamp(0, 1).toDouble());
      }
    } on Object catch (e) {
      await sink.close();
      await _delete(part);
      throw ModelDownloadException('${m.title}: bağlantı koptu ($e)');
    }
    await sink.close();
    hasher.close();
    final got = digestSink.value.toString();
    if (got != m.sha256 || received != m.bytes) {
      await _delete(part);
      throw ModelDownloadException('${m.title}: dosya doğrulanamadı (SHA-256 ya da boyut tutmuyor)');
    }
    final f = await part.rename(fileFor(m).path);
    await _note(m).writeAsString(m.sha256);
    return f;
  }

  static Future<void> _delete(File f) async {
    if (await f.exists()) await f.delete();
  }
}

/// Uygulama destek klasöründeki `models/` (yedeklenmez; kullanıcı dosyası değil).
Future<Directory> modelsDirectory() async => Directory(p.join((await getApplicationSupportDirectory()).path, 'models'));

class ModelDownloadException implements Exception {
  final String message;
  const ModelDownloadException(this.message);
  @override
  String toString() => message;
}

class _DigestSink implements Sink<Digest> {
  late Digest value;
  @override
  void add(Digest data) => value = data;
  @override
  void close() {}
}
