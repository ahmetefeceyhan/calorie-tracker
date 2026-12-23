import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:kalori_ajan/m7_app/models/model_downloader.dart';
import 'package:kalori_ajan/m7_app/models/model_manifest.dart';
import 'package:kalori_ajan/m7_app/screens/model_download_screen.dart';
import 'package:material_ui/material_ui.dart';

final _body = utf8.encode('model ağırlıkları ' * 1000);

ModelSpec _spec(String id, {bool required = true, List<int>? body, String? sha}) => ModelSpec(
  id: id,
  file: '$id.bin',
  url: 'https://example.invalid/$id.bin',
  sha256: sha ?? sha256.convert(body ?? _body).toString(),
  bytes: (body ?? _body).length,
  title: id,
  required: required,
);

/// URL'ye göre içerik döner; [fail] içindeki id'ler 500 verir; [corrupt] içindekiler bozuk içerik.
MockClient _server({Set<String> fail = const {}, Set<String> corrupt = const {}, List<String>? log}) =>
    MockClient.streaming((req, _) async {
      final id = req.url.pathSegments.last.replaceAll('.bin', '');
      log?.add(id);
      if (fail.contains(id)) return http.StreamedResponse(const Stream.empty(), 500);
      final bytes = corrupt.contains(id) ? [..._body.take(_body.length - 1), 0] : _body;
      // Parça parça gönder: ilerleme çağrıları görülsün.
      return http.StreamedResponse(
        Stream.fromIterable([
          for (var i = 0; i < bytes.length; i += 4096) bytes.sublist(i, (i + 4096).clamp(0, bytes.length)),
        ]),
        200,
        contentLength: bytes.length,
      );
    });

void main() {
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('models'));
  tearDown(() => dir.deleteSync(recursive: true));

  group('indirici', () {
    test('indirir, doğrular, hazır sayar; ilerleme 1\'e ulaşır', () async {
      final d = ModelDownloader(dir, client: _server());
      final m = _spec('m1');
      expect(await d.isReady(m), isFalse);
      final progress = <double>[];
      final f = await d.download(m, onProgress: progress.add);
      expect(await f.readAsBytes(), _body);
      expect(progress.length, greaterThan(1));
      expect(progress.last, 1);
      expect(await d.isReady(m), isTrue);
      expect(File('${f.path}.part').existsSync(), isFalse);
    });

    test('özet tutmazsa hata; yarım dosya asıl adla kalmaz', () async {
      final d = ModelDownloader(dir, client: _server(corrupt: {'m1'}));
      final m = _spec('m1');
      await expectLater(d.download(m), throwsA(isA<ModelDownloadException>()));
      expect(d.fileFor(m).existsSync(), isFalse);
      expect(File('${d.fileFor(m).path}.part').existsSync(), isFalse);
      expect(await d.isReady(m), isFalse);
    });

    test('sunucu hatası anlaşılır mesaj verir', () async {
      final d = ModelDownloader(dir, client: _server(fail: {'m1'}));
      await expectLater(
        d.download(_spec('m1')),
        throwsA(isA<ModelDownloadException>().having((e) => e.message, 'message', contains('500'))),
      );
    });

    test('dosya sonradan değişirse (boyut ya da yeni sürüm özeti) hazır sayılmaz', () async {
      final d = ModelDownloader(dir, client: _server());
      final m = _spec('m1');
      await d.download(m);
      expect(await d.isReady(_spec('m1', sha: 'a' * 64)), isFalse, reason: 'yeni sürüm → yeniden indir');
      await d.fileFor(m).writeAsBytes([1, 2, 3]);
      expect(await d.isReady(m), isFalse);
    });

    test('manifest: sha256 ve https zorunlu; boş liste geçerli', () {
      expect(ModelManifest.parse('{"schema_version":1,"models":[]}').models, isEmpty);
      String one(String sha, String url) =>
          '{"schema_version":1,"models":[{"id":"x","file":"x","url":"$url","sha256":"$sha","bytes":1}]}';
      expect(ModelManifest.parse(one('A' * 64, 'https://a/b')).models.single.sha256, 'a' * 64);
      expect(() => ModelManifest.parse(one('abc', 'https://a/b')), throwsFormatException);
      expect(() => ModelManifest.parse(one('a' * 64, 'http://a/b')), throwsFormatException);
    });

    test('uygulamadaki manifest geçerli', () async {
      ModelManifest.parse(await File('assets/models/manifest.json').readAsString());
    });
  });

  group('ekran', () {
    Future<List<String>> open(
      WidgetTester tester,
      List<ModelSpec> models,
      http.Client client,
      VoidCallback onDone,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: ModelDownloadScreen(
            models: models,
            downloader: ModelDownloader(dir, client: client),
            onDone: onDone,
          ),
        ),
      );
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 50)));
      await tester.pump();
      return [];
    }

    /// Gerçek dosya işlemleri sahte zamanda ilerlemez: gerçek zamanda bekleyip kare çiz. Sabit süre yerine [until]
    /// sağlanana kadar (en fazla ~5 sn): tüm testler birlikte koşarken Windows'ta indirme daha uzun sürebiliyor.
    Future<void> tapDownload(WidgetTester tester, bool Function() until) async {
      await tester.tap(find.byKey(ModelDownloadScreen.downloadKey));
      for (var i = 0; i < 250 && !until(); i++) {
        await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 20)));
        await tester.pump();
      }
    }

    bool shown(String text, {bool contains = false}) =>
        (contains ? find.textContaining(text) : find.text(text)).evaluate().isNotEmpty;

    testWidgets('indir → hepsi hazır → onDone', (tester) async {
      var done = 0;
      await open(tester, [_spec('m1'), _spec('llm', required: false)], _server(), () => done++);
      expect(find.byKey(ModelDownloadScreen.continueKey), findsNothing, reason: 'zorunlu model inmeden devam yok');
      await tapDownload(tester, () => done == 1);
      expect(done, 1);
    });

    testWidgets('dil modeli inemezse: yeniden dene + dil modeli olmadan devam', (tester) async {
      var done = 0;
      final log = <String>[];
      await open(tester, [_spec('llm', required: false), _spec('m1')], _server(fail: {'llm'}, log: log), () => done++);
      await tapDownload(tester, () => shown('Yeniden dene'));
      expect(log, ['m1', 'llm'], reason: 'zorunlu model önce');
      expect(done, 0);
      expect(find.text('Yeniden dene'), findsOneWidget);
      expect(find.textContaining('500'), findsOneWidget);
      await tester.tap(find.text('İsteğe bağlı modeller olmadan devam et'));
      expect(done, 1);
    });

    testWidgets('zorunlu model bozuksa devam edilemez', (tester) async {
      await open(tester, [_spec('m1')], _server(corrupt: {'m1'}), () {});
      await tapDownload(tester, () => shown('Yeniden dene'));
      expect(find.textContaining('doğrulanamadı'), findsOneWidget);
      expect(find.byKey(ModelDownloadScreen.continueKey), findsNothing);
      expect(find.text('Yeniden dene'), findsOneWidget);
    });
  });
}
