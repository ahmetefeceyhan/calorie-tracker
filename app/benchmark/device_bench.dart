// #5 — Cihazda hız ve bellek denemesi: M1 (SigLIP2 dyn8), M2 geometri, M2 + derinlik (#35).
//
// Telefonu bağla, app/ klasöründe:
//   flutter run --profile -t benchmark/device_bench.dart -d <cihaz>
// (--profile: sürüm derlemesine yakın hız; Android'de profile manifesti internet izni verir, modeller indirilir.)
// Ekranda "Galeriden foto" ile gerçek bir yemek fotoğrafı seç (yoksa 12 MP sentetik görüntü kullanılır), "Çalıştır".
// Sonuç ekranda ve konsolda; "Kopyala" ile panoya alınır → docs/rapor/04-m1-tanima.md risk tablosu.
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:kalori_ajan/m1_recognition/classifier.dart';
import 'package:kalori_ajan/m2_geometry/depth.dart';
import 'package:kalori_ajan/m2_geometry/geometry.dart';
import 'package:kalori_ajan/m7_app/models/model_downloader.dart';
import 'package:kalori_ajan/m7_app/models/model_manifest.dart';
import 'package:material_ui/material_ui.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

/// Manifestte henüz yoksa (A ekleyene kadar) derinlik modeli buradan indirilir: release m2-depth-v1.
const _depthFallback = ModelSpec(
  id: 'm2_depth',
  file: 'm2_depth_dyn8.tflite',
  url: 'https://github.com/ahmetefeceyhan/calorie-tracker/releases/download/m2-depth-v1/m2_depth_dyn8.tflite',
  sha256: '63775bab0ca1e5d7255f7099b074ee9efcbe6556a63548b2a50163929a41564f',
  bytes: 27883672,
  title: 'Derinlik (porsiyon hacmi)',
  required: false,
);

const _warmup = 2;
const _runs = 10;

void main() => runApp(const MaterialApp(home: BenchPage()));

class BenchPage extends StatefulWidget {
  const BenchPage({super.key});

  @override
  State<BenchPage> createState() => _BenchPageState();
}

class _BenchPageState extends State<BenchPage> {
  String? _photo;
  bool _busy = false;
  final _log = StringBuffer();

  void _say(String s) {
    // ignore: avoid_print
    print(s);
    setState(() => _log.writeln(s));
  }

  Future<void> _pick() async {
    final x = await ImagePicker().pickImage(source: ImageSource.gallery);
    if (x != null) setState(() => _photo = x.path);
  }

  Future<void> _run() async {
    setState(() {
      _busy = true;
      _log.clear();
    });
    try {
      await _bench();
    } on Object catch (e, st) {
      _say('HATA: $e\n$st');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _bench() async {
    _say('# #5 cihaz denemesi');
    _say(
      'cihaz: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}, ${Platform.numberOfProcessors} çekirdek',
    );
    _say('RSS başlangıç: ${_mb(ProcessInfo.currentRss)}');

    // Modeller
    final manifest = await ModelManifest.load(rootBundle);
    final m1Spec = manifest.models.firstWhere((m) => m.id == 'm1_classifier');
    final depthSpec = manifest.models.where((m) => m.id == 'm2_depth').firstOrNull ?? _depthFallback;
    final dl = ModelDownloader(await modelsDirectory());
    for (final m in [m1Spec, depthSpec]) {
      if (!await dl.isReady(m)) {
        _say('indiriliyor: ${m.file} (${_mb(m.bytes)})…');
        await dl.download(m);
      }
    }
    final m1File = dl.fileFor(m1Spec), depthFile = dl.fileFor(depthSpec);

    // Fotoğraf
    final path = _photo ?? await _syntheticPhoto();
    final dims = cv.imread(path, flags: cv.IMREAD_COLOR);
    _say('foto: ${_photo == null ? 'sentetik' : 'galeri'} ${dims.cols}×${dims.rows}');
    _say('');
    _say('| adım | medyan ms | p90 ms | min ms |');
    _say('|---|---|---|---|');

    // M1: uçtan uca (dosya okuma + ön işleme + çıkarım) ve yalnız çıkarım
    final clf = LiteRtFoodClassifier(modelFile: m1File);
    await clf.load();
    final inferMs = <double>[];
    final m1 = await _time(() async {
      final o = await clf.classify(path);
      inferMs.add(o.latencyMs ?? double.nan); // ClassifierOutput.latencyMs isteğe bağlı
    });
    _row('M1 uçtan uca', m1);
    _row('M1 yalnız çıkarım', inferMs.sublist(_warmup));
    _say('RSS M1 sonrası: ${_mb(ProcessInfo.currentRss)}');

    // M2: derinliksiz ve derinlikli (OpenCvGeometryEstimator, arka plan isolate'i; model her ölçümde açılır)
    const geo = OpenCvGeometryEstimator();
    _row('M2 geometri', await _time(() => geo.measure(path, plateDiameterCm: 26)));
    final geoD = OpenCvGeometryEstimator(depthModelPath: depthFile.path);
    var vol = 'null';
    _row(
      'M2 + derinlik',
      await _time(() async {
        final f = await geoD.measure(path, plateDiameterCm: 26);
        vol = '${f.plateFound ? 'tabak var' : 'tabak yok'}, log_volume_ratio=${f.logVolumeRatio}';
      }),
    );

    // Derinlik modeli tek başına (ana isolate, model bir kez açılır): 640 px görüntü
    final s = 640 / math.max(dims.rows, dims.cols);
    final small = s < 1
        ? cv.resize(dims, ((dims.cols * s).round(), (dims.rows * s).round()), interpolation: cv.INTER_AREA)
        : dims;
    final dm = LiteRtDepthModel(depthFile);
    _row('derinlik modeli (yalnız)', await _time(() async => dm.estimate(small)));
    dm.close();
    clf.close();

    _say('');
    _say('M2 + derinlik sonucu: $vol');
    _say('RSS son: ${_mb(ProcessInfo.currentRss)}, en yüksek: ${_mb(ProcessInfo.maxRss)}');
    _say('model boyutları: M1 ${_mb(await m1File.length())}, derinlik ${_mb(await depthFile.length())}');
  }

  /// [_warmup] ısınma + [_runs] ölçüm; ölçülen süreler (ms).
  Future<List<double>> _time(Future<void> Function() f) async {
    final out = <double>[];
    for (var i = 0; i < _warmup + _runs; i++) {
      final sw = Stopwatch()..start();
      await f();
      sw.stop();
      if (i >= _warmup) out.add(sw.elapsedMicroseconds / 1000);
    }
    return out;
  }

  void _row(String name, List<double> ms) {
    final s = [...ms.where((x) => x.isFinite)]..sort();
    if (s.isEmpty) return _say('| $name | – | – | – |');
    double q(double p) => s[((s.length - 1) * p).round()];
    _say('| $name | ${q(0.5).toStringAsFixed(0)} | ${q(0.9).toStringAsFixed(0)} | ${s.first.toStringAsFixed(0)} |');
  }

  static String _mb(int bytes) => '${(bytes / (1024 * 1024)).toStringAsFixed(1)} MB';

  /// Galeriden seçilmezse: 4032×3024 (12 MP) JPEG, ortada beyaz tabak ve üstünde yemek lekesi.
  static Future<String> _syntheticPhoto() async {
    final f = File(p.join((await getTemporaryDirectory()).path, 'bench_12mp.jpg'));
    if (await f.exists()) return f.path;
    final im = img.Image(width: 4032, height: 3024);
    img.fill(im, color: img.ColorRgb8(120, 85, 60));
    img.fillCircle(im, x: 2016, y: 1512, radius: 1100, color: img.ColorRgb8(240, 240, 235));
    img.fillCircle(im, x: 1900, y: 1450, radius: 550, color: img.ColorRgb8(200, 140, 40));
    await f.writeAsBytes(img.encodeJpg(im, quality: 90));
    return f.path;
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('#5 cihaz denemesi')),
    body: Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            spacing: 8,
            children: [
              OutlinedButton(onPressed: _busy ? null : _pick, child: const Text('Galeriden foto')),
              FilledButton(onPressed: _busy ? null : _run, child: Text(_busy ? 'Çalışıyor…' : 'Çalıştır')),
              OutlinedButton(
                onPressed: _log.isEmpty ? null : () => Clipboard.setData(ClipboardData(text: _log.toString())),
                child: const Text('Kopyala'),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(_photo == null ? 'foto: sentetik 12 MP' : 'foto: ${p.basename(_photo!)}'),
          const Divider(),
          Expanded(
            child: SingleChildScrollView(
              child: SelectableText(_log.toString(), style: const TextStyle(fontFamily: 'monospace', fontSize: 12)),
            ),
          ),
        ],
      ),
    ),
  );
}
