import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/core/ports.dart';
import 'package:kalori_ajan/m5_agent/llm_agent.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';
import 'package:kalori_ajan/m7_app/app.dart';
import 'package:kalori_ajan/m7_app/class_names.dart';
import 'package:kalori_ajan/m7_app/photo_capture.dart';
import 'package:kalori_ajan/m7_app/screens/camera_screen.dart';
import 'package:kalori_ajan/m7_app/screens/dialogs.dart';
import 'package:kalori_ajan/m7_app/screens/result_screen.dart';
import 'package:kalori_ajan/m7_app/screens/slider_screen.dart';
import 'package:material_ui/material_ui.dart';

/// Kamera yerine sabit bir yol döner (dosya yok: sonuç ekranı yer tutucu gösterir).
class FakeCapture implements PhotoCapture {
  final String? path;
  final origins = <PhotoOrigin>[];
  FakeCapture([this.path = '/yok/tabak.jpg']);

  @override
  Future<String?> capture(PhotoOrigin origin) async {
    origins.add(origin);
    return path;
  }
}

/// #36: fotoğrafı sabit kırpmalara "böler" (isolate yok: widget testinin sahte saatinde çalışır).
class FakeSplitter implements PlateSplitter {
  final List<String> crops;
  const FakeSplitter(this.crops);

  @override
  Future<List<String>> split(String imagePath) async => crops;
}

void main() {
  late AppServices services;
  const names = ClassNames(['A', 'B', 'C', 'Kuru fasulye', 'D', 'E', 'F', 'Pilav']);

  setUp(() async => services = await bootstrap());

  Future<void> open(WidgetTester tester, PhotoCapture capture) async {
    await tester.pumpWidget(KaloriApp(services: services, names: names, capture: capture));
    await tester.tap(find.byKey(CameraScreen.cameraKey));
    await tester.pumpAndSettle();
  }

  // Sahte sınıflandırıcı: top-1 = 3 (0.62) < 0.85 → kural politikası top-k sorar.
  testWidgets('fotoğraf → top-k çipleri → seçim → slider → öğün kaydedilir', (tester) async {
    final capture = FakeCapture();
    await open(tester, capture);

    expect(capture.origins, [PhotoOrigin.camera]);
    expect(find.byType(ResultScreen), findsOneWidget);
    expect(find.text('Kuru fasulye'), findsOneWidget);
    expect(find.text('Pilav'), findsOneWidget);
    expect(find.text('Sınıf 12'), findsOneWidget); // adı listede olmayan sınıf
    expect(find.text('62'), findsOneWidget); // güven yüzdesi

    await tester.tap(find.byKey(ResultScreen.chipKey(7)));
    await tester.pumpAndSettle();
    // Sahte posterior: log_std 0.2 ≥ 0.10 → geniş slider.
    expect(find.byType(SliderScreen), findsOneWidget);
    expect(find.text('250 g'), findsOneWidget);

    await tester.tap(find.byKey(SliderScreen.saveKey));
    await tester.pumpAndSettle();

    final meals = await services.meals.all();
    expect(meals, hasLength(1));
    final m = meals.single;
    expect(m.classId, 7);
    expect(m.classCorrected, isTrue);
    expect(m.grams, 250);
    expect(m.labelType, LabelType.sliderUntouched);
    expect(m.photoPath, '/yok/tabak.jpg');
    expect(m.nutrition.kcal, closeTo(375, 1e-9)); // 150 kcal/100 g × 2.5
    expect(find.byType(CameraScreen), findsOneWidget);
    expect(find.text('Pilav · 250 g · 375 kcal kaydedildi'), findsOneWidget);
  });

  testWidgets('slider oynatılırsa etiket slider_moved', (tester) async {
    await open(tester, FakeCapture());
    await tester.tap(find.byKey(ResultScreen.chipKey(3)));
    await tester.pumpAndSettle();
    await tester.drag(find.byType(Slider), const Offset(60, 0));
    await tester.tap(find.byKey(SliderScreen.saveKey));
    await tester.pumpAndSettle();

    final m = (await services.meals.all()).single;
    expect(m.labelType, LabelType.sliderMoved);
    expect(m.grams, isNot(250));
    expect(m.classCorrected, isFalse);
  });

  testWidgets('"Hiçbiri" serbest metin sorar', (tester) async {
    await open(tester, FakeCapture());
    await tester.tap(find.byKey(ResultScreen.noneKey));
    await tester.pumpAndSettle();
    expect(find.text('Bu yemek ne?'), findsOneWidget);

    // Boş metin kabul edilmez.
    await tester.tap(find.text('Tamam'));
    await tester.pumpAndSettle();
    expect(find.text('Boş bırakılamaz'), findsOneWidget);

    await tester.enterText(find.byType(TextField), 'mercimek köftesi');
    await tester.tap(find.text('Tamam'));
    // Gram diyaloğunun altında kamera ekranının ilerleme göstergesi döner: pumpAndSettle bitmez.
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    // Serbest metin yolu: ad besin tablosunda bulunur (sahte tablo her ada 120 kcal/100 g), gramaj yazılı sorulur.
    expect(find.text('mercimek köftesi: yaklaşık kaç gram?'), findsOneWidget);
    await tester.enterText(find.byType(TextField), '150');
    await tester.tap(find.text('Tamam'));
    await tester.pumpAndSettle();

    final meal = (await services.meals.all()).single;
    expect(meal.classId, isNull);
    expect(meal.freeTextName, 'mercimek köftesi');
    expect(meal.grams, 150);
    expect(meal.nutrition.kcal, closeTo(180, 1e-9));
    expect(meal.classCorrected, isTrue);
    expect(meal.predictedG, isNull);
    expect(meal.top1ClassId, 3, reason: 'hiçbiri seçilse de top-1 tahmini past_corrections için saklanır');
    expect(find.text('mercimek köftesi · 150 g · 180 kcal kaydedildi'), findsOneWidget);
  });

  testWidgets('dil modeli serbest metni yorumlarken "Düşünüyorum…" görünür, bitince kalkar (#34)', (tester) async {
    final backend = _SlowBackend();
    final llm = LlmAgent(backend, ToolSchemas.parse(File('../contracts/tools.json').readAsStringSync()));
    await tester.pumpWidget(KaloriApp(services: services, names: names, capture: FakeCapture(), llm: llm));
    await tester.tap(find.byKey(CameraScreen.cameraKey));
    await tester.pumpAndSettle();
    expect(find.byKey(CameraScreen.thinkingKey), findsNothing);

    await tester.tap(find.byKey(ResultScreen.noneKey));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'mercimek köftesi');
    await tester.tap(find.text('Tamam'));
    for (var i = 0; i < 5; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    expect(backend.asked, 'mercimek köftesi');
    expect(find.text('Düşünüyorum…'), findsOneWidget);

    backend.reply.complete(const []); // çağrı yok → durum makinesi devam eder
    for (var i = 0; i < 5; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    expect(find.byKey(CameraScreen.thinkingKey), findsNothing);
    expect(find.text('mercimek köftesi: yaklaşık kaç gram?'), findsOneWidget);
  });

  testWidgets('sonuç ekranında geri → öğün yazılmaz, kamera ekranına dönülür', (tester) async {
    await open(tester, FakeCapture());
    await tester.pageBack();
    await tester.pumpAndSettle();

    expect(await services.meals.all(), isEmpty);
    expect(find.byType(CameraScreen), findsOneWidget);
    expect(find.text('Kaydedilmedi.'), findsOneWidget);
  });

  testWidgets('kameradan vazgeçilirse ajan çalışmaz', (tester) async {
    final capture = FakeCapture(null);
    await tester.pumpWidget(KaloriApp(services: services, names: names, capture: capture));
    await tester.tap(find.byKey(CameraScreen.galleryKey));
    await tester.pumpAndSettle();

    expect(capture.origins, [PhotoOrigin.gallery]);
    expect(find.byType(ResultScreen), findsNothing);
    expect(find.byType(SnackBar), findsNothing);
  });

  test('geniş slider aralığı lo90/hi90 dışına taşar, ortalamayı içerir', () {
    const post = GramPosterior(
      classId: 1,
      meanG: 250,
      lo90G: 180,
      hi90G: 340,
      logMean: 5.5,
      logStd: 0.2,
      nUserLabels: 0, //
    );
    expect(SliderScreen.range(post, SliderWidth.narrow), (180, 340));
    expect(SliderScreen.range(post, SliderWidth.wide), (90, 510));
    const broken = GramPosterior(
      classId: 1,
      meanG: 400,
      lo90G: 180,
      hi90G: 340,
      logMean: 6,
      logStd: 0.2,
      nUserLabels: 0, //
    );
    expect(SliderScreen.range(broken, SliderWidth.narrow), (180, 400));
  });

  test('tabak çapı girdisi', () {
    expect(parseCm('26'), 26);
    expect(parseCm(' 26,5 '), 26.5);
    expect(parseCm('9'), isNull);
    expect(parseCm('abc'), isNull);
  });

  test('sınıf adları: Türkçe büyük harf, eksikse "Sınıf N"', () async {
    final bundle = _JsonBundle({
      'assets/contracts/classes.json': '{"schema_version":1,"classes":["ispanak","ıspanak_2","kuru_fasulye"]}',
      'assets/contracts/class_names_tr.json': '{"schema_version":1,"names":{"ispanak":"Ispanak (TR)"}}',
    });
    final n = await ClassNames.load(bundle);
    expect(n.of(0), 'Ispanak (TR)'); // Türkçe ad listesinden
    expect(n.of(1), 'Ispanak 2');
    expect(n.of(2), 'Kuru fasulye');
    expect(n.of(3), 'Sınıf 3');
    expect(n.of(-1), 'Sınıf -1');
  });

  test('gerçek classes.json yüklenir', () async {
    TestWidgetsFlutterBinding.ensureInitialized();
    final n = await ClassNames.load(rootBundle);
    expect(n.of(0), 'Aşure');
    expect(n.of(4), 'Çiğ köfte');
    expect(n.of(21), 'Pirinç pilavı');
  });

  group('#36 çoklu kap', () {
    const crops = ['/yok/tabak_kap1.jpg', '/yok/tabak_kap2.jpg'];

    // Soru diyaloğunun altında kamera ekranının ilerleme göstergesi döner: pumpAndSettle bitmez.
    Future<void> openToDialog(WidgetTester tester) async {
      await tester.pumpWidget(KaloriApp(services: services, names: names, capture: FakeCapture()));
      await tester.tap(find.byKey(CameraScreen.cameraKey));
      for (var i = 0; i < 10; i++) {
        await tester.pump(const Duration(milliseconds: 100));
      }
    }

    Future<void> saveWithChip(WidgetTester tester, int classId) async {
      expect(find.byType(ResultScreen), findsOneWidget);
      await tester.tap(find.byKey(ResultScreen.chipKey(classId)));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(SliderScreen.saveKey));
      await tester.pumpAndSettle();
    }

    testWidgets('evet → her kap ayrı öğün, kendi kırpmasıyla', (tester) async {
      services = await bootstrap(splitter: const FakeSplitter(crops));
      await openToDialog(tester);
      expect(find.text('2 ayrı kap buldum. Her birini ayrı öğün olarak kaydedeyim mi?'), findsOneWidget);
      await tester.tap(find.text('Evet'));
      await tester.pumpAndSettle();

      await saveWithChip(tester, 3);
      await saveWithChip(tester, 7);

      final meals = await services.meals.all();
      expect(meals.map((m) => m.photoPath).toSet(), crops.toSet());
      expect(meals.map((m) => m.classId).toSet(), {3, 7});
      expect(find.textContaining('Kuru fasulye · 250 g'), findsOneWidget);
      expect(find.textContaining('Pilav · 250 g'), findsOneWidget);
    });

    testWidgets('hayır → fotoğraf tek öğün', (tester) async {
      services = await bootstrap(splitter: const FakeSplitter(crops));
      await openToDialog(tester);
      await tester.tap(find.text('Hayır, düzelteyim'));
      await tester.pumpAndSettle();
      await saveWithChip(tester, 3);

      final m = (await services.meals.all()).single;
      expect(m.photoPath, '/yok/tabak.jpg');
    });

    testWidgets('tek kap (bölücü boş döner) → soru sorulmaz', (tester) async {
      services = await bootstrap(splitter: const FakeSplitter([]));
      await open(tester, FakeCapture());
      expect(find.byType(AlertDialog), findsNothing);
      await saveWithChip(tester, 3);
      expect(await services.meals.all(), hasLength(1));
    });

    testWidgets('ikinci kapta vazgeçilirse ilki yine kaydedilir', (tester) async {
      services = await bootstrap(splitter: const FakeSplitter(crops));
      await openToDialog(tester);
      await tester.tap(find.text('Evet'));
      await tester.pumpAndSettle();
      await saveWithChip(tester, 3);
      await tester.pageBack(); // ikinci kabın sonuç ekranından geri
      await tester.pumpAndSettle();

      final m = (await services.meals.all()).single;
      expect(m.photoPath, crops.first);
      expect(find.textContaining('Kuru fasulye · 250 g'), findsOneWidget);
    });
  });
}

class _JsonBundle extends CachingAssetBundle {
  final Map<String, String> files;
  _JsonBundle(this.files);

  @override
  Future<ByteData> load(String key) async => ByteData.sublistView(Uint8List.fromList(utf8.encode(files[key]!)));

  @override
  Future<String> loadString(String key, {bool cache = true}) async => files[key]!;
}

/// Yanıtı test bitirene kadar bekleten sahte dil modeli.
class _SlowBackend implements LlmBackend {
  final reply = Completer<List<RawToolCall>>();
  String? asked;

  @override
  bool get isReady => true;

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) {
    asked = userText;
    return reply.future;
  }

  @override
  Future<void> close() async {}
}
