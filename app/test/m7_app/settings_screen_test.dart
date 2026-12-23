import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m7_app/backup_io.dart';
import 'package:kalori_ajan/m7_app/screens/settings_screen.dart';
import 'package:material_ui/material_ui.dart';

class FakeBackupIO implements BackupIO {
  String? sharedName, sharedContent, toPick;

  @override
  Future<void> share(String fileName, String content) async {
    sharedName = fileName;
    sharedContent = content;
  }

  @override
  Future<String?> pickJson() async => toPick;
}

MealLog _meal(String id) => MealLog(
  id: id,
  timestamp: DateTime.utc(2026, 12, 18, 12),
  classId: 3,
  grams: 200,
  labelType: LabelType.sliderMoved,
  nutrition: const Nutrition(kcal: 300, proteinG: 1, carbG: 2, fatG: 3),
);

void main() {
  group('ayarlar', settingsTests);
  group('veriler', dataTests);
}

void dataTests() {
  late AppServices services;
  late FakeBackupIO io;

  setUp(() async {
    services = await bootstrap();
    io = FakeBackupIO();
  });

  Future<void> open(WidgetTester tester) => tester.pumpWidget(
    MaterialApp(
      home: SettingsScreen(services: services, io: io, now: () => DateTime(2026, 12, 18, 21, 5)),
    ),
  );

  Future<void> tap(WidgetTester tester, Key key) async {
    await tester.tap(find.byKey(key));
    await tester.pumpAndSettle();
  }

  testWidgets('yedekle → sil → geri yükle: öğünler ve kişisel model geri gelir', (tester) async {
    await tester.runAsync(() async {
      await services.meals.save(_meal('a'));
      services.portion.update(
        3,
        await services.classifier.classify('f'),
        await services.geometry.measure('f', plateDiameterCm: 26),
        200,
        LabelType.sliderMoved,
      );
      await services.saveModels();
    });
    await open(tester);

    await tap(tester, SettingsScreen.exportKey);
    expect(io.sharedName, 'kalori-yedek-2026-12-18.json');
    final backup = jsonDecode(io.sharedContent!) as Map<String, dynamic>;
    expect(((backup['meals'] as List).single as Map)['id'], 'a');

    await tap(tester, SettingsScreen.deleteKey);
    expect(find.text('Bütün veriler silinsin mi?'), findsOneWidget);
    await tester.tap(find.text('Sil'));
    await tester.pumpAndSettle();
    expect(find.text('Veriler silindi'), findsOneWidget);
    expect(await tester.runAsync(services.meals.all), isEmpty);
    expect(services.portion.toJson()['n_labels'], 0);

    io.toPick = io.sharedContent;
    await tap(tester, SettingsScreen.importKey);
    expect(find.text('1 öğün geri yüklendi'), findsOneWidget);
    expect((await tester.runAsync(services.meals.all))!.single.id, 'a');
    expect(services.portion.toJson()['n_labels'], 1);
  });

  testWidgets('silmekten vazgeçilirse hiçbir şey silinmez', (tester) async {
    await tester.runAsync(() => services.meals.save(_meal('a')));
    await open(tester);
    await tap(tester, SettingsScreen.deleteKey);
    await tester.tap(find.text('Vazgeç'));
    await tester.pumpAndSettle();
    expect(await tester.runAsync(services.meals.all), hasLength(1));
  });

  testWidgets('bozuk dosya anlaşılır mesaj verir, veri değişmez', (tester) async {
    await open(tester);
    io.toPick = 'bu json değil';
    await tap(tester, SettingsScreen.importKey);
    expect(find.text('Yedek okunamadı: JSON değil'), findsOneWidget);

    io.toPick = '{"format": "baska"}';
    await tap(tester, SettingsScreen.importKey);
    expect(find.text('Yedek okunamadı: Kalori Ajanı yedeği değil'), findsOneWidget);
    expect(await tester.runAsync(services.meals.all), isEmpty);
  });

  testWidgets('dosya seçmekten vazgeçilirse mesaj yok', (tester) async {
    await open(tester);
    await tap(tester, SettingsScreen.importKey);
    expect(find.byType(SnackBar), findsNothing);
  });
}

void settingsTests() {
  late AppServices services;

  setUp(() async => services = await bootstrap());

  Future<void> open(WidgetTester tester) => tester.pumpWidget(
    MaterialApp(
      home: SettingsScreen(services: services, io: FakeBackupIO()),
    ),
  );

  testWidgets('tabak çapı değiştirilir ve kalıcı olarak kaydedilir', (tester) async {
    await open(tester);
    expect(find.textContaining('26 cm'), findsOneWidget);
    await tester.tap(find.byKey(SettingsScreen.plateKey));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), '50');
    await tester.tap(find.text('Tamam'));
    await tester.pumpAndSettle();
    expect(find.text('10 ile 40 arasında bir sayı girin'), findsOneWidget);
    await tester.enterText(find.byType(TextField), '23,5');
    await tester.tap(find.text('Tamam'));
    await tester.pumpAndSettle();

    expect(find.textContaining('23.5 cm'), findsOneWidget);
    expect(services.settings.plateDiameterCm, 23.5);
    expect(services.settings.diameterSource, DiameterSource.userSetting);
    final saved = await tester.runAsync(() => services.states.load('settings'));
    expect(saved!['plate_diameter_cm'], 23.5);

    // Yeniden açılış: aynı depodan ayar geri gelir.
    final reopened = (await tester.runAsync(() => bootstrap(states: services.states)))!;
    expect(reopened.settings.plateDiameterCm, 23.5);
  });

  testWidgets('dil modeli kapatılır ve kaydedilir; verileri sil ayarları da sıfırlar', (tester) async {
    await open(tester);
    expect(tester.widget<SwitchListTile>(find.byKey(SettingsScreen.llmKey)).value, isTrue);
    await tester.tap(find.byKey(SettingsScreen.llmKey));
    await tester.pumpAndSettle();
    expect(services.settings.llmEnabled, isFalse);
    expect((await tester.runAsync(() => services.states.load('settings')))!['llm_enabled'], isFalse);

    await tester.tap(find.byKey(SettingsScreen.deleteKey));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Sil'));
    await tester.pumpAndSettle();
    expect(services.settings.llmEnabled, isTrue);
    expect(tester.widget<SwitchListTile>(find.byKey(SettingsScreen.llmKey)).value, isTrue);
  });

  testWidgets('Lisanslar: veri ve model lisansları paket listesinin üstünde gösterilir', (tester) async {
    await open(tester);
    await tester.scrollUntilVisible(find.byKey(SettingsScreen.licensesKey), 200);
    await tester.tap(find.byKey(SettingsScreen.licensesKey));
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    expect(find.textContaining('CC BY-NC 4.0'), findsOneWidget);
  });
}
