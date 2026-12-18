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
