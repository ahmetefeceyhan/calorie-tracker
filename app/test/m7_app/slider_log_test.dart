import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/data/meal_repository.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';
import 'package:kalori_ajan/m5_agent/user_interaction.dart';
import 'package:kalori_ajan/m7_app/class_names.dart';
import 'package:kalori_ajan/m7_app/screens/dialogs.dart';
import 'package:kalori_ajan/m7_app/screens/log_screen.dart';
import 'package:kalori_ajan/m7_app/screens/slider_screen.dart';
import 'package:material_ui/material_ui.dart';

const _post = GramPosterior(
  classId: 1,
  meanG: 250,
  lo90G: 180,
  hi90G: 340,
  logMean: 5.5,
  logStd: 0.05,
  nUserLabels: 3, //
);

MealLog _meal(String id, DateTime t, double kcal, double p, double c, double f, {int? classId = 1}) => MealLog(
  id: id,
  timestamp: t,
  classId: classId,
  freeTextName: classId == null ? 'Ev böreği' : null,
  grams: 100,
  labelType: LabelType.sliderMoved,
  nutrition: Nutrition(kcal: kcal, proteinG: p, carbG: c, fatG: f),
);

void main() {
  /// Slider ekranını bir düğmenin arkasında açar; dönen sonucu [out]'a yazar.
  Future<List<SliderResult?>> openSlider(WidgetTester tester, GramPosterior post) async {
    final out = <SliderResult?>[];
    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (c) => TextButton(
            onPressed: () async => out.add(
              await Navigator.of(c).push<SliderResult>(
                MaterialPageRoute(
                  builder: (_) => SliderScreen(
                    posterior: post,
                    width: SliderWidth.narrow,
                    names: const ClassNames(['X', 'Mercimek']),
                  ),
                ),
              ),
            ),
            child: const Text('aç'),
          ),
        ),
      ),
    );
    await tester.tap(find.text('aç'));
    await tester.pumpAndSettle();
    return out;
  }

  group('slider', () {
    testWidgets('posterior başlangıcı: tahmin görünür, dokunmadan kaydet → untouched', (tester) async {
      final out = await openSlider(tester, _post);
      expect(find.text('Mercimek'), findsOneWidget);
      expect(find.text('250 g'), findsOneWidget);
      await tester.tap(find.byKey(SliderScreen.saveKey));
      await tester.pumpAndSettle();
      expect(out.single!.grams, 250);
      expect(out.single!.labelType, LabelType.sliderUntouched);
      expect(out.single!.eatenFraction, 1);
    });

    testWidgets('kaydırınca moved; yenilen oran seçilir', (tester) async {
      final out = await openSlider(tester, _post);
      await tester.drag(find.byType(Slider), const Offset(60, 0));
      await tester.tap(find.byKey(SliderScreen.fractionKey(0.5)));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(SliderScreen.saveKey));
      await tester.pumpAndSettle();
      expect(out.single!.labelType, LabelType.sliderMoved);
      expect(out.single!.grams, greaterThan(250));
      expect(out.single!.eatenFraction, 0.5);
    });

    testWidgets('class_prior başlangıcı: tahmin gizli, kaydırmadan kaydedilemez', (tester) async {
      const blind = GramPosterior(
        classId: 1,
        meanG: 250,
        lo90G: 180,
        hi90G: 340,
        logMean: 5.5,
        logStd: 0.05,
        nUserLabels: 3,
        sliderStart: SliderStart.classPrior,
      );
      expect(SliderScreen.start(blind, SliderWidth.narrow), (260, false));
      final out = await openSlider(tester, blind);
      expect(find.text('250 g'), findsNothing);
      expect(find.text('Kaydırarak seçin'), findsOneWidget);
      expect(tester.widget<FilledButton>(find.byKey(SliderScreen.saveKey)).onPressed, isNull);
      await tester.drag(find.byType(Slider), const Offset(-30, 0));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(SliderScreen.saveKey));
      await tester.pumpAndSettle();
      expect(out.single!.labelType, LabelType.sliderMoved);
    });

    testWidgets('tarttım → yazılan gram, weighed', (tester) async {
      final out = await openSlider(tester, _post);
      await tester.tap(find.byKey(SliderScreen.weighedKey));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), '5000');
      await tester.tap(find.text('Tamam'));
      await tester.pumpAndSettle();
      expect(find.text('1 ile 3000 arasında bir sayı girin'), findsOneWidget);
      await tester.enterText(find.byType(TextField), '231,5');
      await tester.tap(find.text('Tamam'));
      await tester.pumpAndSettle();
      expect(out.single!.grams, 231.5);
      expect(out.single!.labelType, LabelType.weighed);
    });

    test('gram girdisi', () {
      expect(parseGrams('245'), 245);
      expect(parseGrams(' 245,5 '), 245.5);
      expect(parseGrams('0'), isNull);
      expect(parseGrams('x'), isNull);
    });
  });

  group('günlük', () {
    final now = DateTime(2026, 12, 18, 20);

    // MVP ölçütü 3: toplamlar elle hesapla aynı.
    test('gün toplamı elle hesapla aynı; gün sınırları yerel saat', () {
      final meals = [
        _meal('a', DateTime(2026, 12, 18, 8, 30), 320.4, 12.1, 40.2, 10.5),
        _meal('b', DateTime(2026, 12, 18, 13), 610.0, 25.0, 70.0, 22.3),
        _meal('c', DateTime(2026, 12, 18, 23, 59), 150.6, 3.9, 20.8, 6.2),
        _meal('d', DateTime(2026, 12, 17, 23, 59), 999, 9, 9, 9), // dün
        _meal('e', DateTime(2026, 12, 19), 888, 8, 8, 8), // yarın gece yarısı
      ];
      final today = mealsOn(meals, now);
      expect(today.map((m) => m.id), ['a', 'b', 'c']);
      final t = DayTotals.of(today);
      expect(t.kcal, closeTo(320.4 + 610.0 + 150.6, 1e-9));
      expect(t.proteinG, closeTo(12.1 + 25.0 + 3.9, 1e-9));
      expect(t.carbG, closeTo(40.2 + 70.0 + 20.8, 1e-9));
      expect(t.fatG, closeTo(10.5 + 22.3 + 6.2, 1e-9));
    });

    testWidgets('ekran: toplam, gün gezintisi, silme', (tester) async {
      final repo = InMemoryMealRepository();
      await repo.save(_meal('a', DateTime(2026, 12, 18, 8, 30), 300, 10, 40, 10));
      await repo.save(_meal('b', DateTime(2026, 12, 18, 13, 5), 500, 20, 60, 20, classId: null));
      await repo.save(_meal('d', DateTime(2026, 12, 17, 19), 700, 30, 80, 25));
      await tester.pumpWidget(
        MaterialApp(
          home: LogScreen(meals: repo, names: const ClassNames(['X', 'Mercimek']), now: () => now),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Bugün'), findsOneWidget);
      expect(find.text('800 kcal'), findsOneWidget);
      expect(find.text('Mercimek'), findsOneWidget);
      expect(find.text('Ev böreği'), findsOneWidget);
      expect(find.text('13:05'), findsOneWidget);
      expect(tester.widget<IconButton>(find.byKey(LogScreen.nextKey)).onPressed, isNull);

      await tester.tap(find.byKey(LogScreen.prevKey));
      await tester.pumpAndSettle();
      expect(find.text('17 Aralık 2026'), findsOneWidget);
      expect(find.text('700 kcal'), findsOneWidget);

      await tester.tap(find.byKey(LogScreen.nextKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(LogScreen.deleteKey('b')));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Evet'));
      await tester.pumpAndSettle();
      expect(find.text('Ev böreği'), findsNothing);
      expect(find.text('300 kcal'), findsWidgets);
      expect(await repo.byId('b'), isNull);
    });
  });
}
