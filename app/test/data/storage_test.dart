import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/data/db.dart';
import 'package:kalori_ajan/data/export.dart';
import 'package:kalori_ajan/data/meal_repository.dart';
import 'package:kalori_ajan/data/model_state_store.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

MealLog meal(String id, DateTime ts, {int? classId = 3, String? freeText, double grams = 200}) => MealLog(
  id: id,
  timestamp: ts,
  classId: classId,
  freeTextName: freeText,
  predictedG: 250,
  grams: grams,
  labelType: LabelType.sliderMoved,
  classCorrected: false,
  interaction: const Interaction(taps: 2, seconds: 4.5),
  nutrition: const Nutrition(kcal: 300, proteinG: 12, carbG: 36, fatG: 10, fiberG: 4),
  photoPath: '/foto/$id.jpg',
);

void main() {
  sqfliteFfiInit();
  late Directory dir;
  late String path;

  final opened = <AppDatabase>[];

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('kalori_db_');
    path = '${dir.path}${Platform.pathSeparator}${AppDatabase.fileName}';
  });
  // Windows açık dosyayı silmez: testin kapatmadığı veritabanları önce kapatılır.
  tearDown(() async {
    for (final db in opened) {
      if (db.db.isOpen) await db.close();
    }
    opened.clear();
    await dir.delete(recursive: true);
  });

  Future<AppDatabase> open() async {
    final db = await AppDatabase.open(path, factory: databaseFactoryFfi);
    opened.add(db);
    return db;
  }

  // Aynı davranış testleri hem bellekteki hem SQLite deposunda koşar.
  final repos = <String, Future<MealRepository> Function()>{
    'bellek': () async => InMemoryMealRepository(),
    'sqlite': () async => SqliteMealRepository(await open()),
  };
  for (final MapEntry(key: name, value: make) in repos.entries) {
    group('MealRepository ($name)', () {
      test('kaydet, oku, zaman sırası, üzerine yaz, sil', () async {
        final r = await make();
        await r.save(meal('b', DateTime.utc(2026, 12, 18, 13)));
        await r.save(meal('a', DateTime.utc(2026, 12, 18, 8)));
        await r.save(meal('c', DateTime.utc(2026, 12, 18, 20), classId: null, freeText: 'kısır'));
        expect((await r.all()).map((m) => m.id), ['a', 'b', 'c']);
        expect(
          (await r.byId('c'))!.toJson(),
          meal('c', DateTime.utc(2026, 12, 18, 20), classId: null, freeText: 'kısır').toJson(),
        );
        expect(await r.byId('yok'), isNull);

        await r.save(meal('a', DateTime.utc(2026, 12, 18, 8), grams: 999));
        expect((await r.all()), hasLength(3));
        expect((await r.byId('a'))!.grams, 999);

        await r.delete('b');
        expect((await r.all()).map((m) => m.id), ['a', 'c']);
        await r.deleteAll();
        expect(await r.all(), isEmpty);
      });
    });
  }

  test('SQLite: veriler veritabanı kapanıp açılınca korunur (uygulama yeniden başladı)', () async {
    var db = await open();
    await SqliteMealRepository(db).save(meal('a', DateTime.utc(2026, 12, 18, 8)));
    await SqliteModelStateStore(db).save('m3', {'type': 'fake', 'version': 1, 'n_labels': 4});
    await db.close();

    db = await open();
    expect((await SqliteMealRepository(db).all()).single.id, 'a');
    expect(await SqliteModelStateStore(db).load('m3'), {'type': 'fake', 'version': 1, 'n_labels': 4});
    expect(await db.db.getVersion(), AppDatabase.version);
    await db.close();
  });

  test('açılışta M3 durumu geri yüklenir (kişisel model kaybolmaz)', () async {
    var db = await open();
    var s = await bootstrap(meals: SqliteMealRepository(db), states: SqliteModelStateStore(db));
    final cls = await s.classifier.classify('f.jpg');
    final geo = await s.geometry.measure('f.jpg', plateDiameterCm: 26);
    s.portion.update(3, cls, geo, 200, LabelType.sliderMoved);
    s.portion.update(3, cls, geo, 220, LabelType.weighed);
    await s.saveModels();
    await db.close();

    db = await open();
    s = await bootstrap(meals: SqliteMealRepository(db), states: SqliteModelStateStore(db));
    expect(s.portion.toJson()['n_labels'], 2);
    expect(s.portion.posterior(3, cls, geo).nUserLabels, 2);
    await db.close();
  });

  group('dışa / içe aktarma', () {
    Future<DataExport> exporter() async => DataExport(
      SqliteMealRepository(await open()),
      SqliteModelStateStore(await open()),
      now: () => DateTime.utc(2026, 12, 18, 21),
    );

    test('dışa aktar → sil → içe aktar = aynı veri', () async {
      final ex = await exporter();
      await ex.meals.save(meal('a', DateTime.utc(2026, 12, 18, 8)));
      await ex.meals.save(meal('b', DateTime.utc(2026, 12, 18, 13), classId: null, freeText: 'kısır'));
      await ex.states.save('m3', {'type': 'fake', 'version': 1, 'n_labels': 2});
      final before = await ex.export();
      expect(before['exported_at'], '2026-12-18T21:00:00.000Z');

      await ex.deleteAll();
      expect(await ex.meals.all(), isEmpty);
      expect(await ex.states.all(), isEmpty);

      final res = await ex.import(before);
      expect(res.meals, 2);
      expect(res.modelStates.keys, ['m3']);
      expect(await ex.export(), before);
    });

    test('bozuk dosya hiçbir şey yazmaz', () async {
      final ex = await exporter();
      final good = meal('a', DateTime.utc(2026, 12, 18, 8)).toJson();
      final bad = {...good, 'id': 'b', 'label_type': 'tahmin'};
      final data = {
        'format': DataExport.format,
        'schema_version': 1,
        'meals': [good, bad],
      };
      await expectLater(
        ex.import(data),
        throwsA(isA<FormatException>().having((e) => e.message, 'mesaj', contains('2. öğün'))),
      );
      expect(await ex.meals.all(), isEmpty);
    });

    test('başka dosya ya da sürüm reddedilir', () async {
      final ex = await exporter();
      await expectLater(ex.import({'meals': []}), throwsFormatException);
      await expectLater(
        ex.import({'format': DataExport.format, 'schema_version': 99, 'meals': []}),
        throwsFormatException,
      );
    });

    test('içe aktarılan model durumu canlı modele yüklenir', () async {
      final s = await bootstrap();
      final ex = DataExport(s.meals, s.states);
      await ex.import({
        'format': DataExport.format,
        'schema_version': 1,
        'meals': [],
        'model_state': {
          'm3': {'type': 'fake', 'version': 1, 'n_labels': 7},
        },
      });
      await s.restoreModels();
      expect(s.portion.toJson()['n_labels'], 7);
    });
  });
}
