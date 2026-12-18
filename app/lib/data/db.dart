import 'package:sqflite/sqflite.dart';

/// Uygulamanın tek SQLite veritabanı. Hiçbir veri cihazdan çıkmaz; yedek için JSON dışa aktarma (`export.dart`).
///
/// Tablolar:
/// - `meals`: öğün günlüğü. Alanların tek kaynağı `contracts/meal_log.schema.json` olduğu için satır, `MealLog.toJson`
///   çıktısını `json` sütununda tutar; `ts` ve `class_id` yalnızca sıralama/filtre için ayrıca yazılır.
/// - `model_state`: M3 ve M4'ün kullanıcı durumu (`PortionModel.toJson`, `QuestionPolicy.toJson`; k-NN hafızası M3'ün
///   içinde). Biçim C'nindir; burada opak JSON olarak saklanır.
///
/// Şema değişirse: [version] artar, [_migrations]'a bir adım eklenir, eski sürümden açma testi yazılır.
class AppDatabase {
  static const version = 1;
  static const fileName = 'kalori.db';

  final Database db;
  AppDatabase._(this.db);

  /// [factory]: testlerde `databaseFactoryFfi`; uygulamada sqflite'ın varsayılanı.
  static Future<AppDatabase> open(String path, {DatabaseFactory? factory}) async {
    final f = factory ?? databaseFactory;
    final db = await f.openDatabase(
      path,
      options: OpenDatabaseOptions(
        version: version,
        onConfigure: (db) => db.execute('PRAGMA foreign_keys = ON'),
        onCreate: (db, v) async {
          for (final step in _migrations.take(v)) {
            await step(db);
          }
        },
        onUpgrade: (db, from, to) async {
          for (final step in _migrations.sublist(from, to)) {
            await step(db);
          }
        },
      ),
    );
    return AppDatabase._(db);
  }

  Future<void> close() => db.close();

  /// i. eleman: sürüm i → i+1.
  static final List<Future<void> Function(Database)> _migrations = [
    (db) async {
      await db.execute('''
        CREATE TABLE meals (
          id TEXT PRIMARY KEY,
          ts INTEGER NOT NULL,
          class_id INTEGER,
          json TEXT NOT NULL
        )''');
      await db.execute('CREATE INDEX meals_ts ON meals(ts)');
      await db.execute('''
        CREATE TABLE model_state (
          name TEXT PRIMARY KEY,
          json TEXT NOT NULL,
          updated_at INTEGER NOT NULL
        )''');
    },
  ];
}
