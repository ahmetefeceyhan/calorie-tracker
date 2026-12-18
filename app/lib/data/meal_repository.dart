import 'dart:convert';

import 'package:sqflite/sqflite.dart';

import '../core/contracts.dart';
import 'db.dart';

/// Öğün günlüğü.
abstract interface class MealRepository {
  /// Aynı kimlikli öğün varsa üzerine yazar.
  Future<void> save(MealLog meal);
  Future<MealLog?> byId(String id);

  /// Zaman sırasıyla (eskiden yeniye).
  Future<List<MealLog>> all();

  Future<void> delete(String id);
  Future<void> deleteAll();
}

class InMemoryMealRepository implements MealRepository {
  final _meals = <String, MealLog>{};

  @override
  Future<void> save(MealLog meal) async => _meals[meal.id] = meal;

  @override
  Future<MealLog?> byId(String id) async => _meals[id];

  @override
  Future<List<MealLog>> all() async => _meals.values.toList()..sort((a, b) => a.timestamp.compareTo(b.timestamp));

  @override
  Future<void> delete(String id) async => _meals.remove(id);

  @override
  Future<void> deleteAll() async => _meals.clear();
}

class SqliteMealRepository implements MealRepository {
  final AppDatabase _db;
  SqliteMealRepository(this._db);

  Database get _d => _db.db;

  @override
  Future<void> save(MealLog meal) => _d.insert('meals', {
    'id': meal.id,
    'ts': meal.timestamp.microsecondsSinceEpoch,
    'class_id': meal.classId,
    'json': jsonEncode(meal.toJson()),
  }, conflictAlgorithm: ConflictAlgorithm.replace);

  @override
  Future<MealLog?> byId(String id) async {
    final rows = await _d.query('meals', columns: ['json'], where: 'id = ?', whereArgs: [id]);
    return rows.isEmpty ? null : _parse(rows.single);
  }

  @override
  Future<List<MealLog>> all() async => [
    for (final r in await _d.query('meals', columns: ['json'], orderBy: 'ts, id')) _parse(r),
  ];

  @override
  Future<void> delete(String id) => _d.delete('meals', where: 'id = ?', whereArgs: [id]);

  @override
  Future<void> deleteAll() => _d.delete('meals');

  static MealLog _parse(Map<String, Object?> row) => MealLog.fromJson(jsonDecode(row['json']! as String) as Json);
}
