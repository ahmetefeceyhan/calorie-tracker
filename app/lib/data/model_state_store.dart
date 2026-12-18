import 'dart:convert';

import '../core/contracts.dart';
import 'db.dart';

/// M3 / M4 kullanıcı durumunun kalıcı deposu. İçerik opaktır (biçim C'nin, `toJson`/`restore`).
abstract interface class ModelStateStore {
  static const m3 = 'm3';
  static const m4 = 'm4';

  /// Kullanıcı ayarları (`AppSettings`); model değil ama aynı yerde saklanır ve yedeğe girer.
  static const settings = 'settings';

  Future<Json?> load(String name);
  Future<void> save(String name, Map<String, Object?> state);
  Future<Map<String, Json>> all();
  Future<void> deleteAll();
}

class InMemoryModelStateStore implements ModelStateStore {
  final _states = <String, String>{};

  @override
  Future<Json?> load(String name) async => _states[name] == null ? null : jsonDecode(_states[name]!) as Json;

  // JSON'a çevirip saklar: SQLite sürümüyle aynı davranış (kopya döner, JSON'a uymayan değer hata verir).
  @override
  Future<void> save(String name, Map<String, Object?> state) async => _states[name] = jsonEncode(state);

  @override
  Future<Map<String, Json>> all() async => {for (final e in _states.entries) e.key: jsonDecode(e.value) as Json};

  @override
  Future<void> deleteAll() async => _states.clear();
}

class SqliteModelStateStore implements ModelStateStore {
  final AppDatabase _db;
  final DateTime Function() _now;
  SqliteModelStateStore(this._db, {DateTime Function()? now}) : _now = now ?? DateTime.now;

  @override
  Future<Json?> load(String name) async {
    final rows = await _db.db.query('model_state', columns: ['json'], where: 'name = ?', whereArgs: [name]);
    return rows.isEmpty ? null : jsonDecode(rows.single['json']! as String) as Json;
  }

  @override
  Future<void> save(String name, Map<String, Object?> state) => _db.db.rawInsert(
    'INSERT OR REPLACE INTO model_state(name, json, updated_at) VALUES (?, ?, ?)',
    [name, jsonEncode(state), _now().millisecondsSinceEpoch],
  );

  @override
  Future<Map<String, Json>> all() async => {
    for (final r in await _db.db.query('model_state', orderBy: 'name'))
      r['name']! as String: jsonDecode(r['json']! as String) as Json,
  };

  @override
  Future<void> deleteAll() => _db.db.delete('model_state');
}
