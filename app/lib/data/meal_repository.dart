import '../core/contracts.dart';

/// Öğün günlüğü. SQLite sürümü #19'da gelir; o zamana kadar bellekte.
abstract interface class MealRepository {
  Future<void> save(MealLog meal);
  Future<MealLog?> byId(String id);

  /// Zaman sırasıyla (eskiden yeniye).
  Future<List<MealLog>> all();
}

class InMemoryMealRepository implements MealRepository {
  final _meals = <String, MealLog>{};

  @override
  Future<void> save(MealLog meal) async => _meals[meal.id] = meal;

  @override
  Future<MealLog?> byId(String id) async => _meals[id];

  @override
  Future<List<MealLog>> all() async => _meals.values.toList()..sort((a, b) => a.timestamp.compareTo(b.timestamp));
}
