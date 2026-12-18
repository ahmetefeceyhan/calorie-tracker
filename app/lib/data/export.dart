import '../core/contracts.dart';
import 'meal_repository.dart';
import 'model_state_store.dart';

/// Tek dosyalık JSON yedeği: öğünler (`meal_log.schema.json`) + M3/M4 kullanıcı durumu.
///
/// ```json
/// {"format": "kalori-ajan-export", "schema_version": 1, "exported_at": "...Z",
///  "meals": [MealLog, ...], "model_state": {"m3": {...}, "m4": {...}}}
/// ```
/// Fotoğrafların kendisi dosyaya girmez; `photo_path` yalnızca aynı cihazda anlamlıdır.
class DataExport {
  static const format = 'kalori-ajan-export';

  final MealRepository meals;
  final ModelStateStore states;
  final DateTime Function() _now;

  DataExport(this.meals, this.states, {DateTime Function()? now}) : _now = now ?? DateTime.now;

  Future<Json> export() async => {
    'format': format,
    'schema_version': schemaVersion,
    'exported_at': _now().toUtc().toIso8601String(),
    'meals': [for (final m in await meals.all()) m.toJson()],
    'model_state': await states.all(),
  };

  /// Dosyadaki öğünleri ekler (aynı kimlik varsa üzerine yazar), model durumlarını değiştirir.
  ///
  /// Önce HER ŞEY doğrulanır; tek bir öğün bile bozuksa hiçbir şey yazılmaz ve [FormatException] fırlar.
  /// Model durumu değiştiyse çağıran, canlı modelleri `restore` ile güncellemelidir ([ImportResult.modelStates]).
  Future<ImportResult> import(Json data) async {
    if (data['format'] != format) throw const FormatException('Kalori Ajanı yedeği değil');
    if (data['schema_version'] != schemaVersion) {
      throw FormatException('yedek sürümü ${data['schema_version']} desteklenmiyor (beklenen $schemaVersion)');
    }
    final parsed = <MealLog>[];
    final rawMeals = data['meals'];
    if (rawMeals is! List) throw const FormatException('meals bir liste olmalı');
    for (final (i, m) in rawMeals.indexed) {
      try {
        parsed.add(MealLog.fromJson((m as Map).cast<String, dynamic>()));
      } on Object catch (e) {
        throw FormatException('${i + 1}. öğün okunamadı: $e');
      }
    }
    final rawStates = data['model_state'] ?? const <String, Object?>{};
    if (rawStates is! Map) throw const FormatException('model_state bir nesne olmalı');
    final states_ = {for (final e in rawStates.entries) e.key as String: (e.value as Map).cast<String, dynamic>()};

    for (final m in parsed) {
      await meals.save(m);
    }
    for (final e in states_.entries) {
      await states.save(e.key, e.value);
    }
    return ImportResult(parsed.length, states_);
  }

  /// "Verileri sil": öğünler ve kişisel model durumu.
  Future<void> deleteAll() async {
    await meals.deleteAll();
    await states.deleteAll();
  }
}

class ImportResult {
  final int meals;
  final Map<String, Json> modelStates;
  const ImportResult(this.meals, this.modelStates);
}
