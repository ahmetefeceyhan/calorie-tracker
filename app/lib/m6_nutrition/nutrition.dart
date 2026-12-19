import 'dart:convert';

import 'package:flutter/services.dart';

import '../core/contracts.dart';
import '../core/ports.dart';

/// M6 — `assets/nutrition/turkishfoods25.csv`'den okunan besin tablosu (100 g değerleri).
///
/// CSV `ml/src/kalori/m6_nutrition/build_table.py` ile üretilir; alanlarda virgül ve tırnak yoktur.
class CsvNutritionTable implements NutritionTable {
  static const assetPath = 'assets/nutrition/turkishfoods25.csv';
  static const _header = 'class_id,name,kcal_100g,protein_g,carb_g,fat_g,fiber_g,source,recipe_assumption';

  /// Kullanıcının yazabileceği diğer adlar (normalize edilmiş) → sınıf adı. Yalnızca tek anlama gelenler.
  static const _aliases = {
    'pilav': 'pirinc_pilavi',
    'pirinc pilav': 'pirinc_pilavi',
    'sarma': 'yaprak_sarma',
    'yaprak sarmasi': 'yaprak_sarma',
    'dolma': 'biber_dolmasi',
    'adana': 'kebap',
    'adana kebap': 'kebap',
    'adana kebabi': 'kebap',
    'peynirli borek': 'borek',
    'peynirli gozleme': 'gozleme',
    'izmir koftesi': 'izmir_kofte',
    'hamsi tava': 'hamsi',
    'rahat lokum': 'lokum',
  };

  final Future<String> Function() _read;
  final _byId = <int, Nutrition>{};
  final _byName = <String, Nutrition>{};

  CsvNutritionTable({Future<String> Function()? read}) : _read = read ?? (() => rootBundle.loadString(assetPath));

  @override
  Future<void> load() async {
    final lines = const LineSplitter().convert(await _read()).where((l) => l.isNotEmpty).toList();
    if (lines.isEmpty || lines.first != _header) throw const FormatException('besin tablosu: beklenmeyen başlık');
    for (final line in lines.skip(1)) {
      final f = line.split(',');
      if (f.length != 9) throw FormatException('besin tablosu: 9 alan bekleniyordu', line);
      final nutrition = Nutrition(
        kcal: double.parse(f[2]),
        proteinG: double.parse(f[3]),
        carbG: double.parse(f[4]),
        fatG: double.parse(f[5]),
        fiberG: double.parse(f[6]),
      );
      _byId[int.parse(f[0])] = nutrition;
      _byName[_key(f[1])] = nutrition;
    }
    for (final alias in _aliases.entries) {
      final target = _byName[_key(alias.value)];
      if (target != null) _byName[_key(alias.key)] = target;
    }
  }

  @override
  Nutrition? per100g(int classId) => _byId[classId];

  /// Tam ad ya da bilinen takma ad eşleşir. Kısmi eşleşme bilerek yok: "hamsi pilavı" için hamsi değerini
  /// döndürmek, bilinmiyor demekten daha yanıltıcıdır.
  @override
  Nutrition? per100gByName(String name) => _byName[_key(name)];

  /// Büyük/küçük harf, Türkçe karakter, boşluk ve alt çizgi farkını yok sayan arama anahtarı.
  /// Türkçe harfler `toLowerCase`'den ÖNCE çevrilir (İ/I → i). Birleşik aksan işaretleri (NFD girdi) atılır.
  static String _key(String name) {
    const from = 'İIıÇçĞğÖöŞşÜüÂâÎîÛû';
    const to = 'iiiccggoossuuaaiiuu';
    final ascii = name.split('').map((c) {
      final i = from.indexOf(c);
      return i < 0 ? c : to[i];
    }).join();
    return ascii.toLowerCase().replaceAll(RegExp('[^a-z0-9]'), '');
  }
}
