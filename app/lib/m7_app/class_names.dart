import 'dart:convert';

import 'package:flutter/services.dart';

/// Sınıf kimliği → ekranda görünen ad. Kaynak: `contracts/classes.json` (sırası değişmez).
///
/// Liste boşken (B, TurkishFoods-25 bölümlerini çıkarana kadar) ya da kimlik listede yoksa "Sınıf N" gösterilir.
class ClassNames {
  final List<String> _names;
  const ClassNames(this._names);
  static const empty = ClassNames([]);

  static Future<ClassNames> load(AssetBundle bundle) async {
    final j = jsonDecode(await bundle.loadString('assets/contracts/classes.json')) as Map<String, Object?>;
    return ClassNames([for (final n in j['classes']! as List<Object?>) _pretty(n! as String)]);
  }

  /// Klasör adı (`kuru_fasulye`) → `Kuru fasulye`. Türkçe büyük harf: i → İ, ı → I.
  static String _pretty(String folder) {
    final s = folder.replaceAll('_', ' ').trim();
    if (s.isEmpty) return s;
    final first = switch (s[0]) {
      'i' => 'İ',
      'ı' => 'I',
      final c => c.toUpperCase(),
    };
    return first + s.substring(1);
  }

  String of(int classId) => classId >= 0 && classId < _names.length ? _names[classId] : 'Sınıf $classId';
}
