import 'dart:convert';

import 'package:flutter/services.dart';

/// Sınıf kimliği → ekranda görünen ad. Kimlik sırası `contracts/classes.json`'dan (değişmez), Türkçe ad
/// `contracts/class_names_tr.json`'dan; orada olmayan ad klasör adından türetilir, kimlik listede yoksa "Sınıf N".
class ClassNames {
  final List<String> _names;
  const ClassNames(this._names);
  static const empty = ClassNames([]);

  static Future<ClassNames> load(AssetBundle bundle) async {
    final j = jsonDecode(await bundle.loadString('assets/contracts/classes.json')) as Map<String, Object?>;
    final tr = jsonDecode(await bundle.loadString('assets/contracts/class_names_tr.json')) as Map<String, Object?>;
    final names = (tr['names']! as Map<String, Object?>).cast<String, String>();
    return ClassNames([for (final n in j['classes']! as List<Object?>) names[n] ?? _pretty(n! as String)]);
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
