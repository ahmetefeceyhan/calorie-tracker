import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/m6_nutrition/nutrition.dart';

void main() {
  late CsvNutritionTable table;

  setUp(() async {
    // `flutter test` app/ içinden çalışır.
    table = CsvNutritionTable(read: () => File(CsvNutritionTable.assetPath).readAsString());
    await table.load();
  });

  test('25 sınıfın hepsi için değer var', () {
    for (var id = 0; id < 25; id++) {
      expect(table.per100g(id), isNotNull, reason: 'class_id $id');
    }
    expect(table.per100g(25), isNull);
    expect(table.per100g(-1), isNull);
  });

  test('adla arama büyük harf ve Türkçe karakter farkını yok sayar', () {
    final kisir = table.per100g(15)!.kcal;
    for (final name in ['kısır', 'KISIR', 'Kisir', '  kısır ']) {
      expect(table.per100gByName(name)?.kcal, kisir, reason: name);
    }
    expect(table.per100gByName('Gözleme')?.kcal, table.per100g(7)!.kcal);
    expect(table.per100gByName('ÇİĞ KÖFTE')?.kcal, table.per100g(4)!.kcal);
    expect(table.per100gByName('çiğköfte')?.kcal, table.per100g(4)!.kcal);
    expect(table.per100gByName('Kuru_Fasulye')?.kcal, table.per100g(16)!.kcal);
  });

  test('bilinen takma adlar sınıfa gider', () {
    expect(table.per100gByName('pilav')?.kcal, table.per100g(21)!.kcal);
    expect(table.per100gByName('Adana kebabı')?.kcal, table.per100g(14)!.kcal);
    expect(table.per100gByName('sarma')?.kcal, table.per100g(24)!.kcal);
  });

  test('tabloda olmayan ya da belirsiz ad null döner', () {
    for (final name in ['', '   ', 'yoğurt', 'fasulye', 'köfte', 'hamsi pilavı', 'ıspanak çorbası']) {
      expect(table.per100gByName(name), isNull, reason: name);
    }
  });

  test('bozuk CSV sessizce yutulmaz', () {
    final broken = CsvNutritionTable(read: () async => 'class_id,name\n0,asure\n');
    expect(broken.load(), throwsFormatException);
  });
}
