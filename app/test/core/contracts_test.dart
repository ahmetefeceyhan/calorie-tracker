import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';

/// `flutter test` app/ içinden çalışır → contracts/ bir üst klasörde.
Json _example(String name) => jsonDecode(File('../contracts/examples/$name.example.json').readAsStringSync()) as Json;

void main() {
  group('examples gidiş-dönüş (fromJson → toJson = aynı JSON)', () {
    final cases = <String, Json Function(Json)>{
      'classifier_output': (j) => ClassifierOutput.fromJson(j).toJson(),
      'geometry_features': (j) => GeometryFeatures.fromJson(j).toJson(),
      'gram_posterior': (j) => GramPosterior.fromJson(j).toJson(),
      'policy_decision': (j) => PolicyDecision.fromJson(j).toJson(),
      'meal_log': (j) => MealLog.fromJson(j).toJson(),
      'meal_log_free_text': (j) => MealLog.fromJson(j).toJson(),
      'agent_context': (j) => AgentContext.fromJson(j).toJson(),
      'agent_context_no_photo': (j) => AgentContext.fromJson(j).toJson(),
    };
    for (final MapEntry(key: name, value: roundTrip) in cases.entries) {
      test(name, () {
        final j = _example(name);
        expect(roundTrip(j), equals(j));
      });
    }
  });

  test('her örnek dosyasının bir gidiş-dönüş testi var', () {
    final files = Directory('../contracts/examples')
        .listSync()
        .map((f) => f.uri.pathSegments.last)
        .where((n) => n.endsWith('.example.json'))
        .map((n) => n.replaceAll('.example.json', ''))
        .toSet();
    expect(files, {
      'classifier_output',
      'geometry_features',
      'gram_posterior',
      'policy_decision',
      'meal_log',
      'meal_log_free_text',
      'agent_context',
      'agent_context_no_photo',
    });
  });

  test('enum wire adları şemadaki enum listeleriyle birebir aynı', () {
    List<Object?> schemaEnum(String schema, List<String> path) {
      Object? node = jsonDecode(File('../contracts/$schema.schema.json').readAsStringSync());
      for (final key in path) {
        node = (node! as Map)[key];
      }
      return (node! as Map)['enum'] as List<Object?>;
    }

    expect(ContainerType.values.map((e) => e.wire), schemaEnum('geometry_features', ['properties', 'container']));
    expect(
      DiameterSource.values.map((e) => e.wire),
      schemaEnum('geometry_features', ['properties', 'diameter_source']),
    );
    expect(SliderStart.values.map((e) => e.wire), schemaEnum('gram_posterior', ['properties', 'slider_start']));
    expect(PolicyAction.values.map((e) => e.wire), schemaEnum('policy_decision', ['properties', 'action']));
    expect(PolicySource.values.map((e) => e.wire), schemaEnum('policy_decision', ['properties', 'source']));
    expect(LabelType.values.map((e) => e.wire), schemaEnum('meal_log', ['properties', 'label_type']));
  });

  group('hatalı girdi FormatException fırlatır', () {
    test('uyumsuz schema_version', () {
      final j = _example('gram_posterior')..['schema_version'] = 2;
      expect(() => GramPosterior.fromJson(j), throwsFormatException);
    });

    test('bilinmeyen enum değeri', () {
      final j = _example('policy_decision')..['action'] = 'ask_twice';
      expect(() => PolicyDecision.fromJson(j), throwsFormatException);
    });

    test('768 olmayan embedding', () {
      final j = _example('classifier_output')..['embedding'] = [0.1, 0.2];
      expect(() => ClassifierOutput.fromJson(j), throwsFormatException);
    });
  });

  test('tabak bulunamayınca alan özellikleri null ama anahtarları toJson çıktısında', () {
    const g = GeometryFeatures(plateFound: false, container: ContainerType.none);
    final j = g.toJson();
    expect(j.containsKey('log_area_ratio') && j['log_area_ratio'] == null, isTrue);
    expect(GeometryFeatures.fromJson(j).toJson(), equals(j));
  });

  test('Nutrition.scaledTo 100 g değerlerini ölçekler', () {
    const n = Nutrition(kcal: 150, proteinG: 6, carbG: 18, fatG: 5, fiberG: 2);
    final s = n.scaledTo(250);
    expect([s.kcal, s.proteinG, s.carbG, s.fatG, s.fiberG], [375, 15, 45, 12.5, 5]);
  });

  test('localMinute: yerel saat, dakika hassasiyeti, ek yok', () {
    expect(localMinute(DateTime(2026, 1, 5, 7, 3, 59)), '2026-01-05T07:03');
    expect(AgentContext.fromJson(_example('agent_context')).now, DateTime(2026, 12, 20, 13, 5));
  });

  // Python'daki eşi: ml/tests/test_m5_dialogs.py::test_context_prompt_matches_dart.
  // Fine-tune edilmiş model cihazda eğitimdekiyle birebir aynı metni görmeli.
  test('AgentContext istem metni Python context_prompt ile aynı', () {
    expect(
      jsonEncode(AgentContext.fromJson(_example('agent_context')).toJson()),
      r'{"schema_version":1,"now":"2026-12-20T13:05","photo_id":"photo-1","candidates":[{"class_id":3,"name":"Kuru fasulye","prob":0.62},{"class_id":7,"name":"Pilav","prob":0.21},{"class_id":12,"name":"Nohut","prob":0.09}],"selected":{"class_id":3,"name":"Kuru fasulye","grams":250.0,"lo90_g":180.0,"hi90_g":340.0},"plate_diameter_cm":26.0}',
    );
  });
}
