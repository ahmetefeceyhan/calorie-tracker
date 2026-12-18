import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/data/app_settings.dart';

void main() {
  test('toJson → restore gidiş-dönüş', () {
    final a = AppSettings(plateDiameterCm: 22, diameterSource: DiameterSource.userSetting, llmEnabled: false);
    final b = AppSettings()..restore(a.toJson());
    expect(b.toJson(), a.toJson());
  });

  test('kayıt yok, tanınmayan tür, eski sürüm ya da bozuk alan → varsayılanlar', () {
    for (final j in <Map<String, Object?>?>[
      null,
      {'type': 'm3', 'version': 1},
      {'type': 'settings', 'version': 99, 'plate_diameter_cm': 20},
      {'type': 'settings', 'version': 1, 'plate_diameter_cm': 'yirmi'},
    ]) {
      final s = AppSettings(plateDiameterCm: 30, llmEnabled: false)..restore(j);
      expect(s.toJson(), AppSettings().toJson(), reason: '$j');
    }
  });
}
