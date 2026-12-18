import '../core/contracts.dart';

/// Kullanıcı ayarları. `model_state` deposunda `settings` adıyla saklanır: ayrı tablo gerekmez ve JSON yedeğine de
/// girer. Tanınmayan ya da bozuk kayıt varsayılanlara döner (model durumlarıyla aynı kural).
class AppSettings {
  static const defaultPlateDiameterCm = 26.0;

  /// Geometrinin (M2) ölçek için kullandığı tabak çapı.
  double plateDiameterCm;

  /// Çapın kaynağı: kullanıcı ayarlardan ya da ajanın sorusuna cevapla girdiyse `user_setting`.
  DiameterSource diameterSource;

  /// Serbest metin girişi için dil modeli (FunctionGemma, #28). Kapalıyken ya da model inmemişken her şey durum
  /// makinesiyle çalışır.
  bool llmEnabled;

  AppSettings({
    this.plateDiameterCm = defaultPlateDiameterCm,
    this.diameterSource = DiameterSource.defaultValue,
    this.llmEnabled = true,
  });

  static const type = 'settings', version = 1;

  Map<String, Object?> toJson() => {
    'type': type,
    'version': version,
    'plate_diameter_cm': plateDiameterCm,
    'diameter_source': diameterSource.wire,
    'llm_enabled': llmEnabled,
  };

  /// [j]'deki değerleri yükler; kayıt yoksa ya da tanınmıyorsa varsayılanlara döner.
  void restore(Map<String, Object?>? j) {
    final d = AppSettings();
    try {
      if (j != null && j['type'] == type && j['version'] == version) {
        d
          ..plateDiameterCm = (j['plate_diameter_cm']! as num).toDouble()
          ..diameterSource = DiameterSource.fromWire(j['diameter_source'])
          ..llmEnabled = j['llm_enabled']! as bool;
      }
    } on Object {
      // bozuk kayıt: varsayılanlar
    }
    plateDiameterCm = d.plateDiameterCm;
    diameterSource = d.diameterSource;
    llmEnabled = d.llmEnabled;
  }
}
