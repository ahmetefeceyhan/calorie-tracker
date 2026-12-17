# Sözleşme örnekleri

| Dosya | Ne için |
|---|---|
| `<şema>.example.json` | Her şemanın geçerli bir örneği. Python şemaya karşı doğrular (`ml/tests/test_contracts.py`), Dart `fromJson → toJson` gidiş-dönüşünü test eder (`app/test/core/contracts_test.dart`). Dosya adındaki `_` sonrası ek (ör. `meal_log_free_text`) aynı şemanın başka bir durumudur. |
| `m3_update_golden.json` | M3 golden: Python ve Dart aynı girdiden aynı sayıları üretmeli (`python -m kalori.m3_personal.make_golden`). |

Şema değişince örnekler aynı PR'da güncellenir. Zaman damgaları milisaniyeli UTC yazılır (`2026-12-17T12:30:00.000Z`) — Dart'ın `toIso8601String` çıktısıyla birebir aynı olsun diye.
