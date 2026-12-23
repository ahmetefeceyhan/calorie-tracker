# Ekler

_Sahibi: Hep birlikte (taslak: Rol C)_

## Ek A: Kurulum ve testler

Gerekenler ve komutlar depo kökündeki [README](../../README.md)'de. Kısaca `make setup`, `make test`, `make lint`.

## Ek B: Kişisel model ve bandit deneylerini yeniden üretme

`ml/` klasöründe, FPB verisi `data/raw/fpb/` altında olmalıdır. Çıktılar `ml/runs/` altına yazılır ve depoya girmez.

    python -m kalori.sim.run_learning_curve --users 200 --meals 50 --anchoring 0.3 --seed 0
    python -m kalori.sim.run_anchoring --users 150 --meals 50
    python -m kalori.sim.policy_run --users 200 --meals 50 --anchoring 0.3 --seed 0 --out ml/runs/bandit_policies.csv
    python -m kalori.sim.run_bandit_ablation --users 200 --meals 50
    python -m kalori.report.figures        # "report" extra'sı gerekir (matplotlib)

Figürler `docs/rapor/fig/` altındadır: öğrenme eğrisi ([rapor 06](06-m3-kisisel-model.md)) ve politika karşılaştırması
([rapor 07](07-m4-bandit.md)).

## Ek C: Belgeler

| Belge | İçerik |
|---|---|
| [YAPI.md](../YAPI.md) | klasörler, bağımlılık yönü, adlandırma |
| [ARAYUZLER.md](../ARAYUZLER.md) | JSON sözleşmeleri ve Dart modül arayüzleri |
| [LISANSLAR.md](../LISANSLAR.md) | veri, model ve paket lisansları |
| [DEMO.md](../DEMO.md) | demo senaryosu ve prova listesi |
| [YAYIN.md](../YAYIN.md) | v1.0 yayın adımları (APK, release, lisans notu) |
| [AJAN_DIYALOG.md](../AJAN_DIYALOG.md) | ajan diyalog kuralları |
