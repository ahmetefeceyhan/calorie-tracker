# Rol C — Öğrenme ve Karar · Checklist

**Sahip olunan:** M3, M4 (Python + Dart **tamamı**), M6, simülasyon.
**Rapor:** `docs/rapor/06-m3-kisisel-model.md`, `docs/rapor/07-m4-bandit.md`.
**Dart'ta uyguladığın arayüzler:** `PortionModel`, `QuestionPolicy`, `NutritionTable` (`app/lib/core/ports.dart`).

> 16 Aralık: M3 ve M4'ün Dart portları ve golden testleri tamamen C'ye geçti (önceden A ile ortaktı).

## Veri ve M6
- [ ] FPB + Nutrition5k hazırlığı, "kullanıcı" gruplarına bölme
- [ ] 25 yemek için besin tablosu (TürKomp + tarif varsayımları, kaynak sütunu) → `app/assets/nutrition/turkishfoods25.csv`
- [ ] `app/lib/m6_nutrition`: CSV'yi okuyan `NutritionTable` (+ `per100gByName`: Türkçe karakter/büyük harf farkını yok say)

## M3 — Kişisel gramaj modeli
- [ ] Sınıf eşleme tablosu (TF-25 → FPB/N5k)
- [ ] `x` özellik vektörünün kesin tanımı → `docs/ARAYUZLER.md` "M3 özellik vektörü" (öneri orada)
- [ ] PCA fit (FPB + N5k + TF-25 train M1 embedding'leri) → `app/assets/models/m3_pca.json`
- [ ] Genel gramaj öncülü: μ_c, β_c, σ²_c fit'i → `app/assets/models/m3_priors.json`
- [ ] Kişisel hiyerarşik Bayesçi model (kapalı form güncelleme), %90 aralık → slider sınırları
- [ ] k-NN hafızası ve posterior ile birleştirme
- [ ] Anchoring simülasyonu ve 3 önlem
- [ ] `app/lib/m3_personal`: `PersonalGramModel` portu → `PortionModel` (`toJson`/`restore`: yalnızca kullanıcı durumu, `type`+`version`)
  → `contracts/examples/` golden testleri Python ve Dart'ta yeşil

## M4 — Soru politikası
- [ ] Contextual bandit (LinTS), kural politikası öncülü, regret deneyleri
- [ ] Ödül formülü (taps, saniye, log hata, sınıf düzeltmesi) → A'ya yazılı (M5 çağırıyor)
- [ ] `app/lib/m4_policy`: LinTS portu → `QuestionPolicy(decide(PolicyContext), reward(…), toJson, restore)` (`RulePolicy` zaten var)
- [ ] Simülatörde `past_corrections` tanımı ARAYUZLER.md'dekiyle aynı
  → golden test: aynı seed + bağlam → aynı karar

## Simülasyon ve değerlendirme
- [ ] Sanal kullanıcı simülatörü (`ml/src/kalori/sim/`)
- [ ] Öğrenme eğrisi deneyleri (0/1/3/5/10 etiket)
- [ ] Anchoring ablation; bandit ablation (hep top-k / hiç sorma / kural / bandit)
