# Modüller Arası Arayüzler (v1, 18 Aralık'ta dondu)

Tek doğru kaynak `contracts/*.schema.json` dosyalarıdır; bu belge özetidir. Örnekler `contracts/examples/` altında ve Python + Dart testlerinde kullanılır.

| Sözleşme | Üreten | Tüketen | Dosya |
|---|---|---|---|
| Sınıflandırıcı çıktısı | M1 | M3, M4, M5, k-NN | `classifier_output.schema.json` |
| Geometri özellikleri | M2 | M3, M4 | `geometry_features.schema.json` |
| Gramaj posterior'u | M3 | M4, M5, slider | `gram_posterior.schema.json` |
| Politika kararı | M4 | M5 | `policy_decision.schema.json` |
| Öğün kaydı | M7 | SQLite, dışa aktarım | `meal_log.schema.json` |
| Araç imzaları | M5 | LLM + durum makinesi | `tools.json` |
| Ajanın bağlamı | M5 | FunctionGemma (eğitim + cihaz) | `agent_context.schema.json` |
| Ön işleme | M1 (Python) | M1 (Dart) | `preprocessing.json` |

## Dart modül arayüzleri (`app/lib/core/ports.dart`)

Sözleşmeler modüller arasında akan **veriyi**, ports ise uygulamanın modülleri **nasıl çağırdığını** tanımlar.
İkisi birlikte donar ve birlikte değişir.

| Arayüz | Uygulayan | Metotlar | Sahte sürüm |
|---|---|---|---|
| `FoodClassifier` | M1 (B) | `load()`, `classify(imagePath) → ClassifierOutput` | `FakeFoodClassifier` |
| `GeometryEstimator` | M2 (B) | `measure(imagePath, plateDiameterCm) → GeometryFeatures` | `FakeGeometryEstimator` |
| `PlateSplitter` (#36, isteğe bağlı) | M2 (B) | `split(imagePath) → List<String>`: ≥2 ayrı kap varsa kırpılmış fotoğraflar, yoksa boş | yok (`AppServices.splitter` null → her fotoğraf tek öğün) |
| `PortionModel` | M3 (C) | `posterior(classId, cls, geo) → GramPosterior`, `update(..., grams, labelType)`, `toJson()`, `restore(state)` | `FakePortionModel` |
| `QuestionPolicy` | M4 (C) | `decide(PolicyContext) → PolicyAction`, `reward(action, PolicyContext, r)`, `toJson()`, `restore(state)` | `RulePolicy` |
| `NutritionTable` | M6 (C) | `load()`, `per100g(classId) → Nutrition?`, `per100gByName(name) → Nutrition?` | `FakeNutritionTable` |

## Sabit kararlar
- Sınıf kimlikleri: `contracts/classes.json` sırası (0–24). Sıra **asla** değişmez.
- Gramaj her yerde **gram** (float); M3 içi hesaplar log-gram uzayında.
- Embedding: 768 boyutlu, L2-normalize, float32. PCA'sını **M3 kendisi** alır (aşağıda); geometri çıktısında embedding yok.
- Olasılıklar kalibre edilmiş (temperature scaling sonrası) ve toplamı 1.
- Her JSON'da `schema_version`; uyumsuz sürüm → tüketici hata verir.

## 18 Aralık kararları

### M3 özellik vektörü `x` (sahibi C)
- `x`'i `PortionModel` kendisi kurar: `posterior(classId, cls, geo)` ve `update(...)` ham `ClassifierOutput` ve
  `GeometryFeatures` alır. Telefonda M2 yalnızca fotoğrafı gördüğü için embedding'i M2 taşıyamaz;
  `geometry_features.embedding_pca` bu yüzden kaldırıldı.
- PCA: C fit eder, öncülü fit ettiği görüntülerin (FPB + Nutrition5k, kapsama için TF-25 train) M1 embedding'leriyle.
  Embedding'ler B'nin M1 modeliyle çıkarılır (`ml/src/kalori/m1_recognition`). B'nin son modeli gelene kadar
  hazır SigLIP2-base embedding'leri kullanılır, son model gelince PCA ve öncül yeniden fit edilir.
  Boyut `ml/configs/m3.yaml: pca_dim`. Çıktı: `app/assets/models/m3_pca.json` (ortalama + bileşenler).
- **Kesin tanım** (14 boyut, `pca_dim = 8`; #35 hacim alanları 11 boyutlu eski vektörün SONUNA eklendi, ilk 11 indeks aynı):
  `x = [plate_found, plate_found ? log(A) − ref : 0, container == bowl, embedding_pca[0..7],
  volume_found, volume_found ? log_volume_ratio − ref_v : 0, volume_found ? depth_log_area_ratio − ref_d : 0]`
  - `log(A) = log_area_ratio + 2·log(plate_diameter_cm) + log(π/4)` (A = yemek alanı, cm²).
  - `ref`: tek global sabit, öncülün fit edildiği tüm eğitim verisinin ortalama `log(A)` değeri; `m3_priors.json`'da durur.
  - `volume_found = plate_found ∧ iki alan da null değil ve sonlu` (NaN/inf = eksik; Dart portu da aynısını yapar). Biri eksikse üç terim de 0
    (B'nin #35 notu: eksik değer 0 + "var mı" bayrağı). Bu iki alan ölçekten bağımsızdır; `plate_diameter_cm` onlara girmez.
  - `ref_v`, `ref_d`: eğitimde hacmi olan satırların ortalaması; `m3_priors.json: log_volume_ref`, `depth_log_area_ref`.
  - Sınıf farkları `x`'te değil, sınıf başına sabit terimde (`μ_c`) kalır.
- Python'da `x`'i üreten tek bir fonksiyon olur; Dart portu aynı sayıları üretir (golden test, `contracts/examples/`).
- PCA izdüşümü: `pca[i] = components[i] · (embedding − mean)`. Python: `kalori.m3_personal.features.build_x`.

### Genel öncül asset'leri (sahibi C, #16)
- `app/assets/models/m3_priors.json`: `version`, `pca_version`, `attribution`, `feature_names`, `log_area_ref`,
  `log_volume_ref`, `depth_log_area_ref`, `classes[]` (`class_id`, `name`, `mu`, `beta[14]`, `var`, `typical_g`, `origin` = fpb | n5k | portion,
  `n_portions`). `log g = mu + beta·x`, artık varyansı `var`.
- `app/assets/models/m3_pca.json`: `version`, `attribution`, `embedding_model`, `mean[768]`, `components[8][768]`.
  Embedding modeli (`m1_meta.json: model_id`) değişirse yeniden fit edilir: `python -m kalori.m3_personal.prior_fit`.
- **Kaynak ve lisans:** öncül Food Portion Benchmark (ISSAI, CC BY-NC 4.0) ve Nutrition5k (Google, CC BY 4.0)
  verisinden, PCA Food Portion Benchmark ve TurkishFoods-25 (Apache-2.0) görüntülerinden türetildi.
  **Ticari kullanıma kapalı**; ticari dağıtım olursa FPB'siz yeniden üretilmeli.
  Hacim özellikleri için FPB görüntüleri `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` ile işlendi (yalnız
  eğitim verisi üretmek için; aynı modelin dyn8 türevi M2 için `m2-depth-v1` release'inden dağıtılıyor). Lisansı:
  yukarı akış README'si "Small = Apache-2.0" diyor, ama bu metric checkpoint'in model kartında lisans alanı **yok** ve
  Hypersim eğitim verisinin lisansı doğrulanmadı (`docs/LISANSLAR.md`).
- **Veri bölmesi:** öncül ve PCA, FPB tabaklarının %30'unu (`dish_holdout_share`) görmeden fit edilir; simülasyon
  ve değerlendirme yalnız bu tabakları kullanır (`m3_personal/datasets.py: fit_dishes / holdout_dishes`).
- **Hacim özellikleri (G-006) sonucu:** FPB eğitiminde tabağı bulunan 368 satırın 314'ünde hacim alanları hesaplandı
  (tabak bulunmayan 1001 satırda yok). Porsiyon bazlı CV log-gram RMSE: β=0 0,634; yalnız hacim 0,632; geometri+hacim
  0,631; tümü (PCA dahil) 0,609. Fark gürültü içinde ve eğimler ~0 olduğu için **β=0 kaldı**; `x` 14 boyutlu, hacim
  terimleri hazır. Python tarafı HF modeli, telefon .tflite (dyn8) kullanır; fark ölçülmeli.
- **Geçici durum:** Geometri ve PCA katsayıları şu an 0. B'nin tabak bulma iyileştirmesi ve #35 (derinlikten çap)
  gelince FPB ile yeniden fit edilecek; #40'taki tartılı telefon fotoğrafları ek doğrulama olacak. PCA FPB içinde
  hatayı az azaltıyor (porsiyon bazlı CV, log-gram RMSE 0,634 → 0,612) ama farklı tarzdaki fotoğraflarda tahmini
  2-3 kat kaydırabildiği için kapalı. Tahmin şimdilik sınıf öncülü + kullanıcı etiketlerinden (ve k-NN) gelir.
- **Yeniden fit:** `cd ml && python -m kalori.m3_personal.prior_fit --features geometry` (ya da `all`; bayrak yoksa
  beta = 0). M2 kodu, M1 modeli ya da eşleme tablosu değiştiyse ham özellikler kendiliğinden yeniden çıkarılır
  (~25 dk; `data/raw/` altında FPB, Nutrition5k metadata, TurkishFoods-25, `models/m1_dyn8.tflite` gerekir; ek
  paket `ai-edge-litert pyarrow`).
- **#35 sonucu (B):** derinlikten tabak **çapı** güvenilir çıkmadı (masa üstünde ±%25–30), `plate_diameter_cm`
  varsayılan/kullanıcı ayarı olarak kalıyor. Bunun yerine `geometry_features`'a **isteğe bağlı** iki alan geldi:
  `log_volume_ratio` = log(hacim / çap³) ve `depth_log_area_ratio`; ikisi de ölçekten bağımsız. FPB'de porsiyon
  sıralamayı 0,51 → 0,65'e çıkarıyor (`docs/rapor/05-m2-geometri.md`). Derinlik modeli indirilmemişse ya da tabak
  bulunamazsa alanlar yok/null → M3 bunları `x`'e eklerken eksik değeri 0 (+ "var mı" bayrağı) olarak almalı. FPB için
  ham değerler: `python -m kalori.m2_geometry.eval_volume` (`runs/m2_volume/components.csv`: `dm_vol`, `dm_area3d`).
- `diameter_source` (depth | user | default) `x`'e **girmez**; varsayılan çapta alan terimi sıfırlanmaz.
- Kullanıcı-sınıf sapmasının öncül varyansı `max(0,04, var − 0,18)`: geniş öncüllü sınıf etiketle daha hızlı düzelir.
  Dart portu (`PersonalGramModel`) aynısını uygular.

### `past_corrections` (M4 bağlamı, hesaplayan A)
- `QuestionPolicy.decide/reward` artık `PolicyContext` alır (`policy_decision.context` ile alan alan aynı).
  M5 kurar: `app/lib/m5_agent/policy_context.dart`.
- `margin12 = p(top-1) − p(top-2)` (tek aday varsa p(top-1)).
- `past_corrections = (k + m·p0) / (n + m)`
  - `n`: kullanıcının **top-1 tahmini bu sınıf olan** son 20 öğünü (20'den azsa hepsi).
  - `k`: bu öğünlerden sınıfın düzeltildiği öğün sayısı.
  - `m = 5`, `p0 = 0.2` (tek bir config değerinde durur). Geçmiş yoksa sonuç `p0`.
  - Simülatör (C) birebir aynı tanımı kullanır.
- Uygulama: `meal_log.top1_class_id` (isteğe bağlı) sınıflandırıcının top-1 tahminini tutar. Dart
  `PastCorrections.of` (`app/lib/m5_agent/policy_context.dart`), Python `kalori.m4_policy.past_corrections`;
  değerler `ml/configs/m4.yaml: past_corrections`. İki dil aynı senaryolarla test ediliyor.
  `top1_class_id`'si olmayan öğün (fotoğrafsız ya da eski) sayılmaz.

### Dart portu (M3, #32)
- `app/lib/m3_personal/`: `features.dart` (`buildX`, `Pca`, `M3Refs`), `bayes.dart` (`BayesLinear`), `personal_model.dart`
  (`PersonalGramModel`, `M3Assets`, `PersonalPortionModel implements PortionModel`).
- Bağlama (A, `bootstrap.dart`): `portion: await PersonalPortionModel.load()` (asset'ler `assets/models/m3_priors.json` ve
  `m3_pca.json`; `read:` verilerek test edilebilir). Açılışta `restore(state)`, her `update`'ten sonra `toJson()`.
- Durum JSON'u: `{type: "m3_personal", version: 2, priors_version, pca_version, lam, eta, n_labels, memory}`. Sürüm
  (v1 dahil), öncül ya da PCA farkı, bozuk/tekil matris, negatif sayaç, boyut uyuşmazlığı, bozuk k-NN belleği
  (NaN, sıfır embedding, tutarsız boyut, bilinmeyen sınıf) → hata fırlatmadan HEPSİ sıfırlanır.
- `x` sonlu değilse `update` `ArgumentError` fırlatır; tabak bulundu ama `log_area_ratio` ya da çap sonlu/pozitif değilse
  tabak bulunmamış sayılır (Python `build_x` ile aynı). `posterior.slider_start = posterior`.
- **Güncelleme gürültüsü (K-081):** `update` etiket gürültüsüne sınıf varyansını değil tabak-içi artık varyansı (`resid_var`)
  küçülmeyle çarparak ekler (Python `update_noise="resid"`, varsayılan). Posterior formülü değişmedi; yalnız öğrenme hızı
  (geniş sınıflarda etiketler daha hızlı çeker). Dart `PersonalGramModel.update` aynısını yapar, golden eşleşir.
- **k-NN (#25):** `app/lib/m3_personal/knn.dart` (Python: `knn.py`, `model.py`). Kullanıcının aynı sınıftaki geçmiş
  öğünleri ham embedding (kosinüs) + log alan oranıyla eşleşir (k=3, alan ağırlığı 2; alan düzeltmesi ±0,7 log ile
  sınırlı, sahte tabak tespiti tahmini patlatmasın; tabaksız komşu `MISSING_AREA_GAP` kadar uzak). Posterior
  ortalaması Bayes ile k-NN'in ters-varyans birleşimidir (`combine`), aralık (`log_std`) Bayes'ten gelir;
  `knn_mean_g` komşu varsa dolu; **sınıfta bellekte en az 3 kayıt yoksa k-NN devreye girmez** (`minRecords`/`MIN_RECORDS`,
  `knn_mean_g = null`, yalnız Bayes). Belleğe yalnız `slider_moved` ve `weighed` girer (`slider_untouched` kendi
  tahminimizin yankısı), sınıf başına en fazla 20 kayıt. Tahmin için tabak alanı: `plate_found` ve `log_area_ratio`
  sonluysa o, değilse yok (`build_x`'in `plate_found` kuralıyla aynı: çap da sonlu ve pozitif olmalı).
  Sorgu embedding'i geçersiz (sıfır, NaN) ya da boyutu bellektekinden farklıysa komşu yok sayılır (`knn_mean_g = null`);
  `update` bozuk embedding/alan/gramı Bayes'i de güncellemeden reddeder (`ArgumentError`, atomik).
- **Durum boyutu (A için):** k-NN satırı 768 sayıdır. Embedding 5 ondalığa yuvarlanır (≈6 KB/satır) ve sınıf başına en
  fazla 20 kayıt tutulur: tipik kullanıcıda (≈8 sınıf) ≲1 MB, en kötü durumda (25 sınıf) ≈3 MB `m3_state` JSON'u.
  Her `update`'ten sonra yazıldığı için ağır bulunursa sınır (`defaultMaxPerClass`) düşürülür; Python `MAX_PER_CLASS`
  ile birlikte değişmeli. `restore`, bellek boyutu PCA'nın beklediği embedding boyutuna uymuyorsa her şeyi sıfırlar.
- Golden: `ml/src/kalori/m3_personal/make_model_golden.py` → `app/test/m3_personal/m3_model_golden.json` (sentetik öncül,
  β ≠ 0, k-NN'li 45 adım; eşik altı/üstü, tahliye, eşit mesafe dahil). Python (`ml/tests/test_m3_model_golden.py`) ve Dart (`personal_model_golden_test.dart`) aynı sayıları
  1e-9 içinde üretir. Öncül/PCA ya da model formülü değişince: `python -m kalori.m3_personal.make_model_golden`.

### M4 — `LinTSPolicy` (Dart, `app/lib/m4_policy/bandit.dart`)
- `QuestionPolicy`'yi uygular; ilk `warmup` (10) güncellemeye kadar `rulePolicy` (eşikler `m4.yaml: rules`), sonra
  lineer Thompson sampling. `lastSource` son kararın kaynağı (`rules`/`bandit`) → `policy_decision.source`.
  `decide` öğrenmez; `reward(action, ctx, r)` yalnız `r` ve bağlam sonluysa günceller (aksi `ArgumentError`).
- **Ödül (A için; `policyReward` zaten bunu yapar, `app_agent_tools.dart: updatePersonalModel`):**
  `r = -(0,05·taps + 0,01·saniye + 1,0·|logErr| + 1,0·sınıf_düzeltildi)` (ağırlıklar `ml/configs/m4.yaml: reward`;
  Python `m4_policy/bandit.py: reward`). Her karar için öğün kaydedildikten sonra TEK KEZ `policy.reward(karar.action,
  karar.context, r)` çağrılır (karar yoksa çağrılmaz). Girdiler: `taps` ve `saniye` = fotoğraftan kayda kadar kullanıcı
  etkileşimi (`meal.interaction`); `sınıf_düzeltildi` = kullanıcı top-1 sınıfı değiştirdi; `logErr = log(kaydedilen gram) −
  log(modelin gösterdiği tahmin)` (`logError(servedG, meal.predictedG)`, tahmin yoksa 0). Gerçek gram cihazda bilinmez,
  yani ödül GÖZLENEN hatayla verilir: tahmini olduğu gibi kabul eden etkileşim (`quick_log`, dokunulmayan slider)
  hatasız görünür. Bu bilinen bir yanlılıktır; alternatifi (kabul edilen tahmini modelin beklenen hatası
  `log_std·√(2/π)` ile cezalandırmak) #38'de denendi: gerçek-hata ödülüyle ölçülen performans daha KÖTÜ çıktı
  (öğün 31-50: −0,0043 [−0,0064; −0,0021]); gönderilen ödül tanımı değişmiyor.
- **Kural eşikleri (A için; `RulePolicy`/`gramStep` aynı eşikleri kullanır):** simülasyonda posterior `log_std` öğün
  1-10'da medyan 0,42, 31-50'de 0,32 (sınıfın artık varyansı tabanı; etiketle çok azalmaz; 31-50'de %10'luk dilim bile 0,31). Bu yüzden
  `quick_log_log_std` = 0,10 (ve 0,30'a kadar her değer) hiç tetiklenmez: `quick_log` kuralla asla seçilmez;
  0,33'e çıkarılınca tetiklenir ama kural politikası kötüleşir (≈−0,003). `wide_log_std` = 0,35 öğün
  1-10'un %95'inde, 31-50'nin %14'ünde geniş slider seçtirir; 0,6'ya çıkarmak farkı +0,001 değiştirir. Eşikleri değiştirmeyi
  ÖNERMİYORUM (fark küçük); bilmen gereken: kural politikası bandit'ten ve hiç sormamaktan ≈0,02 geride.
- Durum: `{type: 'm4_bandit', version: 1, lam, t, actions: {<eylem>: {B: 6x6, f: 6}}}`. `restore` sürüm/tür/sayaç/boyut/
  sonluluk/simetri/pozitif tanımlılık ve `lam` uyumsuzluğunda (öncül değişti) atmadan sıfırlar; `t` JSON'da `3.0`
  gelse de tam sayı değerliyse kabul edilir. `decide` sonlu olmayan bağlamda ya da sayısal olarak bozulmuş B'de kurala düşer. `RulePolicy`'nin yerine geçmek A'nın kararı
  (`bootstrap.dart`); portta değişiklik yok.
- Golden: `app/test/m4_policy/m4_bandit_golden.json` (aynı standart normaller + güncellemelerle aynı eylem dizisi, B/f
  1e-9 içinde). Değişince: `python -m kalori.m4_policy.make_bandit_golden`.

### Anchoring önlemleri ve etiket türleri (M3 ↔ A, #37)
Kullanıcı slider'da gösterilen tahmine yaklaşır (anchoring); model o etiketle öğrenirse kendi tahminini öğrenir. Üç önlem:
1. **`slider_start`:** `posterior` (varsayılan, tahmin gösterilir) ya da `class_prior` (tahmin gizli, slider aralığın
   ortasından başlar, kaydırmadan kaydedilemez). M3 şu an hep `posterior` döndürür; A `class_prior` ÜRETMEZ.
   Simülasyon sonucu (#37): sınıf öncülünden başlatma, 10+ etiketle tahmin hatasını artırıyor (aşağıda). Öneri:
   uygulanmasın (`ml/configs/m3.yaml: class_prior_start_prob` 0,15 yalnız simülasyon varsayımıdır, uygulamada kullanılmaz).
2. **`label_type`:** `slider_moved` (kullanıcı oynattı), `slider_untouched` (dokunmadı; gösterilen tahminin yankısı).
   M3 untouched etiketi zayıf sayar (gürültü varyansı 0,16 > 0,04) ve k-NN belleğine KOYMAZ. A bu ayrımı doğru
   yazmazsa (dokunulmayanı moved diye gönderirse) hata artar.
3. **`weighed`:** kullanıcı tartıp gramı yazdı; en güçlü etiket (varyans 0,005), k-NN belleğine girer.
A için kural: `label_type` her zaman gerçeği yansıtsın; `update(...)`'e tabaktaki gram (yenilen oran değil) verilir.
Simülasyon (150 kullanıcı x 50 öğün, α = gösterilene yaklaşma payı, 10+ etiket, tahminin gerçek grama log-MAE'si):
önlemsiz 0,164 (α=0) → 0,180 (α=0,3) → 0,255 (α=0,8): anchoring şiddeti her önlemden daha etkili. Önlem 2 (untouched
işareti) hatayı azaltır: 3+ etiketle α≥0,15'te anlamlı, 10+ etiketle ≈0,002-0,003 ve %95 GA 0'ı içerir; önlem 3 (weighed
işareti) etkisi çok küçük, yalnız yüksek α'da anlamlı (tartma nadir, %5); önlem 1 zarar verir (10+ etiketle α=0,3'te
+0,007, α=0,6'da +0,012; %95 GA 0'ı dışlar). Altı α ve üç önlem için çoklu karşılaştırma düzeltmesi yok. Sınıf öncülünden
başlatılan slider'da kullanıcının etiketi, tahmin kadar gürültüsüz biçimde öncüle yaklaşır: bu bir simülasyon varsayımıdır.
Komut ve tablo: `ml/src/kalori/sim/run_anchoring.py`.

### Kalıcılık (`toJson` / `restore`)
- `toJson()` yalnızca **kullanıcı durumunu** yazar (M3: kişisel parametreler + k-NN hafızası; M4: bandit A, b,
  sayaçlar). Genel öncül ve PCA asset'ten yüklenir, JSON'a girmez.
- JSON'da `type` ve `version` anahtarları zorunlu. `restore(state)` tanımadığı `type`/`version` gelirse hata
  fırlatmaz, durumu sıfırlar (kişisel model kaybolur, uygulama çalışır).
- M3'te `version`, `m3_priors.json` ve `m3_pca.json`'ın `version` alanlarını da içerir: PCA ya da öncül yeniden fit
  edilince eski `θ` yanlış uzayda kullanılmaz, model sıfırdan başlar.
- A: her `update_personal_model`'den sonra `toJson` → SQLite (`m3_state`, `m4_state`); açılışta `restore` (#19).

### Adla besin arama
- `NutritionTable.per100gByName(name)`: "Hiçbiri" yolu ve ajanın `lookup_nutrition(name)` çağrısı. Büyük/küçük harf ve
  Türkçe karakter farkını yok sayar (`gozleme` = `gözleme`); bulunamazsa null.

