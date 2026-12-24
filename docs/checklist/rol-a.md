# Rol A — Sistem ve Ajan · Checklist

**Sahip olunan:** M5 (ajan), M7 (ekranlar + SQLite), uygulama iskeleti ve entegrasyon (`app/lib/bootstrap.dart`,
`core/fakes.dart`), CI, demo. **Rapor:** `docs/rapor/08-m5-ajan.md` (+ `03-mimari.md` taslağı).

**A'dan çıkanlar (16 Aralık kararı):**
- LiteRT'nin tamamı → **B**: PyTorch → LiteRT dönüşümü, fp16/int8 quantization, cihazda sınıflandırıcı (`app/lib/m1_recognition`), cihaz hız denemesi.
- M3 ve M4'ün tamamı → **C**: Dart portları (`app/lib/m3_personal`, `app/lib/m4_policy`) ve golden testleri dahil.

A bu modülleri **yazmaz**, `core/ports.dart` arayüzleri üzerinden **tüketir** ve `bootstrap.dart`'ta bağlar.

Her maddenin altındaki "→" satırı kabul kriteridir: o sağlanmadan kutu işaretlenmez.

---

## Faz 0 — Depo ve iskelet (şimdi)

- [x] Zip iskeleti repoya aktarıldı, yapı düzenlendi (`docs/YAPI.md`)
  → `make lint` ve `make test` yeşil (Python 17, Dart 5 test)
- [x] Bağımlılık denetimi: `tflite_flutter` → `flutter_litert`, `flutter_gemma` → `flutter_edge_ai`; paketler ilk kullanan PR'da eklenecek
- [x] Modül arayüzleri taslağı (`core/ports.dart`) + sahte modüller (`core/fakes.dart`) + `bootstrap.dart`
  → uygulama tüm modüller sahteyken açılıyor, `test/core/fakes_test.dart` yeşil
- [x] `main` branch'i oluşturuldu, iskelet PR #1 ile `main`'e alındı
- [x] Varsayılan branch `main` (Settings → General)
- [ ] Branch koruması (Settings → Branches → `main`): PR zorunlu, 1 onay, CODEOWNERS onayı, zorunlu kontroller `python-test`, `flutter-test`, `android`
  → private repoda yalnızca GitHub Pro/Team ile uygulanır (öğrenciler: GitHub Student Developer Pack)
- [x] B (@AbdullahCaber) ve C (@solakoglukoray) collaborator olarak davet edildi; CODEOWNERS ve `docs/IS_BOLUMU.md` dolduruldu
- [x] C davetini kabul etti → C'nin issue'ları (`rol:C`) ona atandı
- [x] `flutter create . --platforms=ios,android --project-name kalori_ajan --org io.github.ahmetefeceyhan` → `android/`, `ios/`
  → minSdk / iOS deployment target `docs/YAPI.md`'ye yazıldı; uygulama açılış testi (`test/m7_app/app_smoke_test.dart`) yeşil
- [x] Gerçek cihazda / emülatörde boş uygulama açılıyor (Android + iPhone)
  → iPhone (iPhone17,2, iOS 27) ve Galaxy Tab S6 Lite (Android 15), 23 Aralık; #3 kapandı
- [x] CI'da `android` (debug APK, artifact olarak) ve `ios` (simulator) job'ları açıldı
  → ilk PR'da GitHub Actions'ta üç job da yeşil olmalı
- [x] `scripts/issues.yaml` → 16 label, 6 milestone, 41 issue oluşturuldu; A ve B'nin issue'ları atandı
- [x] Milestone tarihleri sıkıştırılmış takvime göre güncellendi (bkz. "Takvim")

## Faz 1 — Entegrasyon omurgası (contracts v1 ile birlikte)

- [ ] `core/ports.dart` + `contracts/` B ve C ile birlikte gözden geçirilip **v1 olarak donduruldu** (dondurma PR'ı: C'nin 3 sorusu + adla besin arama; merge olunca işaretlenir)
  → üç rolün onayı olan PR; `contracts-v1` tag'i
- [x] `core/contracts.dart` şemalarla tam eşleşiyor: eksik alanlar (`diameter_source`, `ellipse`, `knn_mean_g`, `slider_start`, `MealLog`), `fromJson`/`toJson`, enum ↔ snake_case eşlemesi
  → her şema için `contracts/examples/` örneğini Dart'ta parse edip geri yazan test
- [x] `tools.json` ↔ `AgentTools` tutarlılık testi
  → araç adları ve zorunlu parametreler Dart arayüzüyle birebir; biri değişirse test kırılır
- [x] `AgentTools`'un gerçek implementasyonu (ports'ları ekranlara ve veritabanına bağlayan katman)
  → sahte modüllerle fotoğraf → günlük akışı uçtan uca çalışıyor

## Faz 2 — M7: ekranlar ve veri (LLM'siz akış)

- [x] Kamera ekranı (`image_picker`): çek / galeriden seç, fotoğrafı uygulama klasörüne kaydet (#10)
- [x] Sonuç ekranı: top-k çipleri, "Hiçbiri" → serbest metin (#10; serbest metnin ajandaki yolu #20'de)
- [x] Slider ekranı (#10'da temel sürümü var: dar/geniş aralık, moved/untouched): varsayılan = `mean_g`, sınırlar = `[lo90_g, hi90_g]`, `slider_start` (anchoring önlemi 1)
  → dokunulmadıysa `label_type = slider_untouched`, oynandıysa `slider_moved`, "tarttım" → `weighed`
- [x] Günlük ekranı: günün öğünleri, kcal + protein/karb/yağ toplamı
  → MVP kriteri 3: toplamlar elle hesapla aynı (test)
- [x] Ayarlar: tabak çapı, LLM aç/kapa, dışa/içe aktar, verileri sil
  → ayarlar `model_state` deposunda `settings` adıyla; yeniden açılışta geri geliyor, yedeğe giriyor
- [x] SQLite şeması (`sqflite`): `meals` + `model_state` (M3/M4 durumu; k-NN M3'ün durumunun içinde) + sürüm/migration (#19)
  → `sqflite_common_ffi` ile birim testleri; uygulama kapanıp açılınca M3/M4 durumu korunuyor
- [x] JSON dışa/içe aktarma (`meal_log.schema.json`) (#19)
  → dışa aktar → sil → içe aktar = aynı veri (round-trip testi)
- [x] Model indirme ekranı: ilk açılışta indir, ilerleme, SHA-256 doğrulama, yeniden deneme; LLM'siz mod
  → indirme listesi `app/assets/models/manifest.json` (şimdilik boş; modeller Releases'a çıkınca B ve A satır ekler)
  → bozuk dosya reddediliyor; LLM modeli inmeden uygulama durum makinesiyle tam çalışıyor

## Faz 3 — M5: durum makinesi (varsayılan yol)

- [x] Durum makinesi tüm dallar: düşük güven → top-k; seçim değişti → yeniden tahmin; "hiçbiri"/serbest metin →
      `lookupNutrition(name:)`; tabak yok → `ask_plate`; quick log / auto accept; kullanıcı iptali
  → her dal için ayrı test (`test/m5_agent/`), çağrı sırası doğrulanıyor
- [x] Ödül hesabı ve `QuestionPolicy.reward` çağrısı (taps, saniye, hata, sınıf düzeltmesi) — formül C'den
  → #20: `policyReward` = `bandit.py` `reward()` + `m4.yaml` ağırlıkları (iki dilde aynı sayı testi); C formülü
    değiştirirse ikisi birlikte güncellenir
- [x] MVP: fotoğraf → top-k → slider → günlük, LLM **olmadan**, iki platformda
  → iki cihazda elle denendi; MVP #2 (slider → M3 → sonraki tahmin) `test/bootstrap_test.dart`'ta; `v0.1-mvp` (#33)
  → `docs/YOL_PLANI.md` MVP kriterleri 1–4

## Faz 4 — M5: LLM ajanı

- [x] Test seti ÖNCE: elle yazılmış/gözden geçirilmiş serbest metin → beklenen araç çağrıları (`data/m5_agent/dialogs_test.jsonl`)
  → gerçek 25 sınıfa çevrildi ve gözden geçirildi (#97)
  → #27: 72 kayıtlık taslak + kurallar (`docs/AJAN_DIYALOG.md`) hazır; A gözden geçirince işaretlenir (en geç 20 Aralık: #28'deki koşudan önce)
- [ ] Sentetik diyalog üretimi (`ml/src/kalori/m5_agent/generate_dialogs.py`, GPU'da büyük açık model)
  → #27: şablon üretimi + doğrulama + sızıntı kontrolü + metrikler (`evaluate.py`) hazır; parafraz #28'in Colab oturumunda, fine-tune'dan hemen önce yapılır
- [x] FunctionGemma 270M LoRA fine-tune (`finetune_functiongemma.py`)
  → araç adı doğruluğu, argüman tam eşleşme, geçersiz JSON oranı: fine-tune öncesi / sonrası tablo
  → Colab T4: geçersiz %30,6 → %0, araç adı %4,2 → %84,7, tam eşleşme %4,2 → %65,3 (`08-m5-ajan.md`)
- [x] `.litertlm`'e dönüştürme + Releases'a yükleme (SHA-256 ile)
  → `m5-fg-v1`, `m5_functiongemma_dyn8.litertlm` (287 MB); manifest'te
- [x] `flutter_edge_ai` entegrasyonu (`m5_agent/llm_agent.dart`): `tools.json` → fonksiyon bildirimleri
  → `edge_ai_backend.dart`; tablette GPU ile medyan 4,7 sn (`09-degerlendirme.md`)
- [x] Düşme: zaman aşımı (10 sn; ilk tasarımda 3 sn, cihaz ölçümüyle artırıldı), yükleme hatası, şemaya uymayan çağrı → `StateMachineAgent`
  → her düşme nedeni için test; düşme oranı loglanıyor
  → `LlmAgent` + `LlmStats` (`llm_agent.dart`), testler `test/m5_agent/llm_agent_test.dart`; gerçek modelle cihaz
    ölçümü #34'te

## Faz 5 — Ölçüm, demo, rapor

- [ ] LLM düşme senaryoları (bilerek bozulmuş model, uçak modu, düşük bellek)
  → kodda: `busy` (süren üretim), `disabled` (art arda 3 hata ya da bellek uyarısı); sahte modelle testli. Gerçek modelle
    bozuk dosya tablette denendi: `loadError`, çökme yok, ikinci denemede yeniden yükleme yok (`08-m5-ajan.md`).
    Uçak modu ve düşük bellek yalnızca sahte modelle denendi
- [ ] Gecikme (foto → sonuç, ms), bellek (MB), pil — en az 1 iPhone + 1 Android, tablo `docs/rapor/09-degerlendirme.md`'ye
  → gecikme ve bellek iki cihazda ölçüldü (#93, #99); pil ve dil modeliyle ölçüm kaldı (#34)
- [ ] Demo senaryosu + prova (tartı ile birkaç örnek)
- [ ] `docs/rapor/08-m5-ajan.md`; `03-mimari.md` taslağı (bileşen diyagramı = `docs/YAPI.md` bağımlılık şeması)
  → ikisinin de taslağı yazıldı; 08'de fine-tune ve cihaz sonuç tabloları, 03'te diyagram figürü eksik

---

## Teslim alacakların (B ve C'den)

| Ne | Kimden | Nasıl teslim | A'nın işi |
|---|---|---|---|
| `FoodClassifier` impl + `.tflite` + SHA-256 | B | PR (`app/lib/m1_recognition`) + Release | `bootstrap.dart`'ta bağla, indirme listesine ekle |
| `preprocessing.json` dolu (v2) | B | contracts PR | — (B kendi Dart tarafında uygular) |
| `GeometryEstimator` impl | B | PR (`app/lib/m2_geometry`) | `bootstrap.dart`'ta bağla |
| `PortionModel` impl + `m3_priors.json` | C | PR (`app/lib/m3_personal`, `app/assets/models`) | bağla; `toJson` → SQLite `m3_state` |
| `QuestionPolicy` (LinTS) impl + ödül formülü | C | PR (`app/lib/m4_policy`) | bağla; `toJson` → SQLite `m4_state`; `reward` çağrısı |
| `NutritionTable` impl + CSV | C | PR (`app/lib/m6_nutrition`, `app/assets/nutrition`) | bağla |

## Senin verdiklerin

- `core/ports.dart` + `core/fakes.dart`: herkes ilk günden sahte modüllerle çalışan bir uygulamaya kod ekler.
- Kalıcılık: `toJson()` çıktılarını saklamak ve açılışta geri yüklemek. (Geri yükleme için ports'a `fromJson` eşdeğeri — Faz 1'de C ile kararlaştır.)
- Cihaz: build'ler, gerçek cihazda test, ölçümler.

## Takvim

Teslim **30 Aralık** (kesinleşmedi) — `docs/YOL_PLANI.md`: H1 17–18 · H2 19–21 · H3 22–24 · **H4 MVP 25–27** · H5 28–29 · H6 30 Aralık.

A için kritik yol:
1. **18 Aralık akşamı:** Faz 1'in ilk maddesi — `ports.dart` + `contracts/` B ve C ile donmuş olmalı. Gecikirse B ve C'nin Dart portları kayar.
2. **H2 (19–21):** FunctionGemma test seti elle yazılır, diyalog üretimi GPU'da başlatılır (Faz 4 uzun sürer; ekranlarla paralel koşar).
3. **H3 (22–24):** durum makinesi tüm dallarıyla + SQLite → H4'te yalnızca gerçek modülleri bağlamak kalır.
4. **H4 (25–27):** fine-tune + `flutter_edge_ai` entegrasyonu ve MVP aynı aşamada; MVP önceliklidir (LLM'siz akış her durumda çalışmalı).
