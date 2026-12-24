# Değerlendirme

_Sahibi: Hep birlikte (bölüm sorumlusu belirlenecek)_

## Cihazda hız ve bellek (#5, #34)

Ölçüm aracı: `app/benchmark/device_bench.dart`, profile derleme. Her adım 2 ısınma + 10 ölçüm; medyan, p90, en küçük.

### iPhone (23 Aralık 2026)

- **Cihaz:** iPhone17,2, iOS 27.2.1, 6 çekirdek.
- **Fotoğraf:** galeriden, 5712×4284 (24 MP).
- **Modeller:** M1 `m1_dyn8.tflite` 90,3 MB; derinlik `m2_depth_dyn8.tflite` 26,6 MB. LiteRT CPU, XNNPACK.

| Adım | Medyan ms | p90 ms | En küçük ms |
|---|---:|---:|---:|
| M1 uçtan uca (dosya → olasılıklar) | 502 | 505 | 501 |
| M1 yalnız çıkarım | 20 | 21 | 20 |
| M2 geometri | 462 | 465 | 460 |
| M2 + derinlik | 777 | 783 | 763 |
| Derinlik modeli (yalnız) | 137 | 138 | 135 |

**Bellek (RSS):**

| Ne zaman | MB |
|---|---:|
| başlangıç | 101 |
| M1'den sonra | 379 |
| son | 1105 |
| en yüksek | 1385 |

**Gözlemler:**

- **M1'in süresi neredeyse tamamen ön işleme.** Çıkarım 20 ms, uçtan uca 502 ms.
  - Fark, 24 MP JPEG'in saf Dart'ta tam çözünürlükte çözülmesi ve 224×224'e indirilmesi (`m1_recognition/preprocess.dart`, `package:image`).
  - Çözme indirgenmiş çözünürlükte yapılırsa (ör. OpenCV `IMREAD_REDUCED_COLOR_*` ya da platform çözücüsü) süre büyük ölçüde düşer.
  - Ancak bu, `contracts/preprocessing.json`'daki ön işlemeyi değiştirir: Python tarafı ve doğruluk testi de aynı yolu izlemeli (B'nin kararı).
- **M2'de de büyük olasılıkla çözme baskın** (ölçülmedi, tahmin): hesap 640 px'te yapılıyor, ama `imread` fotoğrafı tam çözünürlükte açıyor.
- **Derinlik eklemek ~315 ms getiriyor.** Modelin kendisi 137 ms; kalan ~180 ms girdinin hazırlanması ve hacim hesabı olmalı (ayrı ölçülmedi).
- **Bu fotoğrafta hacim hesaplanmadı.** Tabak bulundu ama `log_volume_ratio = null` (derinlikten hacim çıkmadı). Nedeni incelenmeli (M2, #35).
- **En yüksek bellek 1,4 GB.** Tam çözünürlüklü görüntünün birden çok kopyası (Dart `Image` + OpenCV `Mat`) ve iki model. Eski ya da 3–4 GB RAM'li telefonlarda risk. İndirgenmiş çözme bunu da düşürür.
- **Kullanıcının beklediği süre:** fotoğraftan top-k'ya ~0,5 sn (M1). Gramaj için M2 ondan sonra çalışıyor (`app_agent_tools.dart`), toplam ~1,0 sn, derinlikle ~1,3 sn. İkisi aynı fotoğrafı ayrı ayrı çözüyor; çözülmüş görüntüyü paylaşmak ya da paralel çalıştırmak bunu kısaltır.

### Android tablet (23 Aralık 2026)

- **Cihaz:** Samsung Galaxy Tab S6 Lite (SM-P620), Android 15, 8 çekirdek, 3,8 GB RAM, arm64.
- **Fotoğraf:** galeriden, 2448×3264 (8 MP).
- **Modeller:** iPhone ile aynı dosyalar; LiteRT CPU.

| Adım | Medyan ms | p90 ms | En küçük ms |
|---|---:|---:|---:|
| M1 uçtan uca (dosya → olasılıklar) | 728 | 744 | 705 |
| M1 yalnız çıkarım | 189 | 204 | 166 |
| M2 geometri | 624 | 627 | 566 |
| M2 + derinlik ¹ | 715 | 725 | 709 |
| Derinlik modeli (yalnız) | 990 | 1006 | 967 |

¹ Bu fotoğrafta tabak bulunmadı. Derinlik yalnız tabak varsa çalıştığı için bu satır geometri + modelin yüklenmesi;
iPhone satırıyla karşılaştırılamaz. Tabak bulunan bir fotoğrafta beklenen ~624 + ~990 ≈ 1,6 sn.

**Bellek (RSS):**

| Ne zaman | MB |
|---|---:|
| başlangıç | 141 |
| M1'den sonra | 418 |
| son | 866 |
| en yüksek | 998 |

**Gözlemler:**

- **Çıkarım iPhone'dan ~9 kat yavaş** (189 ms'ye karşı 20 ms), derinlik modeli ~7 kat (990'a karşı 137 ms). Tablet orta sınıf bir yonga kullanıyor (Exynos 1280, cihazın bildirdiği `s5e8825`); iPhone'un üst sınıf yongasıyla bu fark beklenen düzeyde.
- **Uçtan uca süre ise yakın** (728'e karşı 502 ms): fotoğraf 8 MP, iPhone'unki 24 MP. Çözme süresi piksel sayısıyla büyüyor, bu fark çıkarımdaki farkı kısmen kapatıyor.
- **Kullanıcının beklediği süre:** top-k ~0,7 sn, gramaj ile ~1,4 sn. Tabak bulunur ve derinlik çalışırsa ~2,3 sn olmalı (ölçülmedi). Kabul edilebilir, ama bu cihazda derinliği isteğe bağlı bırakmak doğru.
- **En yüksek bellek ~1 GB, 3,8 GB RAM'li cihazda sorunsuz.** Dil modeli (~300 MB) eklenince sınır yaklaşacak; #34'te ölçülecek.
- Konsolda OpenCV'nin `glob_rec ... could not open directory` hataları görünüyor (APK içindeki eklenti klasörünü arıyor). Ölçümü etkilemedi; geometri sonuç döndü.
- **Bu fotoğrafta tabak bulunamadı.** Fotoğrafın ne olduğu kaydedilmedi; bir sonraki ölçümde tabaklı bir fotoğrafla derinlik satırı yeniden alınmalı.

## Uçtan uca doğruluk (tartılı örnekler, #40)

_Tartılı 5–10 örnek; tahmin, %90 aralık ve gerçek gram (`docs/DEMO.md` prova listesi). Tablo ve özet
`python -m kalori.eval_weighed yedek.json --intervals araliklar.csv` çıktısıdır: uygulamanın yedeğindeki
"Tarttım" öğünleri, `predicted_g` (önerilen gram) ve `grams` (tartılan)._

## Dil modeli (#28, #34)

_Fine-tune öncesi/sonrası tablo `08-m5-ajan.md`'de; cihazda ilk cevap süresi, bellek ve düşme oranı burada._

Ölçüm aracı: `app/benchmark/llm_bench.dart` (profile derleme).
- 72 örneklik test setinin her biri uygulamadaki yoldan geçer: `AgentContext` → `LlmAgent` → `EdgeAiBackend`.
- Çıktılar:
  - yükleme + ilk çağrı süresi;
  - gecikme medyanı, p90 ve en kötü değer;
  - uygulamanın zaman aşımını (10 sn) aşan çağrılar;
  - araç adı doğruluğu ve düşme nedenleri;
  - bellek.
- Ham çağrılar `PRED` satırı olarak yazılır. Python metriği (`kalori.m5_agent.evaluate`) bunlarla cihazdaki doğruluğu
  Colab'deki sonuçla karşılaştırır.
- Hızlandırıcı `--dart-define=LLM_BACKEND=gpu|cpu` ile seçilir; araç gerçekte kullanılanı yazar.

### Galaxy Tab S6 Lite (Exynos 1280, Android 15)

Model `m5_functiongemma_dyn8.litertlm` (int8, 287 MB). Aynı 72 örnek, iki hızlandırıcı:

| ölçüm | CPU | GPU (Mali) |
|---|---:|---:|
| yükleme + ilk çağrı | 13,8 sn | 8,5 sn |
| gecikme medyan / p90 / en kötü | 4,7 / 5,8 / 6,5 sn | 4,7 / 5,8 / 6,7 sn |
| araç adı doğru | %87,5 | %87,5 |
| tam eşleşme (Python metriği) | %68,1 | aynı çağrılar |
| geçersiz çıktı | %0 | %0 |
| durum makinesine düşme | %13,9 (7 çağrısız, 3 `unmentionedClass`) | aynı |
| bellek (RSS) en yüksek | 1107 MB | 1080 MB |

Yorum:
- **Kuantalama doğruluğu bozmadı.** Colab'deki kuantalanmamış modelle (araç adı %84,7, tam eşleşme %65,3) 72 örneğin 8'inde
  çıktı farklı, toplam biraz daha iyi. Cihaz tahminleri: `data/m5_agent/pred_device.jsonl`.
- **Koruma cihazda da çalıştı.** Sessiz yanlış yemek koruması t028, t031 ve t036'yı yakaladı. t030 cihazda doğru çıktı.
- **GPU yalnızca yüklemeyi hızlandırdı.** Çağrı başına süre aynı kaldı. Muhtemel neden her çağrıda araç tanımlarının uzun
  istemle baştan okunması; istemi kısaltmak ya da önbelleğe almak sonraki iş.
- **İlk tasarımdaki 3 sn sınırı tutmadı.** 72 çağrının hepsi 3 sn'yi aştı: uygulamada her çağrı zaman aşımına düşecek,
  model 3 kez üst üste düşünce kapanacaktı. Sınır 10 sn'ye çıkarıldı (en kötü ölçüm 6,7 sn), model beklerken
  "Düşünüyorum…" gösteriliyor ve uygulama GPU'yu istiyor (açılamazsa motor CPU'ya düşer). Kullanıcı bu süreyi yalnızca
  "Hiçbiri" deyip metin yazdıktan sonra bekler; fotoğraf ve çip yolu değişmedi.
- **Bellek:** dil modeli ~0,9 GB ekliyor. Tanıma hattıyla birlikte 3,8 GB'lık cihazda sınırda; bellek uyarısında dil
  modeli bırakılıyor (`08-m5-ajan.md`).
- Pil ölçümü yapılmadı: tablet ölçüm boyunca USB'den şarj oluyordu.
