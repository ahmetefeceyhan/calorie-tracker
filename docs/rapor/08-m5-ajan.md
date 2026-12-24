# M5 — Ajan

_Sahibi: Rol A_

Amaç: bir fotoğraftan günlüğe yazılmış öğüne en az soruyla ulaşmak. Ajan modülleri (M1 tanıma, M2 geometri, M3 kişisel
gramaj modeli, M4 soru politikası, M6 besin tablosu) araç olarak çağırır ve kullanıcıya yalnızca politikanın gerekli
gördüğü soruyu sorar. Kod: `app/lib/m5_agent/` (cihaz), `ml/src/kalori/m5_agent/` (LLM verisi ve değerlendirme).

## Tasarım: iki katman

1. **Durum makinesi (`StateMachineAgent`)**: deterministik, **varsayılan yol**. Uygulamanın her akışı dil modeli
   olmadan bununla tamamlanır.
2. **LLM ajanı (`LlmAgent`, FunctionGemma 270M)**: yalnızca kullanıcı **serbest metin** yazdığında devreye girer
   ("pilav olması lazım", "dün akşam yarısını yedim"). Metni araç çağrılarına çevirir. Her başarısızlıkta durum makinesi
   kaldığı yerden devam eder.

Gerekçe: 270M parametreli bir modelin araç çağrısı hatası yapması beklenir ve cihazda yükleme/bellek sorunları olabilir.
Akışın tamamını LLM'e bırakmak, en kötü durumda uygulamayı kullanılamaz yapardı. Bu tasarımda LLM'in en kötü hâli
"metin anlaşılmadı, yazılı soruya geç"tir.

## Araçlar

İki katman **aynı araçları** çağırır: `contracts/tools.json` (8 araç: `classify_image`, `measure_geometry`,
`estimate_grams`, `show_topk`, `ask_user`, `lookup_nutrition`, `log_meal`, `update_personal_model`).
Dart arayüzü `AgentTools` (`tools.dart`). Ad ve zorunlu parametrelerin `tools.json` ile aynı olduğu
`tools_contract_test.dart`'ta denetlenir.

## Durum makinesi

1. `classify_image` + `measure_geometry` + top-1 için `estimate_grams` → M4 politikası bir eylem seçer
   (bağlam: top-1 olasılığı, top-1/top-2 farkı, tabak bulundu mu, M3 `log_std`, `past_corrections`).
2. **Sınıf adımı:**
   - `show_topk`: kullanıcı başka sınıf seçerse yeniden tahmin; "hiçbiri" seçerse serbest metin yolu.
   - `auto_accept_top1`: sormadan kabul.
   - `ask_plate`: tabak çapı sorulur, geometri ve tahmin yeniden hesaplanır.
3. **Gramaj adımı** (`gramStep`, `ml/configs/m4.yaml` kurallarıyla aynı eşikler):
   - tabak yoksa → geniş slider;
   - `log_std` < 0,10 → `quick_log` ("N g, kaydedeyim mi?", hayır → geniş slider);
   - `log_std` > 0,35 → geniş slider, aksi hâlde dar slider.
4. `log_meal` → `update_personal_model`: M3 etiketi (tabaktaki gram) ve M4 ödülü
   (`r = −(0,05·dokunuş + 0,01·sn + |log hata| + sınıf düzeltmesi)`; Python ile aynı sayı, iki test paketinde).

Slider'da anchoring önlemleri (`slider_screen.dart`):
- Öncül tahmin zayıfsa (`slider_start == classPrior`) tahmin gösterilmez ve slider aralığın ortasında başlar.
- Kullanıcı slider'ı oynatmadan kayıt kapalıdır.
- "Tarttım" seçeneği etiketi `weighed` olarak işaretler.
- Yenilen oran (1, ¾, ½, ¼) tabaktaki gramdan ayrı tutulur: günlüğe `gram × oran` yazılır, M3 tabaktaki gramı öğrenir.

Her dalın bir testi var (`test/m5_agent/state_machine_test.dart`).

## LLM katmanı ve düşme

`LlmAgent` modeli `LlmBackend` arayüzünün arkasında tutar. Modele giden girdi, eğitim verisindeki bağlamla birebir aynı
**tek satır JSON**dur (`AgentContext.toJson`, `agent_context.schema.json`): adaylar, seçili yemek ve gramajı, saat,
tabak çapı. Python (`dialogs.context_prompt`) ve Dart aynı metni üretir.

Modelin çıktısı uygulanmadan önce denetlenir. Aşağıdaki durumların hepsinde **durum makinesine düşülür** ve neden sayılır
(`LlmStats`):

| Neden | Ne zaman |
|---|---|
| `notLoaded` | model inmemiş ya da ayarlardan kapalı |
| `loadError` | model dosyası açılamadı |
| `timeout` | cevap 10 sn içinde gelmedi (cihaz ölçümüne göre, `09-degerlendirme.md`) |
| `error` | model hata fırlattı (ör. bellek) |
| `invalidCall` | çağrı `tools.json`'a uymuyor (bilinmeyen araç/argüman, eksik zorunlu argüman, tip, enum, aralık) ya da bağlamla çelişiyor (adaylarda olmayan `class_id`, başka `photo_id`, okunamayan zaman) |
| `unmentionedClass` | model seçili yemekten başka bir sınıf seçti ama o yemeğin adı metinde geçmiyor (sessiz yanlış yemek koruması, aşağıda Sonuçlar) |
| `noCall` | hiçbir araç çağrılmadı |
| `busy` | zaman aşımına uğramış önceki üretim hâlâ sürüyor; ikinci üretim başlatılmaz |
| `disabled` | model art arda 3 kez zaman aşımı/hata verdi ya da işletim sistemi bellek uyarısı geldi; oturumun geri kalanında çağrılmaz |
| uygulanamaz | çağrı geçerli ama bu adımda anlamsız (ör. kullanıcı listeyi reddettikten sonra `show_topk`) |

`busy` ve `disabled`, cihazdaki modelin iki gerçek riskine karşıdır:
- **Durmayan üretim.** Zaman aşımı modeli durdurmaz. Kullanıcı ikinci kez yazınca ikinci bir üretim başlasaydı iki üretim
  aynı anda bellekte olurdu.
- **Sürekli başarısız model.** Her istekte yeniden denenseydi kullanıcı her seferinde 10 sn beklerdi.

Bellek uyarısı (`didHaveMemoryPressure`) yalnız dil modelini bırakır (~300 MB). Tanıma ve geometri modelleri akış için
gerekli olduğundan kalır.

Senaryolar:
- **Uçak modu:** model inmemişse `notLoaded`.
- **Bozuk dosya:** SHA-256 indirmede denetlenir; diskte sonradan bozulan dosya `loadError` verir ve model o oturumda
  kapanır.
- **Düşük bellek:** `error`, ardından `disabled`, ya da işletim sistemi uyarısıyla `disabled`.

Hepsi sahte modelle test edildi (`llm_agent_test.dart`, `app_smoke_test.dart`).

Bozuk dosya gerçek modelle de denendi (Galaxy Tab S6 Lite, #34):
- İndirilmiş model dosyasının ilk 4 MB'ı rastgele baytlarla ezildi; boyut aynı kaldığı için uygulama indirme ekranı açmadı.
- İlk serbest metinde motor önce GPU'yu, sonra CPU'yu denedi; ikisi de "Invalid magic number" ile 25 ms içinde reddetti
  (`loadError`). Uygulama çökmedi, gramaj sorusuyla durum makinesinden devam etti.
- İkinci serbest metinde model yeniden yüklenmeye çalışılmadı (logda ikinci deneme yok); akış doğrudan sürdü.
- Sonra özgün dosya geri kondu (SHA-256 manifest'le aynı).

Şema denetimi Python'daki `dialogs.validate_call` ile aynı kurallardır. Elle yazılmış test setindeki her beklenen çağrı
Dart doğrulayıcısından da geçer (`llm_agent_test.dart`).

"Hiçbiri" sonrasında uygulanan çağrılar:
- `log_meal(class_id, grams, eaten_fraction, timestamp)`: doğrudan kayıt.
- `estimate_grams(class_id)`: o sınıfla yeniden tahmin, ardından gramaj adımı.
- `lookup_nutrition(name)`: deterministik yol, LLM'in sadeleştirdiği adla ("gözlemeydi o" → "gözleme").

Düşme senaryolarının hepsi sahte modelle test edildi (`llm_agent_test.dart`). Gerçek modelle cihazdaki düşme oranı
%13,9 (72 örnekte 7 çağrısız, 3 korumaya takılan); ayrıntı `09-degerlendirme.md`.

Model çalışırken kamera ekranındaki bekleme göstergesinin altında "Düşünüyorum…" yazar (`StateMachineAgent.onThinking`
→ `MealFlow.thinking`). Model hata verse ya da süre dolsa da yazı kalkar.

Cihazda model `flutter_edge_ai` ve LiteRT-LM motoruyla çalışır (`edge_ai_backend.dart`):
- Her istek yeni bir sohbet açar (FunctionGemma tek turludur).
- Çözme deterministiktir: sıcaklık 0, top-k 1.
- Paketin çözdüğü çağrılar aynı doğrulayıcıdan geçer.
- Model tembel yüklenir. Dosya inmemişse ya da ayarlardan kapatıldıysa hiç çağrılmaz.
- Yükleme bir kez başarısız olursa o oturumda bir daha denenmez.
- Kütüphane Android'de API 30 (Android 11) ve arm64 ister.

## Veri

- **Test seti:** `data/m5_agent/dialogs_test.jsonl`, elle yazıldı, eğitimde kullanılmaz. 72 kayıt, 13 kategori:
  | Kategori | Kayıt |
  |---|---|
  | `confirm`, `grams`, `fraction`, `time`, `addon`, `none` | 6'şar |
  | `fraction_time` | 3 |
  | `correct_known` | 10 |
  | `correct_unknown` | 7 |
  | `nutrition`, `alternatives`, `plate`, `unsure` | 4'er |

  Kural tablosu: `docs/AJAN_DIYALOG.md`.
- **Eğitim verisi:** `generate_dialogs.py`. Şablonlardan üretilir, ardından 7–8B açık bir modelle parafraz edilir.
  - Yemek adları uygulamanın gösterdiği Türkçe adlardır (`contracts/class_names_tr.json`).
  - Test setindeki bir cümleyle aynı iskelete sahip üretilmiş kayıtlar atılır (`dropped_test_overlap`).

## Sonuçlar

Test seti: `data/m5_agent/dialogs_test.jsonl`, 72 kayıt, elle yazılmış ve eğitimden ayrı (sızıntı kontrolü). Metrikler `python -m kalori.m5_agent.evaluate`; açgözlü çözümleme.
Koşu: Colab Tesla T4, 24.12.2026.

| | geçersiz çıktı | araç adı doğruluğu | tam eşleşme |
|---|---|---|---|
| FunctionGemma 270M (fine-tune öncesi) | %30,6 | %4,2 | %4,2 |
| + LoRA (bizim veri) | %0,0 | %84,7 | %65,3 |

Kategori başına:

| kategori | n | araç adı (öncesi → sonrası) | tam eşleşme (öncesi → sonrası) |
|---|---:|---:|---:|
| addon | 6 | %0,0 → %83,3 | %0,0 → %50,0 |
| alternatives | 4 | %0,0 → %100,0 | %0,0 → %100,0 |
| confirm | 6 | %0,0 → %66,7 | %0,0 → %66,7 |
| correct_known | 10 | %0,0 → %60,0 | %0,0 → %30,0 |
| correct_unknown | 7 | %0,0 → %85,7 | %0,0 → %85,7 |
| fraction | 6 | %0,0 → %100,0 | %0,0 → %66,7 |
| fraction_time | 3 | %0,0 → %100,0 | %0,0 → %33,3 |
| grams | 6 | %0,0 → %100,0 | %0,0 → %66,7 |
| none | 6 | %50,0 → %83,3 | %50,0 → %83,3 |
| nutrition | 4 | %0,0 → %100,0 | %0,0 → %100,0 |
| plate | 4 | %0,0 → %100,0 | %0,0 → %75,0 |
| time | 6 | %0,0 → %100,0 | %0,0 → %66,7 |
| unsure | 4 | %0,0 → %50,0 | %0,0 → %50,0 |

**Yorum.**
- **Fine-tune şart.** Temel FunctionGemma bu görevi neredeyse hiç yapamıyor: araç adı doğruluğu %4. Doğru saydığı
  örnekler yalnız konu dışı metinde hiç çağrı yapmadığı durumlar. Çıktısının üçte biri ayrıştırılamıyor ya da şemaya
  uymuyor. LoRA sonrasında geçersiz çıktı kalmıyor; araç adı doğruluğu %85, tam eşleşme %65.
- **Hataların çoğu güvenli tarafta.** Ad ya da argüman yanlışsa ajan çoğunlukla gereğinden fazla soruyor:
  - "süper, böyle kalsın" → kaydetmek yerine slider;
  - "derin tabaktı" → tabak sorusu yerine slider.
  Bunlar kullanıcıya bir dokunuş daha kaybettirir, yanlış kayıt üretmez.
- **Sayılar ve zaman zayıf.**
  - "Yarım kilo" 320 g, "4 köfte, toplam 160 gram" 40 g oldu.
  - "Çeyreğini" 0,23 ya da 0,6 oldu; "yarısı" kesirsiz kaydedildi.
  - "İki saat önce" ve "3 saat önce" bir saat kaydı.
  Ölçek için 270M parametrenin sınırı görünüyor. Bu tür ifadeler deterministik ayrıştırmaya daha uygun.
- **Bilinen yemeğe düzeltme en zayıf kategori** (araç adı %60, tam eşleşme %30). İki ayrı hata var:
  - Model bazen `estimate_grams` yerine `lookup_nutrition(name)` seçiyor. Bu zararsız: deterministik yol adı
    tabloda bulur.
  - Model adı doğru anlayıp **yanlış adayın `class_id`'sini** seçiyor: "pilav olması lazım" → taze fasulye,
    "hünkar beğendiydi o" → biber dolması, "börek yedim" → ıspanak. Aday bağlamda olduğu için şema ve bağlam
    denetiminden geçer; düzeltilmeseydi **yanlış yemek sessizce kaydedilirdi**.
- **Sonuç: sessiz yanlış yemek koruması (`unmentionedClass`) eklendi.** Model seçili yemekten başka bir sınıf seçerse o
  yemeğin adı kullanıcının metninde geçmeli; geçmiyorsa durum makinesine düşülür.
  - Ad karşılaştırması Türkçe eklere karşı kelimelerin ilk 5 harfiyle yapılır ("pilav" ↔ "Pirinç pilavı").
  - Bu test setinde üç sessiz hatanın üçünü yakalar, 72 doğru çağrının hiçbirini reddetmez
    (`llm_agent_test.dart`, Colab çıktısı `data/m5_agent/pred_lora.jsonl` üzerinde).
  - Koruma yalnız cihazdadır; eğitim verisi denetimine (`validate_record`) girmez.
  - Korumanın göremediği iki hata kalır. İkisinde de model adı geçen yemeği değil **seçili** yemeği kaydediyor:
    "kebaptı bu" (seçili İzmir köfte), "gözlemeydi" (seçili mantı). Bir örnekte de yemek doğru ama kullanıcının
    itiraz ettiği gram kaydediliyor ("bu kadar değildi sanki"). Bunları yakalamak için metinde seçiliden başka bir
    yemek adının geçip geçmediğine bakmak gerekir. Bu da 25 sınıfın dışındaki yiyecek adlarını bilmeyi ister, o yüzden
    yapılmadı.
- **Sınır.** Test seti 72 elle yazılmış cümle. Kategori başına 3–10 örnekle kategori yüzdeleri kabadır.
- **Model.** `.litertlm` boyutu 287 MB (dinamik int8, `m5-fg-v1`).

_Cihaz ölçümleri (#34):_ ilk cevap süresi, bellek, gerçek kullanımda düşme oranı ve nedenleri.

## Sınırlılıklar

- LLM yalnızca "hiçbiri" sonrasındaki metni görüyor. Sonuç ekranında doğrudan metin kutusu (ör. "yarısını yedim")
  henüz yok; bu, LLM'in en çok fayda sağlayacağı yer.
- Bir çağrı dizisinin yalnızca **ilk** çağrısı uygulanıyor. Birden çok ek ("yanına yoğurt ve salata") için zincir
  yürütme yok.
- Zaman ifadeleri modelin hesabına bırakıldı (`now`'a göre). Yanlış tarih şemadan geçerse yanlış güne yazılabilir.
