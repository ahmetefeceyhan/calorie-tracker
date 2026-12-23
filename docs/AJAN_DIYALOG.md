# M5 ajan diyalogları: veri biçimi ve kurallar

FunctionGemma'nın (#28) eğitim ve test verisi. Sahibi: Rol A. Kod: `ml/src/kalori/m5_agent/`.

## Kayıt

Bir kayıt = **ajanın bağlamı + kullanıcının serbest metni → ajanın yapması gereken SIRADAKİ araç çağrıları**.

```json
{"id": "t013", "category": "fraction",
 "context": {"schema_version": 1, "now": "2026-12-20T13:05", "photo_id": "photo-1",
             "candidates": [{"class_id": 2, "name": "Kuru fasulye", "prob": 0.62}, ...],
             "selected": {"class_id": 2, "name": "Kuru fasulye", "grams": 250.0, "lo90_g": 180.0, "hi90_g": 340.0},
             "plate_diameter_cm": 26.0},
 "user_text": "bunun yarısı bana yetti",
 "calls": [{"name": "log_meal", "arguments": {"class_id": 2, "grams": 250.0, "eaten_fraction": 0.5}}]}
```

- `context`: `contracts/agent_context.schema.json`. Model bunu **tek satır JSON** olarak görür. Python'da
  `dialogs.context_prompt`, Dart'ta `jsonEncode(AgentContext.toJson())` aynı metni üretir; iki tarafın testi bunu
  denetler. Biri değişirse model cihazda eğitimde görmediği bir girdi görür.
- `calls`: `contracts/tools.json`'a uyar (`dialogs.validate_call`). Boş liste = hiçbir araç çağrılmamalı.
- Yemek adları bağlamdan okunur. Bu yüzden `classes.json` henüz boşken üretilen veri de geçerlidir.

## Kurallar: hangi metin → hangi çağrı

| Kategori | Örnek metin | Beklenen çağrı |
|---|---|---|
| `confirm` | "evet doğru", "hepsini yedim" | `log_meal(class_id=seçili, grams=ekrandaki)` |
| `grams` | "310 gramdı", "tarttım 280", "yarım kilo" (=500) | `log_meal(class_id=seçili, grams=N)` |
| `fraction` | "yarısını yedim", "dörtte üçünü", "%60'ını" | `log_meal(..., eaten_fraction=0.5 / 0.75 / 0.6)` |
| `time` | "dün akşam yedim" | `log_meal(..., timestamp=...)` (tablo aşağıda) |
| `fraction_time` | "dün öğlen çeyreğini yedim" | ikisi birden |
| `correct_known` | "pilav olması lazım" (adaylarda var) | `estimate_grams(photo_id, class_id=o aday)` |
| `correct_unknown` | "kısır yedim" (adaylarda yok) | `lookup_nutrition(name="kısır")` |
| `addon` | "yanına yoğurt koydum" | `lookup_nutrition(name="yoğurt")`; birden çok şey → her biri için bir çağrı |
| `nutrition` | "kaç kalori", "protein ne kadar" | `lookup_nutrition(class_id=seçili)` |
| `alternatives` | "başka seçenek göster" | `show_topk(k=5)` |
| `plate` | "tabağım daha küçüktü", "tabak 30 cm" | `ask_user(kind="plate_size")` |
| `unsure` | "emin değilim", "porsiyon küçüktü" | `ask_user(kind="slider", slider_width="wide")` |
| `none` | "selam", "tarif önerir misin" | `[]` |

Ek kurallar:
- `log_meal` her zaman `class_id` ile yazılır (seçili yemeğin kimliği). `eaten_fraction` 1 ise yazılmaz.
- `lookup_nutrition(name=...)`: ad küçük harfle ve ek almadan yazılır ("gözlemeydi" → `"gözleme"`).
- Sayılar float: `grams: 250.0`. Değerlendirme 2 ile 2.0'ı aynı sayar.

### Zaman ifadeleri

Saatler yerel saattir. Biçim `YYYY-MM-DDTHH:MM`, saat dilimi eki yoktur. Bağlamdaki `now`'a göre hesaplanır.

| İfade | Zaman |
|---|---|
| dün sabah / dün öğlen / dün akşam / dün gece | dün 08:30 / 12:30 / 19:00 / 22:00 |
| bu sabah (saat ≥ 10:00 ise) | bugün 08:30 |
| bugün öğlen (saat ≥ 13:30 ise) | bugün 12:30 |
| N saat önce (1–5, rakam ya da yazıyla) | now − N saat |
| yarım saat önce | now − 30 dk |

## Test seti: `data/m5_agent/dialogs_test.jsonl`

- **Elle yazıldı. Eğitimde kullanılmaz.** Commit'lenir (öbür veriler gibi indirilmez).
- Her kategoriden en az 3 kayıt; şu an 72 kayıt. Cümleler şablonlardan bilerek farklı yazıldı.
- Generator, kalıbı (`dialogs.skeleton`: yemek adları ve sayılar maskelenmiş) test setindeki bir cümleyle aynı olan
  her kaydı atar. Sayısı çıktıda `dropped_test_overlap` olarak yazar; 0 değilse test setindeki cümle şablona fazla
  yakın demektir.
- Değiştirmek için: kaydı düzelt, `pytest tests/test_m5_dialogs.py` geçmeli. Kural tablosuyla çelişen bir kayıt
  görürseniz ya kaydı ya da tabloyu değiştirin, ikisini aynı PR'da.

## Eğitim verisi üretimi

```bash
cd ml
python -m kalori.m5_agent.generate_dialogs                  # şablon, CPU, birkaç saniye
python -m kalori.m5_agent.generate_dialogs \
  --paraphrase-url http://localhost:8000/v1 --paraphrase-model <model>   # + GPU'da parafraz
```

- Ayarlar: `ml/configs/m5.yaml` (kayıt sayısı, kategori ağırlıkları, yemek/ek listeleri).
- Parafraz #28'in Colab oturumunda (ücretsiz T4 yeter), fine-tune'dan hemen önce yapılır: önce 7–8B bir model
  `vllm serve` ile açılır, parafraz üretilir, model kapatılıp aynı oturumda fine-tune başlar.
- Parafraz için OpenAI uyumlu bir uç nokta gerekir (ör. GPU'da `vllm serve <model>`). Parafrazlar çağrıları
  değiştirmez. Yemek adını, sayıyı ya da oran/zaman ifadesini korumayan parafraz atılır.
- Çıktı: `data/processed/agent_dialogs_{train,val}.jsonl`. Commit'lenmez; aynı ayarla yeniden üretilebilir.

## Modelin girdisi (eğitim = cihaz)

`finetune_functiongemma.py` ve cihazdaki `LlmBackend` uygulaması (`app/lib/m5_agent/edge_ai_backend.dart`) aynı mesajları kurar:

1. developer: `You are a model that can do function calling with the following functions` + `tools.json`'dan araç
   bildirimleri (enum'lu parametreye `"type": "string"` eklenir).
2. user: bağlam (tek satır JSON) + `\n` + kullanıcının metni.
3. hedef: araç çağrıları; çağrı yoksa kısa bir metin.

Çıktı `<start_function_call>call:ad{k:v,...}<end_function_call>` blokları olarak çözülür (metin değerleri
`<escape>…<escape>`). Uygulanmadan önce `tools.json`'a ve bağlama göre denetlenir; uymayan her çıktıda durum makinesine
düşülür (`app/lib/m5_agent/llm_agent.dart`).

## Metrikler

```bash
python -m kalori.m5_agent.evaluate ../data/m5_agent/dialogs_test.jsonl tahminler.jsonl
```

Kategori başına şu tablo çıkar: geçersiz çıktı oranı, araç adı doğruluğu (konu dışı metinde araç çağırmamak da
doğru sayılır) ve tam eşleşme (argümanlar dahil). Fine-tune öncesi ve sonrası tablolar `docs/rapor/08-*.md`'ye girer.
