# Lisans envanteri (#41)

Bu belge, depodaki kodun ve uygulamanın kullandığı her veri setinin, modelin ve paketin lisansını tek yerde toplar.
Son kaynak kontrolü: **23 Aralık 2026**. Kaynağında okunamayan ya da kaynağın açıkça söylemediği her şey
**doğrulanmadı** diye işaretlidir. Bu bir envanterdir, hukuki görüş değildir.

## Özet

- **Kod** (Dart, Python, betikler): MIT (`LICENSE`). Doğrudan uygulama bağımlılıkları izin verici lisanslıdır
  (MIT / BSD / Apache-2.0), bu yüzden MIT ile çelişmez.
- **Model ve veri dosyaları kodun lisansına girmez**; her biri kendi lisansındadır (aşağıdaki tablolar).
  - En kısıtlayıcısı **Food Portion Benchmark (CC BY-NC 4.0)**. Ondan türetilen M3 asset'leri
    (`app/assets/models/m3_priors.json`, `m3_pca.json`) **ticari olmayan kullanım** ile sınırlı tutulur.
  - Uygulama bu dosyalarla dağıtıldığı sürece **ticari kullanıma kapalıdır**. Ticari bir sürüm için asset'ler FPB'siz
    yeniden üretilmelidir (Nutrition5k + serbest lisanslı görüntüler; TürKomp ancak sözleşmeyle).
  - FunctionGemma **Gemma Kullanım Şartları**'na tabidir (aşağıda). Model dosyası depoya konmaz.
- **Lisansı belirsiz dağıtım:** `m2_depth_dyn8.tflite` (derinlik modeli). Release'ten dağıtılıyor, ama metric
  checkpoint için okunan kaynakların hiçbirinde lisans yazmıyor (aşağıda).

## Veri setleri

"Dağıtılıyor mu": verinin kendisi ya da ondan türetilen bir dosya depoda, uygulamada ya da release'te var mı.

| Veri | Ne için | Dağıtılıyor mu | Lisans | Şart | Durum |
|---|---|---|---|---|---|
| [TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25) | M1 eğitim/test, M3 PCA | görüntüler hayır; `m1_dyn8.tflite` ve `m3_pca.json` bu veriyle üretildi | Apache-2.0 (kartın `license` alanı) | lisans metni + atıf; kart Kayıkçı vd., UBMK 2019'a atıf istiyor | **görsellerin hakkı doğrulanmadı**: kartı yükleyen "bu veri seti bana ait değil" diyor, fotoğrafların kaynağı yazmıyor |
| [Food Portion Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) (ISSAI) | M3 öncülü ve PCA, simülasyon, M2 değerlendirme | **evet**: M3 asset'leri (türetilmiş) ve `fpb_ornek.zip` (17 örnek görüntü) | CC BY-NC 4.0 | atıf, **ticari kullanım yasak** | doğrulandı (HF sayfası) |
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) (Google) | M3 öncülü (yalnız metadata; görüntü indirilmedi) | evet: `m3_priors.json` (türetilmiş) | CC BY 4.0 | atıf | doğrulandı (depo README'si) |
| [USDA FoodData Central](https://fdc.nal.usda.gov/) (SR Legacy) | M6 besin tablosu (`turkishfoods25.csv`, `source` sütunu FDC ID) | evet: türetilmiş CSV | CC0 1.0 (kamu malı) | şart yok; kaynak belirtilmesi rica ediliyor | CC0 ifadesi USDA alan adındaki arama sonucundan; sayfanın kendisinden teyit edilmedi |
| [TürKomp](https://turkomp.tarimorman.gov.tr/useofdata) | **kullanılmadı** | hayır | ücretli; yazılımda ticari kullanım yıllık sözleşmeye bağlı | — | ücretsiz akademik kullanım hükmü görülmediği için USDA seçildi |
| [ECUSTFD](https://github.com/Liang-yc/ECUSTFD-resized-) | M2'de 24 fotoğrafla görsel kontrol | hayır | **lisans belirtilmemiş** | yeniden dağıtılamaz varsayılmalı | depoya konmadı |
| `data/m5_agent/dialogs_test.jsonl` | M5 test seti | evet | ekip tarafından yazıldı → MIT | — | — |

`data/README.md`'deki TurkishFoods-15 ve Food-101 için kodda bir kullanım bulunmadı.

## Modeller

| Model | Ne için | Dağıtılıyor mu | Lisans | Durum |
|---|---|---|---|---|
| [SigLIP2-base](https://huggingface.co/google/siglip2-base-patch16-224) | M1 temel model, M3 PCA embedding'leri | evet (fine-tune türevi olarak) | Apache-2.0 | doğrulandı (model sayfası etiketi) |
| `m1_dyn8.tflite` (release `m1-v1`) | M1, cihaz | evet | SigLIP2 (Apache-2.0) türevi | eğitim görsellerinin hakkı belirsiz (yukarıda); release açıklamasında lisans yazmıyor |
| [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) | M2 derinlik; M3 eğitiminde hacim özelliği | **evet**: `m2_depth_dyn8.tflite` (release `m2-depth-v1`) | **doğrulanmadı** | [yukarı akış README'si](https://github.com/DepthAnything/Depth-Anything-V2) "Depth-Anything-V2-Small model is under the Apache-2.0 license" diyor, ama bu cümle göreli derinlik modeli için; metric checkpoint'in model kartında ve `metric_depth/README.md`'de lisans yok. Hypersim eğitim verisinin lisansı kontrol edilmedi. HF API'sinde de `license` alanı yok (23 Aralık). Release açıklaması bu belirsizliği yazar ve dosyayı olduğu gibi, araştırma/eğitim amaçlı sunar; model isteğe bağlıdır |
| [FunctionGemma 270M](https://huggingface.co/google/functiongemma-270m-it) | M5 LLM (#28) | henüz hayır; plan: fine-tune edilmiş `.litertlm` release'e yüklenecek | [Gemma Kullanım Şartları](https://ai.google.dev/gemma/terms) | indirmek için HF'te şartları kabul etmek gerekiyor |
| [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) | M5 eğitim cümlelerini parafraz (Colab, çevrimdışı) | hayır | Apache-2.0 | doğrulandı (model sayfası etiketi) |
| M3 asset'leri (`m3_priors.json`, `m3_pca.json`) | M3, uygulama içinde | evet | CC BY-NC 4.0 şartı taşır (FPB'den türetildi) | dosyaların `attribution` alanında yazıyor |

### Gemma Kullanım Şartları (FunctionGemma dağıtılırsa)

Şartların ekindeki listede FunctionGemma açıkça yer alıyor; fine-tune edilmiş model de "Model Derivative" sayılıyor.
Fine-tune edilmiş dosyayı ekibin release'ine koymak **dağıtımdır** ve şunları gerektirir (§3):

1. Alıcılara şartların bir kopyası (release'te ve indirme ekranında).
2. `Notice` adlı metin dosyası, içeriği: "Gemma is provided under and subject to the Gemma Terms of Use found at
   gemma.ai/resources/terms".
3. Dosyanın değiştirildiğine (fine-tune, dönüşüm) dair görünür not.
4. §3.2 kullanım kısıtlarının ([yasaklı kullanım politikası](https://gemma.ai/resources/prohibited_use_policy))
   kullanıcıya bağlayıcı şart olarak iletilmesi.

Model çıktıları üzerinde Google hak iddia etmiyor (§3.3).

## Atıflar

- **Food Portion Benchmark**, ISSAI, IEEE Access 2025, doi:10.1109/access.2025.3603287. CC BY-NC 4.0. M3 asset'leri
  bu veriden türetildi (değiştirildi: sınıf eşlemesi, istatistik ve PCA); `fpb_ornek.zip` örnek görüntüler içerir.
- **Nutrition5k**, Thames vd., CVPR 2021, Google. CC BY 4.0. Yalnız metadata kullanıldı (türetildi).
- **TurkishFoods-25**: Kayıkçı vd., "Classification of Turkish Cuisine with Deep Learning on Mobile Platform", UBMK 2019.
- **USDA FoodData Central**, U.S. Department of Agriculture, Agricultural Research Service. fdc.nal.usda.gov.

## Uygulama bağımlılıkları (doğrudan; `app/pubspec.lock`)

Lisanslar paketlerin kendi `LICENSE` dosyalarından okundu.

| Paket | Sürüm | Lisans |
|---|---|---|
| crypto | 3.0.8 | BSD-3-Clause |
| file_picker | 13.6.3 | MIT |
| flutter_litert | 4.5.0 | Apache-2.0 |
| http | 1.7.0 | BSD-3-Clause |
| image | 4.13.1 | MIT |
| image_picker | 1.2.4 | BSD-3-Clause ve Apache-2.0 |
| material_ui | 1.14.0 | BSD-3-Clause |
| opencv_dart | 2.3.3 | Apache-2.0 (OpenCV: Apache-2.0) |
| path | 1.9.1 | BSD-3-Clause |
| path_provider | 2.1.7 | BSD-3-Clause |
| share_plus | 13.3.1 | BSD-3-Clause |
| sqflite | 2.4.7 | BSD-2-Clause |
| Flutter SDK | 3.50.3 | BSD-3-Clause |

Yalnız geliştirme (uygulamaya girmez): flutter_lints 6.0.0 (BSD-3-Clause), sqflite_common_ffi 2.4.8 (BSD-2-Clause).

Flutter, paketlerin lisans metinlerini uygulamaya kendisi gömer; Ayarlar → **Lisanslar** ekranı (`showLicensePage`)
bunları ve veri/model atıflarını gösterir. Geçişli (dolaylı) bağımlılıklar bu belgede tek tek denetlenmedi.

## Python bağımlılıkları (`ml/pyproject.toml`)

Uygulamaya girmez.

| Paket | Lisans |
|---|---|
| numpy, scipy, pandas | BSD-3-Clause (numpy bazı parçalarda 0BSD/MIT/Zlib/CC0) |
| opencv-python-headless | Apache-2.0 |
| pyyaml, jsonschema | MIT |
| pillow | MIT-CMU |
| pytest, ruff (dev) | MIT |
| matplotlib (report) | Matplotlib lisansı (PSF tabanlı) |
| torch, torchvision (train) | BSD-3-Clause (yerelde kurulu değil, doğrulanmadı) |
| transformers, datasets, huggingface_hub, peft, trl (train/agent) | Apache-2.0 (yerelde doğrulanmadı) |
| litert-torch, ai-edge-quantizer, ai-edge-litert (export) | Apache-2.0 (yerelde doğrulanmadı) |

## Yayından önce yapılacaklar (#42)

1. **Derinlik modeli:** metric checkpoint'in lisansını yazarlardan netleştir; netleşmezse release'i kaldır (uygulama
   derinlik olmadan da çalışır). Netleşene kadar release açıklamasındaki ve uygulamadaki "Apache-2.0" ifadesi düzeltilmeli.
2. **FunctionGemma:** fine-tune release'i açılmadan önce yukarıdaki dört Gemma şartını yerine getir.
3. **`fpb_ornek.zip`:** gerekmiyorsa depodan çıkar; kalacaksa yanında CC BY-NC 4.0 atfı bulunsun.
4. README'ye "Atıflar" bölümü ekle ya da buraya bağlantı ver (FPB ve Nutrition5k atıf ister).
5. GitHub Releases'taki model dosyalarının açıklamasına lisanslarını yaz (`m1-v1`'de yok).
6. TurkishFoods-25 görsellerinin hakkı belirsiz: açık kaynak yayınında bu not korunmalı.
