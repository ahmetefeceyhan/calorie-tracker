# Lisans envanteri (#41)

Bu belge, depodaki kodun ve uygulamanın kullandığı her veri setinin, modelin ve paketin lisansını tek yerde toplar.
Yayından önce (#42) "Durum" sütununda **doğrulanmalı** yazan her satır kaynağında kontrol edilir.

## Özet

- **Kod** (Dart, Python, betikler): MIT (`LICENSE`). Tüm doğrudan bağımlılıklar izin verici lisanslı
  (MIT / BSD / Apache-2.0), bu yüzden MIT ile çelişmez.
- **Model ve veri dosyaları kodun lisansına girmez**; her biri kendi lisansındadır (aşağıdaki tablolar).
  - En kısıtlayıcısı **Food Portion Benchmark (CC BY-NC 4.0)**. Ondan türetilen M3 öncülü
    (`app/assets/models/m3_priors.json`, `m3_pca.json`) **ticari olmayan kullanım** ile sınırlıdır.
  - Uygulama bu dosyalarla dağıtıldığı sürece **ticari kullanıma kapalıdır**. Ticari bir sürüm için öncül FPB'siz
    (Nutrition5k + TürKomp ile) yeniden üretilmelidir (`docs/ARAYUZLER.md` → "Genel öncül asset'leri").
  - Gemma model dosyaları (FunctionGemma) **Gemma Kullanım Şartları**'na tabidir. Depoya konmaz; kullanıcı ilk
    açılışta indirir.

## Veri setleri

| Veri | Nerede kullanılıyor | Lisans | Durum |
|---|---|---|---|
| TurkishFoods-25 (yunusserhat, Hugging Face) | M1 eğitim/test, M3 PCA | Apache-2.0 (`docs/ARAYUZLER.md`) | doğrulanmalı: HF kartı + görsellerin kaynağı |
| Food Portion Benchmark (ISSAI) | M3 öncülü, M2 değerlendirme, simülasyon | CC BY-NC 4.0 | kaynakta yazıyor (`data/README.md`); atıf gerekli |
| Nutrition5k (Google) | M3 öncülü, test | CC BY 4.0 | atıf gerekli |
| USDA FoodData Central (SR Legacy) | M6 besin tablosu (`turkishfoods25.csv` `source` sütunu) | Kamu malı (CC0) | atıf önerilir |
| TürKomp | M6 için planlandı | doğrulanmalı | şu an CSV'de kullanılmıyor |
| `data/m5_agent/dialogs_test.jsonl` | M5 test seti | ekip tarafından yazıldı → MIT | — |

## Modeller

| Model | Nerede | Lisans | Durum |
|---|---|---|---|
| SigLIP2-base (`google/siglip2-base-patch16-224`) | M1 temel model; `m1_dyn8.tflite` bundan fine-tune | Apache-2.0 | doğrulanmalı: model kartı |
| `m1_dyn8.tflite` (release `m1-v1`) | M1, cihaz | Apache-2.0 temel model + TurkishFoods-25 ile eğitim | eğitim verisinin lisansına bağlı |
| Depth Anything V2 Metric Indoor Small | M2 derinlik; `m2_depth_dyn8.tflite` (release `m2-depth-v1`) | Apache-2.0 (yukarı akış README'si: "Small = Apache-2.0") | **doğrulanmalı**: metric checkpoint'in kartında lisans alanı yok, Hypersim eğitim verisi lisansı kontrol edilmedi (`docs/ARAYUZLER.md`) |
| FunctionGemma 270M | M5 LLM (#28) | Gemma Kullanım Şartları | dağıtılmaz; kullanıcı indirir, şartlar indirme ekranında belirtilmeli |
| M3 öncülü + PCA (`m3_priors.json`, `m3_pca.json`) | M3, uygulama içinde | CC BY-NC 4.0 (FPB'den türetildi) | dosyaların `attribution` alanında yazıyor |

## Uygulama bağımlılıkları (doğrudan; `app/pubspec.lock`)

| Paket | Sürüm | Lisans |
|---|---|---|
| crypto | 3.0.8 | BSD-3-Clause |
| file_picker | 13.6.3 | MIT |
| flutter_litert | 4.5.0 | Apache-2.0 |
| http | 1.7.0 | BSD-3-Clause |
| image | 4.13.1 | MIT |
| image_picker | 1.2.4 | Apache-2.0 |
| material_ui | 1.14.0 | BSD-3-Clause |
| opencv_dart | 2.3.3 | Apache-2.0 (OpenCV: Apache-2.0) |
| path | 1.9.1 | BSD-3-Clause |
| path_provider | 2.1.7 | BSD-3-Clause |
| share_plus | 13.3.1 | BSD-3-Clause |
| sqflite | 2.4.7 | BSD-3-Clause |
| Flutter SDK | 3.50.3 | BSD-3-Clause |

Flutter, paketlerin lisans metinlerini uygulamaya kendisi gömer (`showLicensePage` ile gösterilebilir).

## Python bağımlılıkları (`ml/pyproject.toml`)

| Paket | Lisans |
|---|---|
| numpy, scipy, pandas | BSD-3-Clause |
| opencv-python-headless | Apache-2.0 |
| pyyaml, jsonschema | MIT |
| pillow | MIT-CMU |
| torch, torchvision (train) | BSD-3-Clause |
| transformers, datasets, huggingface_hub, peft, trl (train/agent) | Apache-2.0 |
| litert-torch, ai-edge-quantizer, ai-edge-litert (export) | Apache-2.0 |

## Yayından önce yapılacaklar (#42)

1. "doğrulanmalı" satırlarını kaynağında kontrol et (TurkishFoods-25, SigLIP2, Depth Anything V2 Metric Small).
2. README'ye veri ve model atıflarını ekle (FPB ve Nutrition5k CC BY atıf ister).
3. Uygulamanın ayarlar ekranına "Lisanslar" girdisi ekle (`showLicensePage`), ve veri/model atıflarını oraya da yaz.
4. GitHub Releases'taki model dosyalarının açıklamasına lisanslarını yaz.
