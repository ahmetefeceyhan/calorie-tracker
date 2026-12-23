# M1 — Yemek tanıma

_Sahibi: Rol B_

## Yöntem

- **Veri:** TurkishFoods-25 (Hugging Face `yunusserhat/TurkishFoods-25`), veri setinin resmi bölümleri:
  9168 train / 1146 val / 1147 test, 25 sınıf. Sınıf başına sayılar ve veri seti sürümü: `ml/configs/splits/turkishfoods25.json`.
- **Model:** SigLIP2-base (`google/siglip2-base-patch16-224`) görüntü kodlayıcısı, MAP pooler çıktısı (768-d) + lineer baş.
  1. *Linear probe:* omurga donuk; embedding'ler bir kez çıkarılır, lineer baş üzerinde eğitilir.
  2. *Fine-tune:* son 4 Transformer bloğu + pooler + baş (35,5 M parametre), augmentasyon, AMP, etkin batch 64,
     5 epoch, OneCycle; baş probe'dan başlatıldı. RTX 3050 (4 GB) üzerinde epoch başına ~2 dk.
- **Kalibrasyon:** val setinde temperature scaling (NLL, LBFGS). T, dışa aktarılan grafa gömülür.
- **Ön işleme** (`contracts/preprocessing.json` v2): EXIF yönü → tüm görüntü 224×224 kutu ortalaması (box) → [0,1].
  Bilinear yerine box seçildi: PIL bilinear küçültürken antialias yapar, Dart'ın `image` paketi yapmaz; büyük
  kamera fotoğraflarında eğitim ile cihaz farklı girdi görürdü.
- **Cihaz:** PyTorch → LiteRT (`litert-torch`), quantization `ai-edge-quantizer` ile. Dinamik int8 yalnızca
  FULLY_CONNECTED/CONV_2D katmanlarına uygulandı; hazır tarif attention'daki BATCH_MATMUL'u da quantize edip modeli bozuyor.

## Sonuçlar (test, n = 1147)

| Model | Top-1 | Top-3 | Top-5 | ECE | NLL |
|---|---|---|---|---|---|
| Linear probe (kalibre) | %95,0 | %98,7 | %99,5 | 0,017 | 0,179 |
| Fine-tune, son 4 blok (kalibre) | **%96,2** | %99,0 | %99,4 | **0,016** | **0,146** |

Kalibrasyon: fine-tune modelinde ECE 0,110 → 0,016, T = 0,65 (label smoothing modeli fazla temkinli bırakıyor).

**Cihaz biçimleri** (fine-tune, aynı test seti, CPU 4 iş parçacığı; uygulamanın ön işlemesiyle):

| Biçim | Top-1 | Top-5 | ECE | PyTorch ile uyuşma | Embedding kos. | Boyut | CPU (medyan) |
|---|---|---|---|---|---|---|---|
| PyTorch | %96,16 | %99,39 | 0,016 | — | — | — | — |
| fp32 | %96,16 | %99,39 | 0,016 | %100 | 1,000 | 370 MB | 129 ms |
| fp16 | %96,16 | %99,39 | 0,016 | %100 | 1,000 | 186 MB | 128 ms |
| wi8 | %95,99 | %99,39 | 0,010 | %99,65 | 0,993 | 95 MB | 129 ms |
| **dyn8** (uygulamada) | **%96,16** | **%99,56** | 0,013 | %99,48 | 0,983 | **95 MB** | **42 ms** |

En çok karışan çiftler (her biri 2 hata): kısır ↔ çiğ köfte, börek → gözleme, et sote → kebap, enginar → kebap.

## Veri sızıntısı kontrolü

`check_leakage.py`: piksel md5, dHash ve embedding kosinüsüyle train ↔ val/test kopyaları arandı.
Test görüntülerinin ~%2'sinin train'de birebir/neredeyse birebir kopyası var (çoğu aynı tarif sitesi filigranını
taşıyor). Kosinüs ≥ 0,95 olan 101 test görüntüsü (%8,8, temkinli üst küme) çıkarılınca probe top-1 %95,0 → %94,8;
kopyalar skoru şişirmiyor. Kopyaların üçü bölümler arasında farklı etiketli (ör. aynı görüntü test'te yaprak sarma,
train'de enginar) → veri setinde etiket gürültüsü var.

## Sınırlılıklar

- Tek veri seti, internetten toplanmış ve çoğunlukla tarif sitesi fotoğrafları; kullanıcı fotoğraflarına aktarım ölçülmedi.
- SigLIP2'nin ön eğitim verisi bu fotoğrafların bir kısmını görmüş olabilir (ölçülemiyor).
- Yukarıdaki süreler masaüstü CPU'sunda ölçüldü. iPhone'da çıkarım 20 ms, ama uçtan uca 502 ms: süre 24 MP fotoğrafın çözülmesine gidiyor (`09-degerlendirme.md`, #5).
