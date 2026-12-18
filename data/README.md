# Veri

Veri dosyaları **commit'lenmez**. Herkes `data/raw/` altına indirir. Üretilen veri `data/processed/` altına yazılır (o da commit'lenmez).

Tek istisna: `m5_agent/dialogs_test.jsonl`. Ajanın elle yazılmış test seti commit'lenir (bkz. `docs/AJAN_DIYALOG.md`).

| Veri seti | Klasör | Kullanım | Sorumlu |
|---|---|---|---|
| TurkishFoods-25 | `raw/TurkishFoods-25/` | M1 eğitim/test | B |
| TurkishFoods-15 | `raw/TurkishFoods-15/` | ek eğitim, çakışma kontrolü | B |
| Food-101 (ops.) | `raw/food-101/` | "Türk yemeği değil" | B |
| Food Portion Benchmark | `raw/fpb/` | genel öncül, simülasyon, M2 değerlendirme | C (B: yükleyici + M2 değ.) |
| Nutrition5k | `raw/nutrition5k/` | genel öncül, test | C |
| ECUSTFD | `raw/ecustfd/` | ölçek fikrinin sağlaması | B |
| TürKomp | `raw/turkomp/` | besin tablosu | C |

Her veri setinin kaynağını, sürümünü ve **lisansını** aşağıya yazın (Hafta 6 lisans kontrolü buradan yapılacak).

| Veri seti | Kaynak URL | Lisans | İndirilme tarihi |
|---|---|---|---|
| TurkishFoods-25 | https://huggingface.co/datasets/yunusserhat/TurkishFoods-25 (eğitim betiği otomatik indirir; sürüm: `ml/configs/splits/turkishfoods25.json` → `revision`) | kontrol edilecek | |
| Food Portion Benchmark (FPB) | https://huggingface.co/datasets/issai/Food_Portion_Benchmark (ISSAI, IEEE Access 2025, doi:10.1109/access.2025.3603287) | CC BY-NC 4.0 | |

## Porsiyon verisi: ortak format

FPB ve Nutrition5k yükleyicileri **aynı DataFrame'i** üretir (bileşen başına bir satır):
`image, image_id, split, class_id, class_name, grams, cx, cy, w, h` — tanım: `ml/src/kalori/data/__init__.py`.

- FPB: `ml/src/kalori/data/fpb.py` (hazır). İndirme + özet: `cd ml && python -m kalori.data.fpb --download --split val`
  (yalnızca val ~2 GB; tümü ~12 GB). Test etiketleri gizli → değerlendirme val'de.
- Nutrition5k: `ml/src/kalori/data/nutrition5k.py` aynı sütunlarla yazılacak (#8, C). Kutu yoksa `cx..h` = NaN.

