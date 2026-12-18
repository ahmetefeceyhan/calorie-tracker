"""Porsiyon veri setleri için ortak yükleyiciler.

ORTAK FORMAT (bileşen başına bir satır; FPB ve Nutrition5k yükleyicileri aynı sütunları üretir):

    image       str    görüntünün MUTLAK yolu
    image_id    str    görüntünün veri seti içindeki kimliği (dosya adı kökü); aynı görüntünün bileşenleri aynı değer
    split       str    "train" | "val" | "test"
    class_id    int    veri setinin kendi sınıf numarası
    class_name  str    veri setinin kendi sınıf adı (TF-25 eşlemesi ayrı: configs/class_map.yaml, #15)
    grams       float  bileşenin tartılmış ağırlığı (> 0)
    cx, cy, w, h float bileşen kutusu, [0,1] normalize (YOLO); kutu yoksa NaN → bileşen = tüm görüntü

Kullanım: `from kalori.data.fpb import load_fpb; df = load_fpb("../data/raw/fpb", "val")`
"""

COLUMNS = ["image", "image_id", "split", "class_id", "class_name", "grams", "cx", "cy", "w", "h"]
