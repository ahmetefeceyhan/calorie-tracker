"""Nutrition5k yükleyicisi (#8; format: kalori/data/__init__.py, bileşen başına bir satır).

Kaynak: gs://nutrition5k_dataset/nutrition5k_dataset (CC BY 4.0). `metadata/` + `dish_ids/` yeterli; görüntüler
isteğe bağlı, bu yüzden `image` yolundaki dosya diskte olmayabilir. Kutu bilgisi yok: `cx..h` = NaN.

Bölümler veri setinin resmi RGB listeleridir: yalnızca "train" ve "test". Listede olmayan tabaklar atlanır.
Bozuk tabaklar (ağırlıksız, MAX_GRAMS üstü, malzeme toplamı tartılan toplamla uyuşmayan, boş tabak)
tümüyle atlanır.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from kalori.data import COLUMNS

DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "nutrition5k"
SPLITS = ("train", "test")
MAX_GRAMS = 3000.0  # tek tabak için bunun üstü ölçüm hatası sayılır
MISMATCH_GRAMS, MISMATCH_SHARE = 5.0, 0.05  # malzeme toplamı ile tartılan tabak arasındaki izin verilen fark
_HEADER_FIELDS = 6  # dish_id, kalori, toplam gram, yağ, karbonhidrat, protein
_INGREDIENT_FIELDS = 7  # id, ad, gram, kalori, yağ, karbonhidrat, protein


def _dish_rows(fields: list[str], split: str, root: Path) -> list[list]:
    dish, total = fields[0], float(fields[2])
    items = fields[_HEADER_FIELDS:]
    ingredients = [
        (int(items[i].removeprefix("ingr_")), items[i + 1], float(items[i + 2]))
        for i in range(0, len(items) - _INGREDIENT_FIELDS + 1, _INGREDIENT_FIELDS)
    ]
    if not ingredients or not 0 < total <= MAX_GRAMS:
        return []
    _, heaviest, _ = max(ingredients, key=lambda item: item[2])
    summed = sum(grams for _, _, grams in ingredients)
    if heaviest == "plate only" or abs(summed - total) > max(MISMATCH_GRAMS, MISMATCH_SHARE * total):
        return []
    image = str(root / "imagery" / "realsense_overhead" / dish / "rgb.png")
    box = [float("nan")] * 4
    return [[image, dish, split, number, name, grams, *box] for number, name, grams in ingredients if grams > 0]


def load_nutrition5k(root: Path | str = DEFAULT_ROOT, split: str = "train") -> pd.DataFrame:
    """Ortak formatta DataFrame: istenen resmi bölümün tabakları, malzeme başına satır."""
    if split not in SPLITS:
        raise ValueError(f"Nutrition5k bölümü {SPLITS} olmalı: {split!r}")
    root = Path(root).resolve()
    files = [root / "metadata" / f"dish_metadata_cafe{i}.csv" for i in (1, 2)]
    ids = root / "dish_ids" / "splits" / f"rgb_{split}_ids.txt"
    missing = [str(f) for f in [*files, ids] if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Nutrition5k dosyaları bulunamadı: {missing}")
    wanted = set(ids.read_text(encoding="utf-8").split())
    rows = []
    for path in files:
        with path.open(encoding="utf-8", newline="") as handle:
            for fields in csv.reader(handle):
                if fields and fields[0] in wanted:
                    rows += _dish_rows(fields, split, root)
    return pd.DataFrame(rows, columns=COLUMNS)
