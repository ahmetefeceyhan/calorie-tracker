"""Ortak formattaki (kalori.data) yükleyici çıktısından M3'ün porsiyon tabloları.

Kullanım:
    clean_fpb(load_fpb(split="train"))        → (görüntü, sınıf) başına bir porsiyon
    dish_totals(load_nutrition5k(split=...))  → tabak başına toplam ağırlık
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from kalori.data import COLUMNS

MAX_GRAMS = 3000.0  # tek porsiyon için bunun üstü ölçüm hatası sayılır
SAME_PICTURE = 5.0  # 16×16 gri küçük resimde ortalama mutlak fark bunun altındaysa aynı fotoğraf
_AUGMENT_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")  # Roboflow'un çoğaltılmış kopyaları
_BOX = ["cx", "cy", "w", "h"]
DISH_COLUMNS = ["image", "image_id", "split", "class_name", "grams", "class_share"]


def _merge_boxes(df: pd.DataFrame) -> pd.DataFrame:
    """Bir porsiyon birkaç kutuyla işaretlenince FPB gramajı kutulara bölüyor: topla, kutuları birleştir."""
    edges = df.assign(left=df.cx - df.w / 2, right=df.cx + df.w / 2, top=df.cy - df.h / 2, bottom=df.cy + df.h / 2)
    merged = edges.groupby(["image", "image_id", "split", "class_id", "class_name"], as_index=False).agg(
        grams=("grams", "sum"),
        left=("left", "min"),
        right=("right", "max"),
        top=("top", "min"),
        bottom=("bottom", "max"),
    )
    return merged.assign(
        cx=(merged.left + merged.right) / 2,
        cy=(merged.top + merged.bottom) / 2,
        w=merged.right - merged.left,
        h=merged.bottom - merged.top,
    )[COLUMNS]


def _thumbnail(image: str) -> np.ndarray:
    with Image.open(Path(image)) as handle:
        return np.asarray(handle.convert("L").resize((16, 16)), dtype=float)


def _same_picture(thumbs: list[np.ndarray], i: int, j: int) -> bool:
    return bool(np.abs(thumbs[i] - thumbs[j]).mean() < SAME_PICTURE)


def _distinct(variants: list[tuple[str, tuple]]) -> set[str]:
    """(görüntü, etiketler) listesinden her farklı resim bir kez; aynı resmin etiketleri çelişiyorsa hiçbiri."""
    if len(variants) == 1:
        return {variants[0][0]}
    thumbs = [_thumbnail(image) for image, _ in variants]
    kept: set[str] = set()
    for i, (image, labels) in enumerate(variants):
        twins = [j for j in range(len(variants)) if j != i and _same_picture(thumbs, i, j)]
        if all(variants[j][1] == labels for j in twins) and not any(j < i for j in twins):
            kept.add(image)
    return kept


def _kept_images(portions: pd.DataFrame) -> set[str]:
    """Roboflow'un çoğaltılmış kopyaları teke iner; dosya adı aynı olan farklı fotoğraflar kalır."""
    groups: dict[tuple[str, str], list[tuple[str, tuple]]] = {}
    for (image, image_id, split), part in portions.groupby(["image", "image_id", "split"], sort=True):
        labels = tuple(sorted(zip(part.class_name, part.grams, strict=True)))
        groups.setdefault((split, _AUGMENT_SUFFIX.sub("", image_id)), []).append((image, labels))
    return set().union(*(_distinct(variants) for variants in groups.values()))


def _dish_ids(portions: pd.DataFrame) -> pd.Series:
    """Görüntünün tüm bileşenlerinden tek kimlik: "fpb:plov:300|salad:100"."""
    parts = pd.Series(
        [f"{name}:{grams:g}" for name, grams in zip(portions.class_name, portions.grams, strict=True)],
        index=portions.index,
        dtype=object,
    )
    signature = parts.groupby(portions.image).agg(lambda x: "fpb:" + "|".join(sorted(x)))
    return portions.image.map(signature).astype(object)


def clean_fpb(df: pd.DataFrame) -> pd.DataFrame:
    """FPB satırlarını (görüntü, sınıf) porsiyonlarına indirir ve `dish_id` ekler.

    FPB aynı tabağı birden çok split'e koyar; sızıntısız bölme `dish_id`'ye (görüntünün bileşen imzası) göre
    yapılır. Sınır: aynı porsiyon başka bir bileşen bileşimiyle yeniden fotoğraflandıysa ayrı kimlik alır
    (porsiyon üzerinden de bağlamak satırların yarısını tek gruba topluyor).
    """
    portions = _merge_boxes(df)
    portions = portions[portions.grams <= MAX_GRAMS]
    portions = portions[portions.image.isin(_kept_images(portions))].reset_index(drop=True)
    return portions.assign(dish_id=_dish_ids(portions))


def dish_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Tabak başına toplam ağırlık; `class_name` = ağırlıkça en büyük bileşen, `class_share` = onun payı."""
    keys = ["image", "image_id", "split"]
    parts = df.groupby([*keys, "class_name"], as_index=False, sort=False).grams.sum()
    per_dish = parts.groupby(keys, sort=False).grams
    total = per_dish.transform("sum")
    totals = parts.assign(grams=total, class_share=parts.grams / total)
    return totals.loc[per_dish.idxmax(), DISH_COLUMNS].reset_index(drop=True)
