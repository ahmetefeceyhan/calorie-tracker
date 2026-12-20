"""Ortak formattaki (kalori.data) yükleyici çıktısından M3'ün porsiyon tabloları.

Kullanım:
    clean_fpb(load_fpb(split="train"))        → (görüntü, sınıf) başına bir porsiyon
    fit_dishes(df) / holdout_dishes(df)       → öncül fit'i ile simülatör havuzunun tek bölmesi (dish_id'ye göre)
    dish_totals(load_nutrition5k(split=...))  → tabak başına toplam ağırlık
"""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from kalori.data import COLUMNS

MAX_GRAMS = 3000.0  # tek porsiyon için bunun üstü ölçüm hatası sayılır
SAME_PICTURE = 5.0  # 16×16 gri küçük resimde ortalama mutlak fark bunun altındaysa aynı fotoğraf
_AUGMENT_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")  # Roboflow'un çoğaltılmış kopyaları
_BOX = ["cx", "cy", "w", "h"]
# Aynı çekimin açıları: tarihli adlarda tarihe kadar, diğerlerinde porsiyon boyuna kadar olan kısım ortaktır.
_DATE = r"\d{1,2}(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_SESSION = (re.compile(rf"(.*?_{_DATE})(?=_|$)"), re.compile(r"(.*?_(?:small|average|big))(?=_|$)"))
HOLDOUT_SHARE = 0.3  # tabakların bu kadarını öncül görmez; simülatör yalnız bunlardan yer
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


def _distinct(variants: list[tuple[str, tuple]], thumbnails: dict[str, np.ndarray]) -> set[str]:
    """(görüntü, etiketler) listesinden her farklı resim bir kez; aynı resmin etiketleri çelişiyorsa hiçbiri."""
    if len(variants) == 1:
        return {variants[0][0]}
    thumbs = [thumbnails[image] for image, _ in variants]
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
    compared = [image for variants in groups.values() if len(variants) > 1 for image, _ in variants]
    with ThreadPoolExecutor() as threads:  # binlerce görüntü açılıyor
        thumbnails = dict(zip(compared, threads.map(_thumbnail, compared), strict=True))
    return set().union(*(_distinct(variants, thumbnails) for variants in groups.values()))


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


def _held_out(dish_id: str) -> bool:
    """Yalnız kimliğe bağlı: hangi bölümden ya da hangi sırayla yüklendiği sonucu değiştirmez."""
    return int.from_bytes(hashlib.sha256(dish_id.encode()).digest()[:8], "big") / 2**64 < HOLDOUT_SHARE


def _session(image_id: str) -> str:
    name = _AUGMENT_SUFFIX.sub("", image_id)
    matches = (pattern.match(name) for pattern in _SESSION)
    return next((m.group(1) for m in matches if m), name)


def fit_dishes(df: pd.DataFrame) -> pd.DataFrame:
    """Öncül (ve PCA) fit'inin görebileceği satırlar."""
    return df[~df.dish_id.map(_held_out).astype(bool)]


def holdout_dishes(df: pd.DataFrame) -> pd.DataFrame:
    """Öncülün hiç görmediği tabaklar (simülasyon, değerlendirme). `df` train satırlarını da içermeli.

    Ayrılan tabaktan ayrıca, herhangi bir açısı öncüle girmiş çekim oturumu da çıkarılır: bir açıda bileşen
    etiketsiz kalınca dish_id değişiyor ama tabak aynı.
    """
    held = df.dish_id.map(_held_out).astype(bool)
    seen = set(df[~held & (df.split == "train")].image_id.map(_session))
    return df[held & ~df.image_id.map(_session).isin(seen).astype(bool)]


def dish_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Tabak başına toplam ağırlık; `class_name` = ağırlıkça en büyük bileşen, `class_share` = onun payı."""
    keys = ["image", "image_id", "split"]
    parts = df.groupby([*keys, "class_name"], as_index=False, sort=False).grams.sum()
    per_dish = parts.groupby(keys, sort=False).grams
    total = per_dish.transform("sum")
    totals = parts.assign(grams=total, class_share=parts.grams / total)
    return totals.loc[per_dish.idxmax(), DISH_COLUMNS].reset_index(drop=True)
