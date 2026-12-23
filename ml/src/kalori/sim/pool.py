"""Simülatörün porsiyon havuzu: öncül fit'inin görmediği FPB tabakları (train + val), geometri + embedding'li.

Yalnızca FPB ile eşleşen Türk sınıfları havuzda bulunur; Nutrition5k'nın görüntüsü indirilmediği için `simit` yok.
Bölme datasets.holdout_dishes'ta (dish_id = görüntünün bileşen imzası). Sınır: aynı porsiyon başka bir bileşimle
yeniden fotoğraflandıysa ayrı tabak sayılır, yani tek bir bileşenin gramı öncülde de görülmüş olabilir.
Aynı çekim oturumu (dosya adından) iki tarafa bölünmez.
"""

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
from PIL import Image

from kalori.data.fpb import load_fpb
from kalori.m3_personal import prior_data as pd_
from kalori.m3_personal.class_map import ClassSource, load_class_map
from kalori.m3_personal.datasets import clean_fpb, holdout_dishes
from kalori.sim.users import Portion


def pool_from_rows(rows: Iterable[tuple], table: dict[str, ClassSource]) -> list[Portion]:
    """(fpb_sınıfı, gram, geometri, embedding) satırları → Türk sınıf kimlikli porsiyonlar.

    Bir FPB sınıfı iki Türk sınıfına eşlenmişse (ör. golubcy) satır ikisine de girer.
    """
    # Görüntü kimliği embedding'den: aynı fotoğrafın birden çok etiket satırı aynı kimliği alır (sızıntı dışlaması
    # satıra değil görüntüye bağlı olmalı).
    ids: dict[bytes, int] = {}
    targets: dict[str, list[int]] = {}
    for class_id, source in enumerate(table.values()):
        for name in source.fpb:
            targets.setdefault(name, []).append(class_id)
    portions = [
        Portion(class_id, grams, geometry, embedding, ids.setdefault(embedding.tobytes(), len(ids)))
        for name, grams, geometry, embedding in rows
        for class_id in targets.get(name, [])
    ]
    return sorted(portions, key=lambda p: p.class_id)


def pool_frame(df: pd.DataFrame, mapped: set[str]) -> pd.DataFrame:
    """Temizlenmiş FPB → havuza giren görüntüler."""
    held = holdout_dishes(df)
    return pd_.select_portions(held[held.class_name.isin(mapped)], mapped)


def labelled_fpb(load: Callable[[str], pd.DataFrame]) -> pd.DataFrame:
    """Etiketli iki bölüm birlikte; biri inmemişse sessizce eksik havuz kurulmaz."""
    frames = {split: load(split) for split in ("train", "val")}
    missing = [split for split, frame in frames.items() if frame.empty]
    if missing:
        raise ValueError(f"FPB bölümü boş: {missing} (python -m kalori.data.fpb --download --split ...)")
    return pd.concat(frames.values())


def _pool_cache() -> Path:
    base = pd_.cache_path()
    own = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:6]
    return base.with_name(base.name.replace("m3_training", "m3_pool").replace(".pkl", f"_{own}.pkl"))


def load_pool(workers: int = 16) -> list[Portion]:
    """Eşlenen sınıfların porsiyonları; ham özellikler data/raw/cache altında saklanır."""
    table = load_class_map()
    cache = _pool_cache()
    if cache.exists():
        with cache.open("rb") as handle:
            return pool_from_rows(pickle.load(handle), table)  # yalnızca bu modülün kendi yazdığı dosya
    mapped = {name for source in table.values() for name in source.fpb}
    df = pool_frame(clean_fpb(labelled_fpb(lambda split: load_fpb(split=split))), mapped)
    geometry = pd_._geometry_rows(df, workers)
    embed = pd_._embedder()
    by_image = {image: embed(Image.open(image)) for image in df.image.unique()}
    rows = [(r.class_name, float(r.grams), geometry[i], by_image[r.image]) for i, r in df.iterrows() if i in geometry]
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".tmp")
    with partial.open("wb") as handle:
        pickle.dump(rows, handle)
    partial.replace(cache)
    return pool_from_rows(rows, table)
