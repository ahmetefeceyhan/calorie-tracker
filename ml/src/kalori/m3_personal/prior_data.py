"""#16 öncül fit'inin ham verisi: FPB geometri + embedding, TF-25 embedding'leri, N5k gramajları.

Uzun sürdüğü için sonuç data/raw/cache/ altında saklanır. Dosya adı CACHE_INPUTS (M1 modeli, eşleme tablosu, M2
geometri, yükleyici ve bu dosyanın kodu) ile örnekleme sabitlerinden türetilir; biri değişince yeniden üretilir.
"""

from __future__ import annotations

import hashlib
import io
import pickle
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from kalori.data.fpb import load_fpb
from kalori.data.nutrition5k import load_nutrition5k
from kalori.m2_geometry.eval_fpb import _process
from kalori.m3_personal.class_map import CONFIG as CLASS_MAP
from kalori.m3_personal.class_map import ClassSource
from kalori.m3_personal.datasets import clean_fpb, dish_totals, fit_dishes
from kalori.m3_personal.volume import volume_features

RAW = Path(__file__).resolve().parents[4] / "data" / "raw"
MODEL = RAW / "models" / "m1_dyn8.tflite"
TF25 = RAW / "TurkishFoods-25" / "data" / "train-00000-of-00001.parquet"
CACHE_DIR = RAW / "cache"
_KALORI = Path(__file__).resolve().parents[1]
CACHE_INPUTS = (
    MODEL,
    CLASS_MAP,
    *sorted((_KALORI / "m2_geometry").glob("*.py")),
    _KALORI / "data" / "fpb.py",
    _KALORI / "data" / "nutrition5k.py",
    _KALORI / "m3_personal" / "datasets.py",
    _KALORI / "m3_personal" / "volume.py",
    Path(__file__).resolve(),
)
MODEL_ID = "siglip2-base-tf25-finetune-u4-dyn8"
DEFAULT_PLATE_CM = 26.0  # configs/m3.yaml: default_plate_cm (cihazdaki varsayılanla aynı)
IMAGES_PER_PORTION_MAPPED = 10  # eşlenen sınıflar: porsiyon başına en çok bu kadar açı
IMAGES_PER_PORTION_OTHER = 2  # yalnızca β ve PCA için
TF25_PER_CLASS = 40
MIN_SHARE_N5K = 0.5  # malzeme tabağın en az yarısıysa tabak o sınıfın porsiyonu sayılır
SEED = 42


class FpbRow(NamedTuple):
    source_class: str
    grams: float
    geometry: dict
    embedding: np.ndarray


class TrainingData(NamedTuple):
    fpb: list[FpbRow]
    n5k: list[tuple[str, float]]
    pca_embeddings: np.ndarray
    embedding_model: str
    tf25_labels: np.ndarray  # pca_embeddings'in son len(tf25_labels) satırının Türk sınıf adları


def cache_path(directory: Path = CACHE_DIR, inputs: tuple[Path, ...] = CACHE_INPUTS) -> Path:
    constants = (IMAGES_PER_PORTION_MAPPED, IMAGES_PER_PORTION_OTHER, TF25_PER_CLASS, MIN_SHARE_N5K, SEED)
    digest = hashlib.sha256(repr(constants).encode())
    for path in inputs:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))  # satır sonu farkı anahtarı değiştirmesin
    return directory / f"m3_training_{digest.hexdigest()[:12]}.pkl"


def select_portions(df: pd.DataFrame, mapped: set[str]) -> pd.DataFrame:
    """(sınıf, gram) porsiyonu başına sınırlı sayıda görüntü; eşlenen sınıflardan daha çok."""
    shuffled = df.sample(frac=1.0, random_state=SEED)
    order = shuffled.groupby(["class_name", "grams"]).cumcount()
    limit = np.where(shuffled.class_name.isin(mapped), IMAGES_PER_PORTION_MAPPED, IMAGES_PER_PORTION_OTHER)
    return shuffled[order < limit].sort_values(["image", "class_name"]).reset_index(drop=True)


def fit_frame(df: pd.DataFrame, mapped: set[str]) -> pd.DataFrame:
    """Temizlenmiş FPB → öncül fit'ine giren görüntüler (simülatöre ayrılan tabaklar hariç)."""
    return select_portions(fit_dishes(df), mapped)


def _embedder():
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(str(MODEL), num_threads=8)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]["index"]
    out = next(d["index"] for d in interpreter.get_output_details() if d["shape"][-1] == 768)

    def embed(image: Image.Image) -> np.ndarray:
        # contracts/preprocessing.json: EXIF yönü, tüm görüntü 224x224, BOX, [0,1]
        small = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.BOX)
        interpreter.set_tensor(inp, np.asarray(small, dtype=np.float32)[None] / 255.0)
        interpreter.invoke()
        return interpreter.get_tensor(out)[0].copy()

    return embed


def _geometry_rows(df: pd.DataFrame, workers: int) -> dict[int, dict]:
    """Satır → geometri. Tepside birden çok kap olabildiği için tabak, bileşenin kutusunu içeren elipstir."""
    jobs = [(img, [(i, (r.cx, r.cy, r.w, r.h)) for i, r in g.iterrows()]) for img, g in df.groupby("image")]
    with Pool(workers) as pool:
        results = [row for rows in pool.map(_process, jobs, chunksize=4) for row in rows]
    out = {}
    for row in results:
        ratio = row["ours_box"]
        found = bool(np.isfinite(ratio))
        out[row["row"]] = {
            "plate_found": found,
            "container": row["container"] if found else "none",
            "log_area_ratio": float(ratio) if found else None,
            "plate_diameter_cm": DEFAULT_PLATE_CM,
            "log_volume_ratio": None,
            "depth_log_area_ratio": None,
        }
    # #35: telefonun üreteceği hacim alanları (B'nin M2 kodu + HF derinlik modeli); yalnız tabağı bulunan satırlarda
    volume = volume_features(df, {i for i, g in out.items() if g["plate_found"]})
    for i, values in volume.items():
        out[i].update(values)
    return out


def _tf25_rows(classes: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Seçilen TF-25 satırları ve sınıf adları. Etiket numarası contracts/classes.json sırasıdır."""
    import pyarrow.parquet as pq

    table = pq.read_table(TF25).to_pandas()
    picked = table.sample(frac=1.0, random_state=SEED).groupby("label").head(TF25_PER_CLASS)
    picked = picked.sort_index()
    return picked, np.array([classes[label] for label in picked["label"]])


def _n5k_portions(table: dict[str, ClassSource]) -> list[tuple[str, float]]:
    wanted = {name for source in table.values() for name in source.n5k}
    dishes = dish_totals(load_nutrition5k(split="train"))
    keep = dishes[dishes.class_name.isin(wanted) & (dishes.class_share >= MIN_SHARE_N5K)]
    return list(zip(keep.class_name, keep.grams, strict=True))


def load_training_data(table: dict[str, ClassSource], workers: int = 16) -> TrainingData:
    cache = cache_path()
    if cache.exists():
        with cache.open("rb") as handle:
            return pickle.load(handle)  # yalnızca bu modülün kendi yazdığı dosya
    mapped = {name for source in table.values() for name in source.fpb}
    df = fit_frame(clean_fpb(load_fpb(split="train")), mapped)
    geometry = _geometry_rows(df, workers)
    embed = _embedder()
    by_image = {image: embed(Image.open(image)) for image in df.image.unique()}
    fpb = [
        FpbRow(r.class_name, float(r.grams), geometry[i], by_image[r.image]) for i, r in df.iterrows() if i in geometry
    ]
    rows, labels = _tf25_rows(list(table))
    tf25 = [embed(Image.open(io.BytesIO(cell["bytes"]))) for cell in rows["image"]]
    pca_embeddings = np.array([*by_image.values(), *tf25])
    data = TrainingData(fpb, _n5k_portions(table), pca_embeddings, MODEL_ID, labels)
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".tmp")  # yarıda kalan çalıştırma bozuk önbellek bırakmasın
    with partial.open("wb") as handle:
        pickle.dump(data, handle)
    partial.replace(cache)
    return data
