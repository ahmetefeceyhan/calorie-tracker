"""M3 özellik vektörü x (docs/ARAYUZLER.md). x'i üreten tek yer; Dart portu aynı sayıları üretmeli.

x = [plate_found, plate_found ? log(A) - ref : 0, container == bowl, embedding_pca[0..7],
     volume_found, volume_found ? log_volume_ratio - ref_v : 0, volume_found ? depth_log_area_ratio - ref_d : 0]
log(A) = log_area_ratio + 2·log(plate_diameter_cm) + log(π/4)   (A = yemek alanı, cm²)
volume_found: tabak bulundu VE iki hacim alanı da (#35, isteğe bağlı) dolu ve sonlu (NaN/inf = eksik).
Eksikse üç değer de 0.
Hacim alanları ölçekten bağımsızdır (çap³'e / tabak alanına oranlar); plate_diameter_cm onlara girmez.
Yeni alanlar 11 boyutlu eski vektörün SONUNA eklendi: ilk 11 indeks değişmedi.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

PCA_DIM = 8
VOLUME_NAMES = ["volume_found", "log_volume", "depth_log_area"]
FEATURE_NAMES = ["plate_found", "log_area", "is_bowl", *(f"pca{i}" for i in range(PCA_DIM)), *VOLUME_NAMES]


def log_area_cm2(log_area_ratio: float, plate_diameter_cm: float) -> float:
    return float(log_area_ratio + 2 * np.log(plate_diameter_cm) + np.log(np.pi / 4))


def project(embedding: np.ndarray, pca: Mapping) -> np.ndarray:
    return np.asarray(pca["components"]) @ (np.asarray(embedding) - np.asarray(pca["mean"]))


def plate_usable(geometry: Mapping) -> bool:
    """Tabak bulundu ve alan oranı ile çap sonlu/pozitif mi (sözleşme bunu dışlar). Değilse tabak bulunmamış sayılır:
    NaN x'e girip kullanıcı durumunu kalıcı bozmasın. k-NN alanı da aynı kuralla kullanır. Dart portu aynısını yapar."""
    area_ratio, diameter = geometry.get("log_area_ratio"), geometry.get("plate_diameter_cm")
    return bool(
        geometry["plate_found"]
        and area_ratio is not None
        and math.isfinite(area_ratio)
        and diameter is not None
        and math.isfinite(diameter)
        and diameter > 0
    )


def build_x(
    geometry: Mapping,
    embedding: np.ndarray,
    pca: Mapping,
    log_area_ref: float,
    volume_refs: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """`geometry`: contracts/geometry_features.schema.json sözlüğü; `embedding`: M1'in 768'lik çıktısı.
    `volume_refs`: (log_volume_ratio, depth_log_area_ratio) için merkezleme değerleri (m3_priors.json)."""
    found = plate_usable(geometry)
    area = 0.0
    if found:
        area = log_area_cm2(geometry["log_area_ratio"], geometry["plate_diameter_cm"]) - log_area_ref
    bowl = float(found and geometry["container"] == "bowl")
    volume = [geometry.get("log_volume_ratio"), geometry.get("depth_log_area_ratio")]
    has_volume = found and all(v is not None and math.isfinite(v) for v in volume)
    extra = [1.0, *(v - ref for v, ref in zip(volume, volume_refs, strict=True))] if has_volume else [0.0, 0.0, 0.0]
    return np.concatenate([[float(found), area, bowl], project(embedding, pca), extra])
