"""M3 özellik vektörü x (docs/ARAYUZLER.md). x'i üreten tek yer; Dart portu aynı sayıları üretmeli.

x = [plate_found, plate_found ? log(A) - ref : 0, container == bowl, embedding_pca[0..7]]
log(A) = log_area_ratio + 2·log(plate_diameter_cm) + log(π/4)   (A = yemek alanı, cm²)
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

PCA_DIM = 8
FEATURE_NAMES = ["plate_found", "log_area", "is_bowl", *(f"pca{i}" for i in range(PCA_DIM))]


def log_area_cm2(log_area_ratio: float, plate_diameter_cm: float) -> float:
    return float(log_area_ratio + 2 * np.log(plate_diameter_cm) + np.log(np.pi / 4))


def project(embedding: np.ndarray, pca: Mapping) -> np.ndarray:
    return np.asarray(pca["components"]) @ (np.asarray(embedding) - np.asarray(pca["mean"]))


def build_x(geometry: Mapping, embedding: np.ndarray, pca: Mapping, log_area_ref: float) -> np.ndarray:
    """`geometry`: contracts/geometry_features.schema.json sözlüğü; `embedding`: M1'in 768'lik çıktısı."""
    found = bool(geometry["plate_found"])
    area = 0.0
    if found:
        area = log_area_cm2(geometry["log_area_ratio"], geometry["plate_diameter_cm"]) - log_area_ref
    bowl = float(found and geometry["container"] == "bowl")
    return np.concatenate([[float(found), area, bowl], project(embedding, pca)])
