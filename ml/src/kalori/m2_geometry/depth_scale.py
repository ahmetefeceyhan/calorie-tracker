"""#35 — Tek fotoğraftan derinlikle tabak çapı (stretch). Kullanıcıdan hiçbir şey istemez.

Fikir: metrik derinlik modeli tabağın kameraya uzaklığını (Z, metre) verir; kameranın odak uzaklığı (f, piksel) EXIF'ten
gelir. İğne deliği kamerada tabak kenarının büyük ekseni bakış yönüne diktir (kısalmaz), bu yüzden:

    çap ≈ 2a · Z / f          (a: elipsin yarı büyük ekseni, piksel)

Model: Depth Anything V2 Metric Indoor **Small** (24,8 M parametre, Apache-2.0; Base/Large CC-BY-NC → kullanılmaz).
Hypersim'de (oda ölçeği, yatay görüş açısı ~60°) eğitildi: masa üstü yakın çekimde doğruluğu ölçülmeli
(eval_depth.py). Modelin varsaydığı odak uzaklığı ile telefonunki farklıysa derinlik ölçeği kayar; isteğe bağlı
düzeltme: Z · f_gerçek / f_eğitim (fov_correction=True).

Kullanım (Python; cihaz portu doğrulamadan sonra):
    from kalori.m2_geometry.depth_scale import DepthModel, plate_diameter_cm, focal_px
    depth = DepthModel()(img_bgr)                         # (H, W) metre
    d_cm = plate_diameter_cm(plate, depth, focal_px(path, W, H))
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
FULL_FRAME_DIAG_MM = 43.27  # 35 mm film karesinin köşegeni: "35 mm eşdeğeri" odak bu köşegene göre tanımlanır
DEFAULT_F35_MM = 26.0  # EXIF yoksa: telefon ana kamerasının tipik 35 mm eşdeğeri
TRAIN_HFOV_DEG = 60.0  # Hypersim kamerasının yatay görüş açısı (modelin "alıştığı" kamera)
RIM_BAND = (0.85, 1.0)  # derinlik bu halkadan (tabak kenarı) okunur: yemek tabağın üstünde, merkez ondan yüksek
DIAMETER_RANGE_CM = (12.0, 40.0)  # bunun dışındaki tahmin reddedilir (varsayılan çap kullanılır)


def focal_px(path: str | Path | None, width: int, height: int) -> tuple[float, str]:
    """Odak uzaklığı (piksel) ve kaynağı ("exif_35mm" | "exif_mm" | "default").
    EXIF FocalLengthIn35mmFilm (41989) varsa: f = f35 · köşegen_px / 43,27 mm."""
    diag = math.hypot(width, height)
    if path is not None:
        try:
            from PIL import Image

            exif = Image.open(path).getexif()
            sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
            f35 = sub.get(41989) or exif.get(41989)
            if f35:
                return float(f35) * diag / FULL_FRAME_DIAG_MM, "exif_35mm"
        except Exception:  # bozuk/eksik EXIF: varsayılana düş
            pass
    return DEFAULT_F35_MM * diag / FULL_FRAME_DIAG_MM, "default"


def train_focal_px(width: int) -> float:
    return (width / 2) / math.tan(math.radians(TRAIN_HFOV_DEG / 2))


def rim_depth(plate, depth: np.ndarray) -> float | None:
    """Tabak kenarı halkasındaki medyan derinlik (metre). plate: features.Ellipse, derinlik haritasıyla aynı ölçekte."""
    from kalori.m2_geometry.features import _ellipse_mask

    outer = _ellipse_mask(depth.shape, plate, RIM_BAND[1]) > 0
    inner = _ellipse_mask(depth.shape, plate, RIM_BAND[0]) > 0
    ring = outer & ~inner & np.isfinite(depth) & (depth > 0)
    if ring.sum() < 20:
        return None
    return float(np.median(depth[ring]))


def plate_diameter_cm(plate, depth: np.ndarray, f_px: float, fov_correction: bool = False) -> float | None:
    """Tabak çapı (cm) ya da makul aralık dışındaysa None. plate ve f_px, depth haritasının çözünürlüğünde olmalı."""
    z = rim_depth(plate, depth)
    if z is None:
        return None
    if fov_correction:
        z *= f_px / train_focal_px(depth.shape[1])
    d = 2 * plate.a * z / f_px * 100
    lo, hi = DIAMETER_RANGE_CM
    return d if lo <= d <= hi else None


class DepthModel:
    """Depth Anything V2 Metric Indoor Small (transformers). Girdi BGR, çıktı görüntü boyutunda derinlik (metre)."""

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        H, W = img_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.proc(images=pil, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth  # (1, h, w)
        pred = self.torch.nn.functional.interpolate(pred[:, None], size=(H, W), mode="bicubic", align_corners=False)
        return pred[0, 0].float().cpu().numpy()


# ---------------------------------------------------------------------------------------------------------------
# Derinlikle yemek YÜKSEKLİĞİ / HACMİ (ölçekten bağımsız)
#
# Alan oranı yüksekliği göremez (FPB: aynı kapta farklı doluluk). Derinlik haritası görür. Tabak kenarı halkasından
# 3B düzlem uydurulur, her yemek pikselinin düzlemden yüksekliği ölçülür. Hacim tabak çapının küpüne bölünür:
# modelin ölçek hatası (uzaklığı k kat yanlış tahmin) hem hacmi k³, hem çapın küpünü k³ büyütür → oran DEĞİŞMEZ.


def _backproject(us: np.ndarray, vs: np.ndarray, z: np.ndarray, f: float, cx0: float, cy0: float) -> np.ndarray:
    return np.stack([(us - cx0) * z / f, (vs - cy0) * z / f, z], axis=1)


def _fit_plane(P: np.ndarray, iters: int = 2) -> tuple[np.ndarray, np.ndarray] | None:
    """Sağlam düzlem: SVD, her turda medyan mutlak sapmanın 2,5 katından uzak noktalar atılır. (merkez, birim normal)"""
    keep = np.ones(len(P), bool)
    for _ in range(iters + 1):
        if keep.sum() < 20:
            return None
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c, full_matrices=False)[2][-1]
        r = np.abs((P - c) @ n)
        mad = np.median(r[keep]) + 1e-9
        keep = r <= 2.5 * mad / 0.6745 + 1e-6
    if n @ (-c) < 0:  # normal kameraya baksın (kamera orijinde)
        n = -n
    return c, n


def food_volume_features(plate, food: np.ndarray, depth: np.ndarray, f_px: float) -> dict | None:
    """plate (features.Ellipse), food ({0,1} maske) ve depth aynı çözünürlükte. Döner (ya da None):
    height_rel = yemeğin ortalama yüksekliği / tabak çapı; log_vol_rel = log(hacim / çap³); log_area_rel = log(yemek
    taban alanı / tabak alanı) (düzlemde, perspektif düzeltilmiş)."""
    from kalori.m2_geometry.features import _ellipse_mask

    H, W = depth.shape
    cx0, cy0 = (W - 1) / 2, (H - 1) / 2
    ok = np.isfinite(depth) & (depth > 0)
    outer = _ellipse_mask(depth.shape, plate, RIM_BAND[1]) > 0
    inner = _ellipse_mask(depth.shape, plate, RIM_BAND[0]) > 0
    ring = outer & ~inner & ok & (food == 0)
    vs, us = np.nonzero(ring)
    if len(us) < 30:
        return None
    plane = _fit_plane(_backproject(us.astype(float), vs.astype(float), depth[ring], f_px, cx0, cy0))
    if plane is None:
        return None
    c, n = plane
    fm = (food > 0) & ok & (_ellipse_mask(depth.shape, plate, 1.0) > 0)
    if fm.sum() < 20:
        return None
    vs, us = np.nonzero(fm)
    z = depth[fm]
    P = _backproject(us.astype(float), vs.astype(float), z, f_px, cx0, cy0)
    h = np.clip((P - c) @ n, 0, None)
    # pikselin düzlemdeki alanı: (Z/f)² / |cos(ışın, normal)|
    rays = P / np.linalg.norm(P, axis=1, keepdims=True)
    cos = np.clip(np.abs(rays @ n), 0.2, 1.0)
    px_area = (z / f_px) ** 2 / cos
    zr = float(np.median(depth[ring]))
    d = 2 * plate.a * zr / f_px  # tabak çapı, derinlik biriminde
    vol = float((h * px_area).sum())
    area = float(px_area.sum())
    return {
        "height_rel": float((h * px_area).sum() / area) / d,
        "log_vol_rel": float(np.log(max(vol, 1e-12) / d**3)),
        "log_area_rel": float(np.log(area / (np.pi * d * d / 4))),
    }
