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


DEPTH_MASK_H = 0.02  # derinlik maskesi: tabak TABANINDAN en az bu kadar (× tabak çapı) yüksekse yemek (FPB taraması)
FLOOR_BAND = 0.80  # taban, bu elipsin içindeki yemeksiz piksellerden
FLOOR_MAX = 0.15  # taban kenardan en fazla çapın bu katı aşağıda (çukur kâse)


def food_volume_features(
    plate, food: np.ndarray, depth: np.ndarray, f_px: float, mask_hs: tuple[float, ...] = ()
) -> dict | None:
    """plate (features.Ellipse), food ({0,1} renk maskesi) ve depth aynı çözünürlükte. Döner (ya da None):
    height_rel   : renk maskesinde ortalama yükseklik (≥ 0'a kırpılmış) / tabak çapı
    log_vol_rel  : log(renk maskesi hacmi / çap³)
    log_area_rel : log(renk maskesinin düzlemdeki alanı / tabak alanı)
    height_signed: renk maskesinde KIRPILMAMIŞ ortalama yükseklik / çap — kâse/bardakta yemek ağzın altındadır;
                   doluluk arttıkça bu değer büyür
    dm_*         : aynısı DERİNLİK MASKESİYLE (tabağın içinde, düzlemden > DEPTH_MASK_H × çap yüksek pikseller;
                   renkten bağımsız, yandan çekimde tabağa taşmaz)
    """
    from kalori.m2_geometry.features import _ellipse_mask

    H, W = depth.shape
    cx0, cy0 = (W - 1) / 2, (H - 1) / 2
    ok = np.isfinite(depth) & (depth > 0)
    outer = _ellipse_mask(depth.shape, plate, RIM_BAND[1]) > 0
    inner = _ellipse_mask(depth.shape, plate, RIM_BAND[0]) > 0
    ring = outer & ~inner & ok
    if (ring & (food == 0)).sum() >= 30:  # renk maskesi halkaya taşmışsa tüm halka (sağlam düzlem aykırıları atar)
        ring &= food == 0
    vs, us = np.nonzero(ring)
    if len(us) < 30:
        return None
    plane = _fit_plane(_backproject(us.astype(float), vs.astype(float), depth[ring], f_px, cx0, cy0))
    if plane is None:
        return None
    c, n = plane
    zr = float(np.median(depth[ring]))
    d = 2 * plate.a * zr / f_px  # tabak çapı, derinlik biriminde

    inside = (_ellipse_mask(depth.shape, plate, 0.95) > 0) & ok
    vs, us = np.nonzero(inside)
    z = depth[inside]
    P = _backproject(us.astype(float), vs.astype(float), z, f_px, cx0, cy0)
    h_signed = (P - c) @ n  # kenar düzlemine göre
    rays = P / np.linalg.norm(P, axis=1, keepdims=True)
    px_area = (z / f_px) ** 2 / np.clip(np.abs(rays @ n), 0.2, 1.0)
    plate_area = np.pi * d * d / 4

    # Taban (iPhone denemesi): gerçek tabakta kenar, yemeğin durduğu tabandan 1-3 cm yüksektir; yassı yemek kenar
    # düzleminin altında kalır ve derinlik maskesi boş çıkar (hacim null). Taban = tabağın iç kısmında yemek olmayan
    # piksellerin medyan yüksekliği. FPB'de tabana göre ölçmek sıralamayı bozdu (kâsede taban görünmüyor, renk maskesi
    # zayıf): bu yüzden yalnız kenara göre derinlik maskesi BOŞSA kullanılır (fdm_ önekiyle her zaman da raporlanır).
    floor_sel = (_ellipse_mask(depth.shape, plate, FLOOR_BAND)[inside] > 0) & (food[inside] == 0)
    floor = 0.0
    if floor_sel.sum() >= 30:
        floor = float(np.clip(np.median(h_signed[floor_sel]), -FLOOR_MAX * d, 0.0))
    # yükseltilmiş kenar halkası tabandan yüksek görünür ama yemek değildir
    in_rim = _ellipse_mask(depth.shape, plate, RIM_BAND[0])[inside] > 0

    def stats(sel: np.ndarray, prefix: str, h: np.ndarray = h_signed) -> dict:
        if sel.sum() < 20:
            return {}
        a, hs = px_area[sel], h[sel]
        hc = np.clip(hs, 0, None)
        area = float(a.sum())
        return {
            f"{prefix}height_rel": float((hc * a).sum() / area) / d,
            f"{prefix}log_vol_rel": float(np.log(max(float((hc * a).sum()), 1e-12) / d**3)),
            f"{prefix}log_area_rel": float(np.log(area / plate_area)),
            f"{prefix}height_signed": float((h_signed[sel] * a).sum() / area) / d,  # kenara göre
        }

    out = stats(food[inside] > 0, "")
    if not out:
        return None
    out.update(stats(h_signed > DEPTH_MASK_H * d, "dm_"))
    for mh in mask_hs:
        out.update(stats(h_signed > mh * d, f"dm{mh:g}_"))
    hf = h_signed - floor
    fdm = stats(in_rim & (hf > DEPTH_MASK_H * d), "fdm_", hf)
    out.update(fdm)
    # uygulamanın kullandığı: kenara göre derinlik maskesi, boşsa tabana göre
    for k in ("log_vol_rel", "log_area_rel"):
        v = out.get(f"dm_{k}", fdm.get(f"fdm_{k}"))
        if v is not None:
            out[f"vdm_{k}"] = v
    out["floor_rel"] = floor / d
    return out


TFL_H, TFL_W = 392, 518  # export_depth.py ile aynı; Dart portu da bunu kullanır


def tflite_input(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Cihazdaki ön işlemenin AYNISI: dikeyse 90° saat yönünde döndür, 518×392'ye INTER_AREA, RGB, [0,1] NHWC."""
    portrait = img_bgr.shape[0] > img_bgr.shape[1]
    if portrait:
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    x = cv2.resize(img_bgr, (TFL_W, TFL_H), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return x[None], portrait


def tflite_output(depth: np.ndarray, portrait: bool, size_hw: tuple[int, int]) -> np.ndarray:
    """(392, 518) derinlik → (dikeyse geri döndür) → görüntü boyutuna INTER_LINEAR."""
    d = depth.reshape(TFL_H, TFL_W).astype(np.float32)
    if portrait:
        d = cv2.rotate(d, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.resize(d, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR)


class TFLiteDepthModel:
    """Cihazdaki modelin Python karşılığı (ai-edge-litert). DepthModel ile aynı arayüz: BGR → derinlik (metre)."""

    def __init__(self, path: str | Path, threads: int = 4):
        from ai_edge_litert.interpreter import Interpreter

        self.it = Interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        x, portrait = tflite_input(img_bgr)
        self.it.set_tensor(self.inp, x)
        self.it.invoke()
        return tflite_output(self.it.get_tensor(self.out), portrait, img_bgr.shape[:2])
