"""M2 — Tabak ve yemek geometrisi (model yok, klasik OpenCV). Rol B, Hafta 2 prototip.

Akış: kenar haritası → elips fit (tabak) → eğim → homografi (elips→daire) → yemek maskesi → özellikler.
Bu ilk sürüm kasıtlı olarak basit; FPB'de değerlendirip iyileştirin (Hough/RANSAC elips, PA1 kodu).
Dart portu (opencv_dart) bu dosyadaki adımları birebir izlemeli.
"""

from __future__ import annotations

import cv2
import numpy as np


def find_plate(img_bgr: np.ndarray, min_rel_area: float = 0.08):
    """En büyük, yeterince elips benzeri konturu tabak kabul eder. Dönüş: ((cx,cy),(w,h),angle) veya None."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = gray.shape
    best, best_area = None, 0.0
    for c in contours:
        if len(c) < 50:
            continue
        ell = cv2.fitEllipse(c)
        (_, _), (w, h), _ = ell
        area = np.pi * w * h / 4
        if area < min_rel_area * H * W or area > 0.98 * H * W:
            continue
        # elips uyumu: kontur alanı / elips alanı
        fill = cv2.contourArea(cv2.convexHull(c)) / (area + 1e-6)
        if 0.85 < fill < 1.15 and area > best_area:
            best, best_area = ell, area
    return best


def tilt_deg(ellipse) -> float:
    (_, _), (w, h), _ = ellipse
    a, b = max(w, h), min(w, h)
    return float(np.degrees(np.arccos(np.clip(b / a, 0, 1))))


def rectify(img: np.ndarray, ellipse) -> tuple[np.ndarray, np.ndarray]:
    """Elipsi daireye çeviren afin/homografi yaklaşımı (küçük açılar için yeterli; sonra tam homografi)."""
    (cx, cy), (w, h), ang = ellipse
    a = max(w, h)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    S = np.array([[a / w, 0, 0], [0, a / h, 0], [0, 0, 1]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    R = np.vstack([M, [0, 0, 1]])
    Hm = T2 @ S @ T1 @ R
    out = cv2.warpPerspective(img, Hm, (img.shape[1], img.shape[0]))
    return out, Hm


def food_mask(img_rect: np.ndarray, center, radius: float, iters: int = 3) -> np.ndarray:
    """Tabak dairesi içinde GrabCut; kenar şeridi kesin arka plan."""
    mask = np.full(img_rect.shape[:2], cv2.GC_BGD, np.uint8)
    cv2.circle(mask, tuple(map(int, center)), int(radius * 0.97), cv2.GC_PR_BGD, -1)
    cv2.circle(mask, tuple(map(int, center)), int(radius * 0.6), cv2.GC_PR_FGD, -1)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img_rect, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)


def extract(
    img_bgr: np.ndarray,
    embedding_pca: list[float] | None = None,
    plate_diameter_cm: float = 26.0,
    diameter_source: str = "default",
) -> dict:
    H, W = img_bgr.shape[:2]
    out = {
        "schema_version": 1,
        "plate_found": False,
        "container": "none",
        "ellipse": None,
        "log_area_ratio": None,
        "plate_rel_size": None,
        "tilt_deg": None,
        "plate_diameter_cm": plate_diameter_cm,
        "diameter_source": diameter_source,
        "embedding_pca": embedding_pca or [],
    }
    ell = find_plate(img_bgr)
    if ell is None:
        return out
    (cx, cy), (w, h), ang = ell
    rect, _ = rectify(img_bgr, ell)
    r = max(w, h) / 2
    m = food_mask(rect, (cx, cy), r)
    plate_area = np.pi * r * r
    out.update(
        plate_found=True,
        container="plate",  # TODO: kase ayrımı (iç gölge / derinlik / sınıf)
        ellipse={"cx": cx, "cy": cy, "a": max(w, h) / 2, "b": min(w, h) / 2, "angle_deg": ang},
        log_area_ratio=float(np.log(max(m.sum(), 1) / plate_area)),
        plate_rel_size=float(np.pi * w * h / 4 / (H * W)),
        tilt_deg=tilt_deg(ell),
    )
    return out
