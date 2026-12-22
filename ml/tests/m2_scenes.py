"""Gerçekçi sentetik sahneler (test ve hata ayıklama için). Gerçek alan oranı bilinir."""

import cv2
import numpy as np


def scene(
    kind="plate", tilt=40, food_frac=0.30, seed=0, size=(960, 1280), food_color=(40, 110, 190), tray=False, napkin=False
):
    rng = np.random.default_rng(seed)
    H, W = size
    # ahşap masa dokusu
    yy, xx = np.mgrid[0:H, 0:W]
    grain = (np.sin(xx / 9.0 + 3 * np.sin(yy / 70.0)) * 18 + rng.normal(0, 8, (H, W))).astype(np.float32)
    img = np.stack([70 + grain, 105 + grain, 150 + grain], -1)
    cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-40, 40)
    a = 0.36 * min(H, W) / 0.75 * 0.75
    b = a * np.cos(np.radians(tilt))
    ang = rng.uniform(-10, 10)
    gt = {"plate_area": np.pi * a * b, "plate_a": a}
    if tray:  # FPB'deki gibi tabak bir tepsinin üstünde: yuvarlatılmış dikdörtgen, bej plastik
        t = np.zeros((H, W), np.uint8)
        hw, hh, r = int(a * 1.45), int(b * 1.45), int(0.25 * b)
        x0, x1, y0, y1 = int(cx - hw), int(cx + hw), int(cy - hh), int(cy + hh)
        cv2.rectangle(t, (x0 + r, y0), (x1 - r, y1), 255, -1)
        cv2.rectangle(t, (x0, y0 + r), (x1, y1 - r), 255, -1)
        for px, py in [(x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)]:
            cv2.circle(t, (px, py), r, 255, -1)
        tm = cv2.GaussianBlur(t, (5, 5), 0).astype(np.float32)[..., None] / 255
        img = img * (1 - tm) + tm * (np.array([120, 140, 150], np.float32) + rng.normal(0, 3, (H, W, 1)))
    if kind != "none":
        # gölge
        sh = np.zeros((H, W), np.uint8)
        cv2.ellipse(sh, ((cx + 12, cy + 18), (2 * a, 2 * b), ang), 255, -1)
        sh = cv2.GaussianBlur(sh, (51, 51), 0).astype(np.float32) / 255
        img *= (1 - 0.35 * sh)[..., None]
        plate = np.zeros((H, W), np.uint8)
        cv2.ellipse(plate, ((cx, cy), (2 * a, 2 * b), ang), 255, -1, cv2.LINE_AA)
        pm = plate.astype(np.float32)[..., None] / 255
        shade = 232 - 25 * ((yy - cy) / (b + 1e-6)).clip(-1, 1)[..., None]  # ışık gradyanı
        img = img * (1 - pm) + pm * np.concatenate([shade, shade, shade + 4], -1)
        if kind == "bowl":  # iç kenar halkası
            cv2.ellipse(img, ((cx, cy), (2 * a * 0.78, 2 * b * 0.78), ang), (175, 175, 180), 4, cv2.LINE_AA)
        else:  # tabak düzlüğü (hafif kenar)
            cv2.ellipse(img, ((cx, cy), (2 * a * 0.80, 2 * b * 0.80), ang), (215, 215, 218), 2, cv2.LINE_AA)
    if napkin:  # tabağa değen beyaz peçete (FPB'de sık): tabak konturu peçeteyle birleşir (#21)
        nw, nh = int(0.55 * a), int(0.7 * b)
        x0, y0 = int(cx + 0.92 * a), int(cy - nh / 2)
        cv2.rectangle(img, (x0, y0), (x0 + nw, y0 + nh), (238, 240, 240), -1)
    # düzensiz yemek
    food = np.zeros((H, W), np.uint8)
    r = np.sqrt(food_frac) * a
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    rad = r * (1 + 0.12 * np.sin(3 * t + seed) + 0.06 * rng.normal(size=t.size))
    pts = np.stack([cx + rad * np.cos(t), cy + rad * np.sin(t) * np.cos(np.radians(tilt))], -1).astype(np.int32)
    cv2.fillPoly(food, [pts], 255, cv2.LINE_AA)
    fm = food.astype(np.float32)[..., None] / 255
    tex = rng.normal(0, 22, (H, W, 1)).astype(np.float32)
    img = img * (1 - fm) + fm * (np.array(food_color, np.float32) + tex)
    gt["food_area"] = float((food > 127).sum())
    gt["log_area_ratio"] = float(np.log(gt["food_area"] / gt["plate_area"])) if kind != "none" else None
    return np.clip(img, 0, 255).astype(np.uint8), gt


def multi_scene(
    n=2, tilt=30, seed=0, size=(960, 1280), food_fracs=(0.30, 0.15, 0.45), kinds=("plate", "bowl", "plate")
):
    """#36: masada yan yana n (2-3) kap, her birinde ayrı renkte yemek. gt: kap başına alan oranı ve merkez."""
    rng = np.random.default_rng(seed)
    H, W = size
    yy, xx = np.mgrid[0:H, 0:W]
    grain = (np.sin(xx / 9.0 + 3 * np.sin(yy / 70.0)) * 18 + rng.normal(0, 8, (H, W))).astype(np.float32)
    img = np.stack([70 + grain, 105 + grain, 150 + grain], -1)
    a = 0.2 * W if n == 2 else 0.14 * W
    b = a * np.cos(np.radians(tilt))
    xs = np.linspace(W * (0.28 if n == 2 else 0.2), W * (0.72 if n == 2 else 0.8), n)
    colors = [(40, 110, 190), (30, 140, 60), (60, 60, 170)]
    gts = []
    for i, cx in enumerate(xs):
        cy = H / 2 + rng.uniform(-30, 30)
        ang = rng.uniform(-8, 8)
        sh = np.zeros((H, W), np.uint8)
        cv2.ellipse(sh, ((cx + 10, cy + 15), (2 * a, 2 * b), ang), 255, -1)
        sh = cv2.GaussianBlur(sh, (41, 41), 0).astype(np.float32) / 255
        img *= (1 - 0.35 * sh)[..., None]
        plate = np.zeros((H, W), np.uint8)
        cv2.ellipse(plate, ((cx, cy), (2 * a, 2 * b), ang), 255, -1, cv2.LINE_AA)
        pm = plate.astype(np.float32)[..., None] / 255
        shade = 232 - 25 * ((yy - cy) / (b + 1e-6)).clip(-1, 1)[..., None]
        img = img * (1 - pm) + pm * np.concatenate([shade, shade, shade + 4], -1)
        rim = 0.78 if kinds[i] == "bowl" else 0.80
        col = (175, 175, 180) if kinds[i] == "bowl" else (215, 215, 218)
        cv2.ellipse(img, ((cx, cy), (2 * a * rim, 2 * b * rim), ang), col, 4 if kinds[i] == "bowl" else 2, cv2.LINE_AA)
        food = np.zeros((H, W), np.uint8)
        r = np.sqrt(food_fracs[i]) * a
        t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        rad = r * (1 + 0.12 * np.sin(3 * t + seed + i) + 0.06 * rng.normal(size=t.size))
        pts = np.stack([cx + rad * np.cos(t), cy + rad * np.sin(t) * np.cos(np.radians(tilt))], -1).astype(np.int32)
        cv2.fillPoly(food, [pts], 255, cv2.LINE_AA)
        fm = food.astype(np.float32)[..., None] / 255
        img = img * (1 - fm) + fm * (np.array(colors[i], np.float32) + rng.normal(0, 22, (H, W, 1)))
        fa = float((food > 127).sum())
        gts.append({"cx": cx, "cy": cy, "kind": kinds[i], "log_area_ratio": float(np.log(fa / (np.pi * a * b)))})
    return np.clip(img, 0, 255).astype(np.uint8), gts
