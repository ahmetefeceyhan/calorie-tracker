"""Sentetik 3B sahne: eğik masa düzlemi üstünde tabak ve silindir biçimli yemek → derinlik haritası (metre)."""

import cv2
import numpy as np

from kalori.m2_geometry.features import Ellipse


def depth_scene(
    tilt_deg=35, dist=0.6, plate_r=0.13, food_r=0.06, food_h=0.03, W=640, H=480, f=500.0, rim_h=0.0, rim_w=0.02
):
    """Döner: depth (H,W), food maskesi, tabak elipsi (görüntüde), gerçek hacim/çap³.
    rim_h > 0: gerçek tabaklardaki gibi kenar (dıştan rim_w genişliğinde halka) tabandan rim_h yüksek."""
    t = np.radians(tilt_deg)
    n = np.array([0.0, -np.sin(t), -np.cos(t)])  # masa normali (kameraya doğru)
    c0 = np.array([0.0, 0.0, dist])  # tabak merkezi
    u, v = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) - (H - 1) / 2)
    rays = np.stack([u / f, v / f, np.ones_like(u, float)], -1)

    def hit(offset):  # ışın ile (masa + offset·n) düzleminin kesişimi
        s = ((c0 + offset * n) @ n) / (rays @ n)
        return rays * s[..., None]

    P0, Ph = hit(0.0), hit(food_h)
    e1 = np.cross(n, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def radial(P, off):
        q = P - (c0 + off * n)
        return np.hypot(q @ e1, q @ e2)

    food = radial(Ph, food_h) <= food_r
    depth = np.where(food, Ph[..., 2], P0[..., 2])
    if rim_h > 0:
        Pr = hit(rim_h)
        rr = radial(Pr, rim_h)
        depth = np.where(~food & (rr >= plate_r - rim_w) & (rr <= plate_r), Pr[..., 2], depth)
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rim = c0 + rim_h * n + plate_r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)  # görünen kenar
    px = np.stack([rim[:, 0] / rim[:, 2] * f + (W - 1) / 2, rim[:, 1] / rim[:, 2] * f + (H - 1) / 2], 1)
    (cx, cy), (w, h), a = cv2.fitEllipse(px.astype(np.float32).reshape(-1, 1, 2))
    plate = Ellipse(cx, cy, max(w, h) / 2, min(w, h) / 2, a, _w=w / 2, _h=h / 2)
    true = np.pi * food_r**2 * food_h / (2 * plate_r) ** 3
    return depth, food.astype(np.uint8), plate, true, f
