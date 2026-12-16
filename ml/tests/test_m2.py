import cv2
import numpy as np

from kalori.contracts import validate
from kalori.m2_geometry.features import extract


def test_synthetic_plate():
    img = np.full((480, 640, 3), 60, np.uint8)
    cv2.ellipse(img, (320, 240), (200, 140), 0, 0, 360, (235, 235, 235), -1)  # eğik tabak
    cv2.ellipse(img, (320, 240), (80, 56), 0, 0, 360, (30, 90, 200), -1)  # yemek
    f = validate("geometry_features", extract(img))
    assert f["plate_found"]
    assert 40 < f["tilt_deg"] < 50  # acos(140/200) ≈ 45.6°
    assert -2.4 < f["log_area_ratio"] < -1.2  # gerçek oran (80/200)^2 → log ≈ -1.83
