import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from kalori.contracts import validate
from kalori.m2_geometry.features import extract, extract_plates, main, plate_box, select_plates

sys.path.insert(0, str(Path(__file__).parent))
from m2_scenes import multi_scene, scene  # noqa: E402


def test_synthetic_plate_simple():
    img = np.full((480, 640, 3), 60, np.uint8)
    cv2.ellipse(img, (320, 240), (200, 140), 0, 0, 360, (235, 235, 235), -1)  # eğik tabak
    cv2.ellipse(img, (320, 240), (80, 56), 0, 0, 360, (30, 90, 200), -1)  # yemek
    f = validate("geometry_features", extract(img))
    assert f["plate_found"]
    assert 40 < f["tilt_deg"] < 50  # acos(140/200) ≈ 45.6°
    assert abs(f["log_area_ratio"] - np.log((80 * 56) / (200 * 140))) < 0.1


@pytest.mark.parametrize(
    "tilt,frac,color",
    [
        (20, 0.3, (40, 110, 190)),
        (45, 0.2, (60, 160, 90)),
        (60, 0.45, (30, 60, 140)),
        (40, 0.25, (180, 190, 200)),  # tabağa yakın renkte (soluk) yemek
        (30, 0.08, (30, 90, 170)),  # küçük porsiyon
    ],
)
def test_realistic_plate(tilt, frac, color):
    """Dokulu masa, gölge, ışık gradyanı, düzensiz ve dokulu yemek (tests/m2_scenes.py)."""
    img, gt = scene("plate", tilt, frac, seed=tilt, food_color=color)
    f = validate("geometry_features", extract(img))
    assert f["plate_found"] and f["container"] == "plate"
    assert abs(f["tilt_deg"] - tilt) < 4
    assert abs(f["log_area_ratio"] - gt["log_area_ratio"]) < 0.1  # ~%10 alan hatası


def test_tray_is_not_the_plate():
    """FPB'de yemekler tepsi üstünde; tepsinin yuvarlatılmış dikdörtgen kenarı tabak sanılıyordu (#21)."""
    img, gt = scene("plate", 25, 0.3, seed=10, tray=True)
    f = extract(img)
    assert f["plate_found"] and abs(f["ellipse"]["a"] / gt["plate_a"] - 1) < 0.05
    assert abs(f["log_area_ratio"] - gt["log_area_ratio"]) < 0.1


def test_plate_touching_napkin():
    """Tabağa değen peçete tabak konturunu bozuyordu; yay parçalarından elips önerisi bunu çözer (#21)."""
    img, gt = scene("plate", 30, 0.3, seed=11, napkin=True)
    f = extract(img)
    assert f["plate_found"] and abs(f["ellipse"]["a"] / gt["plate_a"] - 1) < 0.05
    assert abs(f["log_area_ratio"] - gt["log_area_ratio"]) < 0.1


def test_bowl_detected():
    img, _ = scene("bowl", 35, 0.35, seed=35)
    assert extract(img)["container"] == "bowl"


def test_no_plate_does_not_fail():
    img, gt = scene("none", 0, 0.3, seed=0)
    f, dbg = extract(img, return_debug=True)
    validate("geometry_features", f)
    assert not f["plate_found"] and f["log_area_ratio"] is None and f["container"] == "none"
    assert abs(dbg["food_rel_size"] / (gt["food_area"] / img.shape[0] / img.shape[1]) - 1) < 0.2


def test_monotonic_in_portion():
    vals = [extract(scene("plate", 35, fr, seed=3)[0])["log_area_ratio"] for fr in (0.1, 0.2, 0.35, 0.5)]
    assert all(a < b for a, b in zip(vals, vals[1:], strict=False))


def test_cli_writes_debug_images(tmp_path):
    img, _ = scene("plate", 30, 0.3, seed=1, size=(480, 640))
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    main([str(tmp_path / "a.jpg"), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "a_m2.jpg").exists() and (tmp_path / "out" / "summary.json").exists()


def test_golden_up_to_date():
    """contracts/examples/m2_geometry_golden.json = bugünkü features.py çıktısı (Dart portu buna karşı test edilir).
    Kırılırsa: python tests/make_m2_golden.py (ve Dart testini çalıştırın)."""
    from make_m2_golden import GOLDEN, compute

    g = json.loads(GOLDEN.read_text(encoding="utf-8"))
    tol = g["tolerance"]
    for case in g["cases"]:
        exp, got = case["expected"], compute(GOLDEN.parent / case["image"])
        assert got["plate_found"] == exp["plate_found"] and got["container"] == exp["container"], case["image"]
        assert got["food_rel_size"] == pytest.approx(exp["food_rel_size"], rel=tol["food_rel_size_rel"])
        if exp["plate_found"]:
            assert got["tilt_deg"] == pytest.approx(exp["tilt_deg"], abs=tol["tilt_deg"])
            assert got["log_area_ratio"] == pytest.approx(exp["log_area_ratio"], abs=tol["log_area_ratio"])
        assert len(got["plates"]) == len(exp["plates"]), case["image"]


# --- #36 çoklu kap


@pytest.mark.parametrize("n,tilt", [(2, 0), (2, 40), (3, 30)])
def test_multi_plates_found_separately(n, tilt):
    img, gts = multi_scene(n, tilt)
    ps = extract_plates(img)
    assert len(ps) == n
    for g in gts:  # her gerçek kap tam bir seçilen kaba düşer, alan oranı yakın
        hit = [p for p in ps if abs(p["ellipse"]["cx"] - g["cx"]) < 20 and abs(p["ellipse"]["cy"] - g["cy"]) < 20]
        assert len(hit) == 1
        assert hit[0]["container"] == g["kind"]
        assert abs(hit[0]["log_area_ratio"] - g["log_area_ratio"]) < 0.15
        x0, y0, x1, y1 = hit[0]["box"]
        assert x0 < g["cx"] < x1 and y0 < g["cy"] < y1


@pytest.mark.parametrize("kw", [{}, {"tray": True}, {"napkin": True}, {"kind": "bowl"}])
def test_single_plate_scenes_stay_single(kw):
    img, _ = scene(**kw)
    ps = extract_plates(img)
    assert len(ps) == 1
    f = extract(img)
    assert ps[0]["ellipse"]["cx"] == pytest.approx(f["ellipse"]["cx"])
    assert ps[0]["log_area_ratio"] == pytest.approx(f["log_area_ratio"], abs=0.05)


def test_no_plate_gives_empty_list():
    img, _ = scene("none")
    assert extract_plates(img) == []


def test_select_plates_drops_nested_and_small():
    from kalori.m2_geometry.features import Ellipse

    def e(cx, cy, a, score):
        return Ellipse(cx, cy, a, a, 0.0, score=score, _w=a, _h=a)

    big, inner, other, tiny, weak = (
        e(100, 100, 50, 1.0),
        e(102, 100, 38, 0.9),
        e(300, 100, 45, 0.8),
        e(500, 100, 10, 0.9),
        e(700, 100, 50, 0.3),
    )
    assert select_plates([big, inner, other, tiny, weak]) == [big, other]


def test_plate_box_clipped_and_covers_ellipse():
    from kalori.m2_geometry.features import Ellipse

    x0, y0, x1, y1 = plate_box(Ellipse(20, 50, 40, 20, 0.0, _w=40, _h=20), 100, 200)
    assert (x0, y0) == (0, 23) and x1 >= 66 and y1 <= 100
