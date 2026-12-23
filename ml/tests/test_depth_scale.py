"""#35: derinlikle tabak çapı — model indirmeden (sahte derinlik haritasıyla)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kalori.m2_geometry import eval_depth
from kalori.m2_geometry.depth_scale import DEFAULT_F35_MM, focal_px, plate_diameter_cm, train_focal_px
from kalori.m2_geometry.features import Ellipse

sys.path.insert(0, str(Path(__file__).parent))


def _plate(a=300.0, b=240.0):
    return Ellipse(640, 480, a, b, 0.0, _w=a, _h=b)


def test_diameter_from_depth():
    depth = np.full((960, 1280), 0.5)  # tabak 50 cm uzakta
    f = 1000.0
    # çap = 2a·Z/f = 600 · 0.5 / 1000 m = 30 cm
    assert abs(plate_diameter_cm(_plate(), depth, f) - 30.0) < 1e-6


def test_rim_depth_ignores_food_on_plate():
    depth = np.full((960, 1280), 0.5)
    depth[400:560, 560:720] = 0.42  # tabağın ortasındaki yemek kameraya daha yakın
    assert abs(plate_diameter_cm(_plate(), depth, 1000.0) - 30.0) < 1e-6


def test_out_of_range_is_rejected():
    depth = np.full((960, 1280), 0.5)
    assert plate_diameter_cm(_plate(a=100, b=80), depth, 1000.0) is None  # 10 cm: tabak değil
    assert plate_diameter_cm(_plate(), np.full((960, 1280), np.nan), 1000.0) is None


def test_fov_correction_scales_depth():
    depth = np.full((960, 1280), 0.5)
    f = 2 * train_focal_px(1280)  # telefon modelin eğitim kamerasının 2 katı odakta → derinlik 2 kat
    plain = plate_diameter_cm(_plate(a=150, b=120), depth, f)
    corr = plate_diameter_cm(_plate(a=150, b=120), depth, f, fov_correction=True)
    assert plain is None or abs(corr / plain - 2) < 1e-6


def test_focal_from_exif_and_default(tmp_path):
    p = tmp_path / "a.jpg"
    img = Image.new("RGB", (400, 300))
    exif = img.getexif()
    exif.get_ifd(0x8769)[41989] = 26  # FocalLengthIn35mmFilm
    img.save(p, exif=exif.tobytes())
    f, src = focal_px(p, 4000, 3000)
    assert src == "exif_35mm" and abs(f - 26 * 5000 / 43.27) < 1e-6
    f2, src2 = focal_px(None, 4000, 3000)
    assert src2 == "default" and abs(f2 - DEFAULT_F35_MM * 5000 / 43.27) < 1e-6


def test_eval_measure_with_fake_model(tmp_path):
    from test_fpb import _fake_fpb

    _fake_fpb(tmp_path)

    class Fake:
        def __call__(self, img):
            return np.full(img.shape[:2], 0.5, np.float32)

    rows = [
        eval_depth.measure(p, Fake()) for p in sorted((tmp_path / "Food_Portion_Benchmark/val/images").glob("v*.jpg"))
    ]
    assert all("plate_cm" in r for r in rows)  # sentetik sahnelerde tabak hep bulunur
    s = eval_depth.summarize(__import__("pandas").DataFrame(rows))
    assert s["n_images"] == 10 and "plate_cm" in s


def test_volume_scale_invariant_and_close():
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    depth, food, plate, true, f = depth_scene()
    a = food_volume_features(plate, food, depth, f)
    b = food_volume_features(plate, food, depth * 2.3, f)  # model uzaklığı 2,3 kat fazla tahmin etse de
    assert abs(a["log_vol_rel"] - b["log_vol_rel"]) < 1e-6 and abs(a["height_rel"] - b["height_rel"]) < 1e-9
    assert abs(a["log_vol_rel"] - np.log(true)) < 0.2  # gerçek hacmin ~%20'si içinde


def test_volume_grows_with_height():
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    vols = [food_volume_features(*_pick(depth_scene(food_h=h)))["log_vol_rel"] for h in (0.01, 0.02, 0.04)]
    assert vols[0] < vols[1] < vols[2]
    assert abs((vols[2] - vols[0]) - np.log(4)) < 0.3  # yükseklik 4 kat → hacim ~4 kat


def _pick(scene):
    depth, food, plate, _, f = scene
    return plate, food, depth, f


def test_eval_volume_end_to_end(tmp_path):
    from test_fpb import _fake_fpb

    from kalori.m2_geometry import eval_volume

    _fake_fpb(tmp_path)

    class Fake:  # görüntünün ortasında kameraya doğru bir tümsek (yemek): hesap uçtan uca çalışmalı
        def __call__(self, img):
            h, w = img.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            bump = np.exp(-(((xx - w / 2) / (0.12 * w)) ** 2 + ((yy - h / 2) / (0.12 * h)) ** 2))
            return (0.6 - 0.04 * bump).astype(np.float32)

    out = tmp_path / "out"
    orig = eval_volume.DepthModel
    eval_volume.DepthModel = Fake
    try:
        eval_volume.main(["--root", str(tmp_path), "--limit", "0", "--min-per-class", "3", "--out", str(out)])
    finally:
        eval_volume.DepthModel = orig
    s = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert s["n_with_plate"] >= 10 and s["features"]["area"]["serving_order_acc"] > 0.9
    assert len(list((out / "cache").glob("*.npz"))) == 11

    class Boom:  # ikinci çalıştırma önbellekten: model hiç çağrılmamalı
        def __init__(self):
            raise AssertionError("önbellek kullanılmadı")

    eval_volume.DepthModel = Boom
    try:
        eval_volume.main(["--root", str(tmp_path), "--limit", "0", "--min-per-class", "3", "--out", str(out)])
    finally:
        eval_volume.DepthModel = orig
    assert json.loads((out / "results.json").read_text(encoding="utf-8")) == s
    eval_volume.DepthModel = Boom  # eşik taraması da önbellekten
    try:
        eval_volume.main(
            ["--root", str(tmp_path), "--limit", "0", "--min-per-class", "3", "--out", str(out), "--mask-h", "0.02"]
        )
    finally:
        eval_volume.DepthModel = orig
    assert "dm0.02_vol" in json.loads((out / "results.json").read_text(encoding="utf-8"))["features"]


def test_depth_mask_ignores_bad_color_mask():
    """Renk maskesi bütün tabağı kaplasa (yandan çekimde olduğu gibi) bile derinlik maskesi yalnızca yemeği alır."""
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features
    from kalori.m2_geometry.features import _ellipse_mask

    depth, food, plate, true, f = depth_scene(food_h=0.03)
    whole_plate = (_ellipse_mask(depth.shape, plate, 1.0) > 0).astype(np.uint8)
    r = food_volume_features(plate, whole_plate, depth, f)
    assert abs(r["dm_log_vol_rel"] - np.log(true)) < 0.25
    assert r["dm_log_area_rel"] < r["log_area_rel"] - 0.5  # derinlik maskesi tabağın küçük bir kısmı


def test_signed_height_sees_fill_level_below_rim():
    """Kâsedeki çorba ağzın altında: kırpılmış yükseklik 0, işaretli yükseklik doluluk arttıkça büyür."""
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    vals = []
    for h in (-0.06, -0.03, -0.01):  # yüzey ağzın 6 / 3 / 1 cm altında
        depth, food, plate, _, f = depth_scene(food_h=h, food_r=0.1)
        r = food_volume_features(plate, food, depth, f)
        assert r["height_rel"] < 1e-6
        vals.append(r["height_signed"])
    assert vals[0] < vals[1] < vals[2] < 0


def test_mask_threshold_sweep_keys():
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    depth, food, plate, true, f = depth_scene(food_h=0.03)
    r = food_volume_features(plate, food, depth, f, mask_hs=(0.005, 0.05))
    assert {"dm0.005_log_vol_rel", "dm0.05_log_vol_rel"} <= r.keys()
    # 3 cm yüksekliğindeki yemek: eşik 0,05·26 cm = 1,3 cm'nin üstünde kalır, hacim aşağı yukarı aynı
    assert abs(r["dm0.05_log_vol_rel"] - np.log(true)) < 0.3


def test_tflite_pre_post_roundtrip_portrait():
    """Dikey görüntü döndürülüp modele verilir, derinlik geri döndürülür: piksel (y, x) yine (y, x)'e düşer."""
    from kalori.m2_geometry.depth_scale import TFL_H, TFL_W, tflite_input, tflite_output

    img = np.zeros((640, 480, 3), np.uint8)
    img[50:150, 20:120] = 255  # sol üstte beyaz kare
    x, portrait = tflite_input(img)
    assert portrait and x.shape == (1, TFL_H, TFL_W, 3) and x.dtype == np.float32 and x.max() <= 1.0
    fake_depth = x[0, :, :, 0]  # "derinlik" = parlaklık: geri dönüşte kare yine sol üstte olmalı
    d = tflite_output(fake_depth, portrait, img.shape[:2])
    assert d.shape == (640, 480)
    assert d[100, 70] > 0.9 and d[100, 400] < 0.1 and d[600, 70] < 0.1


@pytest.mark.parametrize("tilt", [0, 30, 50])
@pytest.mark.parametrize("rim_h,food_h", [(0.02, 0.01), (0.025, 0.006)])
def test_raised_rim_falls_back_to_floor(tilt, rim_h, food_h):
    """iPhone denemesi: gerçek tabakta kenar tabandan yüksek; yassı yemek kenar düzleminin altında kalınca kenara göre
    derinlik maskesi boş (hacim null). O zaman tabana göre ölçülür; yükseltilmiş kenar maskeye girmez."""
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    depth, food, plate, true, f = depth_scene(tilt_deg=tilt, food_h=food_h, rim_h=rim_h)
    r = food_volume_features(plate, food, depth, f)
    assert "dm_log_vol_rel" not in r  # kenara göre: boş (eski davranış)
    assert r["floor_rel"] == pytest.approx(-rim_h / 0.26, abs=0.01)
    assert r["fdm_log_vol_rel"] == pytest.approx(np.log(true), abs=0.5)
    assert r["vdm_log_vol_rel"] == r["fdm_log_vol_rel"]


def test_rim_result_kept_when_present():
    """Kenara göre derinlik maskesi doluysa uygulamanın değeri odur (FPB'de daha iyi sıralama)."""
    from m2_depth_scene import depth_scene

    from kalori.m2_geometry.depth_scale import food_volume_features

    for rim_h in (0.0, 0.02):
        depth, food, plate, true, f = depth_scene(tilt_deg=30, food_h=0.03, rim_h=rim_h)
        r = food_volume_features(plate, food, depth, f)
        assert r["vdm_log_vol_rel"] == r["dm_log_vol_rel"]
        assert r["vdm_log_area_rel"] == r["dm_log_area_rel"]
    depth, food, plate, true, f = depth_scene(tilt_deg=30)
    assert food_volume_features(plate, food, depth, f)["floor_rel"] == pytest.approx(0, abs=1e-3)
