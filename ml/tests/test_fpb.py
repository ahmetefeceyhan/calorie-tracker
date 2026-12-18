"""FPB yükleyicisi (kalori.data.fpb) ve M2 değerlendirmesi (#21) — sahte, küçük bir FPB klasörüyle."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from kalori.data import COLUMNS
from kalori.data.fpb import class_names, load_fpb, summary
from kalori.m2_geometry.eval_fpb import evaluate, main, serving_order_acc, spearman

sys.path.insert(0, str(Path(__file__).parent))
from m2_scenes import scene  # noqa: E402


def _fake_fpb(root: Path) -> None:
    """HF düzeni: <kök>/Food_Portion_Benchmark/{train,val,test}/{images,labels}; test etiketsiz."""
    base = root / "Food_Portion_Benchmark"
    for split in ("train", "val", "test"):
        (base / split / "images").mkdir(parents=True)
        (base / split / "labels").mkdir(parents=True)
    # val: iki sınıf, porsiyon büyüdükçe gram artar (gram ∝ yemek alanı)
    for i, frac in enumerate([0.08, 0.15, 0.25, 0.35, 0.45, 0.10, 0.20, 0.30, 0.40, 0.50]):
        img, gt = scene("plate", 30 + 2 * i, frac, seed=i, size=(480, 640))
        cid = 98 if i < 5 else 107  # plov, rice
        cv2.imwrite(str(base / "val" / "images" / f"v{i}.jpg"), img)
        (base / "val" / "labels" / f"v{i}.txt").write_text(f"{cid} 0.5 0.5 0.4 0.4 {gt['food_area'] / 100:.1f}\n")
    # çok bileşenli görüntü + ağırlıksız (düz YOLO) satır + 0 gram satır
    cv2.imwrite(str(base / "val" / "images" / "multi.jpg"), scene("plate", 30, 0.3, seed=99, size=(480, 640))[0])
    (base / "val" / "labels" / "multi.txt").write_text(
        "16 0.3 0.5 0.2 0.2 80\n44 0.7 0.5 0.2 0.2 50\n16 0.5 0.5 0.1 0.1\n1 0.1 0.1 0.1 0.1 0\n"
    )
    cv2.imwrite(str(base / "train" / "images" / "t0.jpg"), np.zeros((32, 32, 3), np.uint8))
    (base / "train" / "labels" / "t0.txt").write_text("0 0.5 0.5 1 1 100\n")
    cv2.imwrite(str(base / "test" / "images" / "x0.jpg"), np.zeros((32, 32, 3), np.uint8))  # etiketsiz


def test_class_names():
    names = class_names()
    assert len(names) == 138 and names[98] == "plov" and names[107] == "rice"


def test_load_fpb_common_format(tmp_path):
    _fake_fpb(tmp_path)
    val = load_fpb(tmp_path, "val")
    assert list(val.columns) == COLUMNS
    assert val["image_id"].nunique() == 11 and len(val) == 12  # 10 tek + multi'nin 2 geçerli bileşeni
    assert set(val["split"]) == {"val"} and (val["grams"] > 0).all()
    assert set(val.loc[val["image_id"] == "multi", "class_name"]) == {"bread", "egg"}
    assert len(load_fpb(tmp_path, "train")) == 1
    assert load_fpb(tmp_path, "test").empty  # test etiketleri gizli
    assert "11 görüntü" in summary(val)


def test_labels_next_to_images(tmp_path):
    d = tmp_path / "valid"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), np.zeros((8, 8, 3), np.uint8))
    (d / "a.txt").write_text("5 0.5 0.5 1 1 42.5\n")
    df = load_fpb(tmp_path, "val")
    assert len(df) == 1 and df.iloc[0]["grams"] == 42.5 and df.iloc[0]["class_name"] == class_names()[5]


def test_evaluate_ranks_portions(tmp_path):
    _fake_fpb(tmp_path)
    r = evaluate(load_fpb(tmp_path, "val"), workers=1, min_per_class=5, progress=False)
    s = r["summary"]
    assert s["n_images"] == 11 and s["plate_found_rate"] > 0.9
    assert s["n_classes_used"] == 2
    assert s["spearman_within_class_median"]["ours"] > 0.8  # sentetik: alan ↔ gram neredeyse monoton
    assert s["subsets"]["tek_bilesen"]["n_components"] == 10
    assert s["spearman_within_class_median"]["ours_box"] > 0.8  # kutu tabağın içinde → aynı tabak seçilir
    assert s["serving_order_acc"]["ours"][0] > 0.9  # multi.jpg'nin 2 bileşeni hariç


def test_cli_writes_outputs(tmp_path):
    _fake_fpb(tmp_path)
    out = tmp_path / "out"
    main(["--root", str(tmp_path), "--workers", "1", "--min-per-class", "5", "--debug", "2", "--out", str(out)])
    for f in ("results.json", "results.md", "per_class.csv", "components.csv"):
        assert (out / f).exists()
    assert len(list((out / "debug").glob("*.jpg"))) == 2


def test_serving_order_acc():
    d = pd.DataFrame({"class_name": ["a"] * 6, "grams": [10, 10, 20, 20, 30, 30], "f": [1, 1.2, 2, 2.1, 1.5, 1.6]})
    acc, n = serving_order_acc(d, "f")  # ortalamalar 1.1, 2.05, 1.55 → (10<20 ✓, 10<30 ✓, 20<30 ✗)
    assert n == 1 and abs(acc - 2 / 3) < 1e-9


def test_spearman_degenerate():
    assert np.isnan(spearman(np.array([1.0, 1, 1, 1, 1]), np.arange(5.0)))
    assert spearman(np.arange(6.0), np.arange(6.0) ** 2) == 1.0
