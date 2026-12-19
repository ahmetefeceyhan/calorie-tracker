from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from kalori.data import COLUMNS
from kalori.data.fpb import DEFAULT_ROOT as FPB_ROOT
from kalori.data.fpb import load_fpb
from kalori.m3_personal import datasets as ds


def rows(tmp_path: Path, stem: str, *boxes: tuple, shade: int = 100, split: str = "train") -> list[list]:
    """Ortak formatta satırlar; her kutu (class_name, grams[, cx, cy, w, h])."""
    image = tmp_path / f"{split}-{stem}.png"
    Image.new("L", (32, 32), shade).save(image)
    return [[str(image), stem, split, 0, name, grams, *(box or (0.5, 0.5, 0.2, 0.2))] for name, grams, *box in boxes]


def frame(*groups: list[list]) -> pd.DataFrame:
    return pd.DataFrame([row for group in groups for row in group], columns=COLUMNS)


def test_clean_sums_weight_split_across_boxes(tmp_path: Path):
    out = ds.clean_fpb(
        frame(rows(tmp_path, "a", ("borek", 39.0, 0.2, 0.2, 0.2, 0.2), ("borek", 39.0, 0.6, 0.5, 0.2, 0.4)))
    )
    assert list(out.columns) == [*COLUMNS, "dish_id"]
    row = out.iloc[0]
    assert (len(out), row.grams, row.dish_id) == (1, 78.0, "fpb:borek:78")
    # iki kutunun birleşimi: x 0.1–0.7, y 0.1–0.7
    assert (row.cx, row.cy, row.w, row.h) == pytest.approx((0.4, 0.4, 0.6, 0.6))


def test_clean_keeps_one_of_augmented_copies(tmp_path: Path):
    out = ds.clean_fpb(
        frame(rows(tmp_path, "p_jpg.rf.aa11", ("plov", 150.0)), rows(tmp_path, "p_jpg.rf.bb22", ("plov", 150.0)))
    )
    assert list(out.image_id) == ["p_jpg.rf.aa11"]


def test_clean_keeps_different_photos_sharing_a_file_name(tmp_path: Path):
    out = ds.clean_fpb(
        frame(
            rows(tmp_path, "s.rf.aa", ("plov", 100.0), shade=10),
            rows(tmp_path, "s.rf.bb", ("borek", 200.0), shade=240),
        )
    )
    assert sorted(out.grams) == [100.0, 200.0]


def test_clean_drops_same_picture_with_conflicting_labels(tmp_path: Path):
    out = ds.clean_fpb(frame(rows(tmp_path, "x.rf.aa", ("plov", 113.0)), rows(tmp_path, "x.rf.bb", ("borek", 78.0))))
    assert out.empty and list(out.columns) == [*COLUMNS, "dish_id"]


def test_clean_drops_impossible_weight_and_keeps_input(tmp_path: Path):
    df = frame(rows(tmp_path, "h", ("plov", 9000.0)), rows(tmp_path, "ok", ("plov", 320.0)))
    before = df.copy()
    assert list(ds.clean_fpb(df).grams) == [320.0]
    pd.testing.assert_frame_equal(df, before)


def test_dish_totals_uses_total_mass_and_heaviest_class(tmp_path: Path):
    out = ds.dish_totals(
        frame(
            rows(tmp_path, "d", ("soy sauce", 50.0), ("white rice", 150.0)),
            rows(tmp_path, "e", ("apple", 80.0), split="test"),
        )
    )
    assert list(out.columns) == ["image", "image_id", "split", "class_name", "grams", "class_share"]
    assert out.set_index("image_id").loc["d", ["class_name", "grams", "class_share"]].tolist() == [
        "white rice",
        200.0,
        0.75,
    ]
    assert len(out) == 2


@pytest.mark.skipif(not FPB_ROOT.exists(), reason="FPB indirilmemiş (data/raw/fpb)")
def test_real_fpb_is_clean():
    out = ds.clean_fpb(load_fpb(split="val"))
    assert len(out) > 1_000
    assert out.grams.between(0, ds.MAX_GRAMS, inclusive="right").all()
    assert not out.duplicated(["image", "class_name"]).any()


def test_clean_keeps_different_photos_with_same_name_and_labels(tmp_path: Path):
    out = ds.clean_fpb(
        frame(
            rows(tmp_path, "b.rf.aa", ("plov", 100.0), shade=10), rows(tmp_path, "b.rf.bb", ("plov", 100.0), shade=240)
        )
    )
    assert sorted(out.image_id) == ["b.rf.aa", "b.rf.bb"]


def test_clean_gives_one_dish_id_per_image(tmp_path: Path):
    # aynı tabak iki açıdan: tek kimlik; bileşenler asla ayrı gruplara düşmez
    out = ds.clean_fpb(
        frame(
            rows(tmp_path, "front", ("salad", 100.0), ("plov", 300.0), shade=10),
            rows(tmp_path, "top", ("plov", 300.0), ("salad", 100.0), shade=240),
        )
    )
    assert len(out) == 4
    assert set(out.dish_id) == {"fpb:plov:300|salad:100"}


def test_dish_totals_keeps_same_image_id_apart_across_splits(tmp_path: Path):
    out = ds.dish_totals(
        frame(rows(tmp_path, "a", ("plov", 100.0)), rows(tmp_path, "a", ("plov", 200.0), split="test"))
    )
    assert sorted(zip(out.split, out.grams, strict=True)) == [("test", 200.0), ("train", 100.0)]
