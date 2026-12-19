from pathlib import Path

import pytest

from kalori.data import COLUMNS
from kalori.data.nutrition5k import DEFAULT_ROOT, MAX_GRAMS, load_nutrition5k


def write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def ingredient(number: int, name: str, grams: float) -> str:
    return f"ingr_{number:010d},{name},{grams},1,1,1,1"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    rice = ingredient(26, "white rice", 150)
    write(
        tmp_path / "metadata/dish_metadata_cafe1.csv",
        f"dish_1,300,200,1,1,1,{rice},{ingredient(508, 'soy sauce', 50)},{ingredient(9, 'salt', 0)}\n"
        f"dish_2,0,0,0,0,0\n"  # ağırlıksız
        f"dish_3,9,9999,0,0,0,{ingredient(26, 'white rice', 9999)}\n"  # aykırı toplam
        f"dish_5,9,133,0,0,0,{ingredient(26, 'lemon', 7974)}\n"  # malzeme tabaktan ağır
        f"dish_6,9,1,0,0,0,{ingredient(3, 'plate only', 1)}\n"  # boş tabak
        f"dish_7,9,90,0,0,0,{rice}\n",  # split listesinde yok
    )
    write(tmp_path / "metadata/dish_metadata_cafe2.csv", f"dish_4,0,80,0,0,0,{ingredient(26, 'white rice', 80)}\n")
    write(tmp_path / "dish_ids/splits/rgb_train_ids.txt", "dish_1\ndish_2\ndish_3\ndish_5\ndish_6\n")
    write(tmp_path / "dish_ids/splits/rgb_test_ids.txt", "dish_4\n")
    return tmp_path


def test_common_format_one_row_per_ingredient(root: Path):
    df = load_nutrition5k(root, "train")
    assert list(df.columns) == COLUMNS
    assert list(df.image_id) == ["dish_1", "dish_1"]  # bozuk ve boş tabaklar, 0 gramlık malzeme yok
    assert list(zip(df.class_id, df.class_name, df.grams, strict=True)) == [
        (26, "white rice", 150.0),
        (508, "soy sauce", 50.0),
    ]
    assert Path(df.image.iloc[0]) == root / "imagery/realsense_overhead/dish_1/rgb.png"
    assert set(df.split) == {"train"}
    assert df[["cx", "cy", "w", "h"]].isna().all().all()
    assert df.cx.dtype == "float64"


def test_split_selects_official_list(root: Path):
    assert list(load_nutrition5k(root, "test").image_id) == ["dish_4"]


def test_unknown_split_is_an_error(root: Path):
    with pytest.raises(ValueError):
        load_nutrition5k(root, "val")


def test_missing_data_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_nutrition5k(tmp_path)


@pytest.mark.skipif(not DEFAULT_ROOT.exists(), reason="Nutrition5k indirilmemiş (data/raw/nutrition5k)")
def test_real_data_has_sane_rows():
    df = load_nutrition5k()
    assert df.image_id.nunique() > 3_000
    assert "plate only" not in set(df.class_name)
    assert df.grams.between(0, MAX_GRAMS, inclusive="right").all()
    assert "dish_1551389588" not in set(df.image_id)  # 133 g tabakta 7974 g limon


@pytest.mark.parametrize(("total", "kept"), [(200, True), (209, True), (168, False), (238, False), (100, False)])
def test_skips_dish_whose_ingredients_disagree_with_total(root: Path, total: int, kept: bool):
    meal = f"{ingredient(26, 'white rice', 100)},{ingredient(9, 'egg', 100)}"
    write(root / "metadata/dish_metadata_cafe2.csv", f"dish_4,0,{total},0,0,0,{meal}\n")
    assert (not load_nutrition5k(root, "test").empty) == kept
