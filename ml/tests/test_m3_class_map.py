import csv
import json
from pathlib import Path

import pytest

from kalori.data.fpb import class_names
from kalori.data.nutrition5k import DEFAULT_ROOT
from kalori.m3_personal.class_map import ClassSource, load_class_map

TF25 = json.loads((Path(__file__).resolve().parents[2] / "contracts" / "classes.json").read_text(encoding="utf-8"))
INGREDIENTS = DEFAULT_ROOT / "metadata" / "ingredients_metadata.csv"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "map.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_covers_every_tf25_class_in_contract_order():
    assert list(load_class_map()) == TF25["classes"]


def test_fpb_names_exist():
    known = set(class_names())
    assert {name for source in load_class_map().values() for name in source.fpb} <= known


def test_known_matches_and_gaps():
    table = load_class_map()
    assert table["baklava"] == ClassSource(fpb=("pahlava",), n5k=(), match="exact")
    assert table["lokum"] == ClassSource(fpb=(), n5k=(), match="none")


def test_every_match_label_agrees_with_sources():
    for name, source in load_class_map().items():
        assert (source.match == "none") == (not source.fpb and not source.n5k), name


@pytest.mark.parametrize(
    "entry",
    [
        "{fpb: [rice], match: maybe}",
        "{fpb: [rice], match: none}",
        "{match: exact}",
        "{fbp: [rice], match: exact}",
        "{fpb: rice, match: exact}",
    ],
)
def test_rejects_bad_entry(tmp_path: Path, entry: str):
    with pytest.raises(ValueError):
        load_class_map(write(tmp_path, f"pirinc_pilavi: {entry}\n"))


@pytest.mark.skipif(not INGREDIENTS.is_file(), reason="Nutrition5k indirilmemiş (data/raw/nutrition5k)")
def test_n5k_names_exist():
    with INGREDIENTS.open(encoding="utf-8", newline="") as handle:
        known = {row["ingr"] for row in csv.DictReader(handle)}
    assert {name for source in load_class_map().values() for name in source.n5k} <= known


def test_garnish_sized_n5k_ingredients_are_not_mapped():
    table = load_class_map()
    assert table["taze_fasulye"].match == table["hamsi"].match == "none"


@pytest.mark.parametrize("text", ["lokum:\n", "lokum: [rice]\n", "", "- lokum\n"])
def test_rejects_non_mapping(tmp_path: Path, text: str):
    with pytest.raises(ValueError):
        load_class_map(write(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        "lokum: {match: none}\nlokum: {fpb: [rice], match: exact}\n",  # yinelenen sınıf
        "lokum: {fpb: [rice], fpb: [plov], match: exact}\n",  # yinelenen alan
    ],
)
def test_rejects_duplicate_key(tmp_path: Path, text: str):
    with pytest.raises(ValueError, match="yinelenen"):
        load_class_map(write(tmp_path, text))
