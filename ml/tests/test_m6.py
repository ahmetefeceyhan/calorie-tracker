import csv

import pytest

from kalori.contracts import classes
from kalori.m6_nutrition import build_table as bt

NUTRIENTS = {1: ("Flour", {"kcal": 360.0, "protein_g": 10.0, "carb_g": 76.0, "fat_g": 1.0, "fiber_g": 3.0})}
FLOUR = {"fdc_id": 1, "food": "Flour", "g": 100}


def recipe(**over):
    return {"name": "x", "assumption": "test", "cooked_g": 200, "ingredients": [FLOUR], **over}


def test_per_100g_divides_by_cooked_weight():
    out = bt.per_100g(recipe(), NUTRIENTS)
    assert out["kcal"] == pytest.approx(180.0)
    assert out["carb_g"] == pytest.approx(38.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"ingredients": [{**FLOUR, "fdc_id": 2}]},  # bilinmeyen id
        {"ingredients": [{**FLOUR, "food": "Sugar"}]},  # id başka bir besin
        {"ingredients": [{**FLOUR, "g": 0}]},
        {"ingredients": []},
        {"cooked_g": 0},
        {"assumption": "virgül, CSV'yi bozar"},
    ],
)
def test_per_100g_rejects_bad_recipe(bad):
    with pytest.raises(ValueError):
        bt.per_100g(recipe(**bad), NUTRIENTS)


def test_recipes_follow_class_order():
    assert [r["name"] for r in bt.load_recipes()] == classes()


def test_committed_table_is_consistent():
    text = bt.CSV_PATH.read_text(encoding="utf-8")
    assert '"' not in text  # Dart tarafı alanları virgülden böler
    rows = list(csv.DictReader(text.splitlines()))
    assert list(rows[0]) == bt.COLUMNS
    assert [r["name"] for r in rows] == classes()
    assert [int(r["class_id"]) for r in rows] == list(range(len(classes())))
    for row, rec in zip(rows, bt.load_recipes(), strict=True):
        assert row["source"] == bt.source_text(rec)
        assert row["recipe_assumption"] == rec["assumption"]
        kcal, p, c, f = (float(row[k]) for k in ("kcal_100g", "protein_g", "carb_g", "fat_g"))
        assert 0 < kcal < 600
        assert p + c + f < 100
        assert kcal == pytest.approx(4 * p + 4 * c + 9 * f, rel=0.2), row["name"]


@pytest.mark.skipif(not bt.USDA_ZIP.exists(), reason="USDA verisi indirilmemiş (data/raw/usda)")
def test_committed_table_matches_recipes():
    assert bt.CSV_PATH.read_text(encoding="utf-8") == bt.render(bt.load_recipes(), bt.load_usda())
