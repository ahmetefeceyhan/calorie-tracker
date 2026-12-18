"""M6 — 25 yemeğin 100 g besin tablosunu tariflerden üretir.

100 g değeri = tarifteki malzemelerin toplam besini / pişmiş ağırlık × 100.
Girdi: ml/configs/recipes.yaml + USDA FoodData Central SR Legacy zip'i (data/raw/usda/sr_legacy.zip,
https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip).
Çıktı: app/assets/nutrition/turkishfoods25.csv
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
RECIPES_PATH = ROOT / "ml" / "configs" / "recipes.yaml"
USDA_ZIP = ROOT / "data" / "raw" / "usda" / "sr_legacy.zip"
CSV_PATH = ROOT / "app" / "assets" / "nutrition" / "turkishfoods25.csv"

# USDA nutrient_id → sütun. Lif yoksa 0 sayılır (et, yağ, şeker); diğerleri zorunlu.
NUTRIENT_IDS = {1008: "kcal", 1003: "protein_g", 1005: "carb_g", 1004: "fat_g", 1079: "fiber_g"}
REQUIRED = ("kcal", "protein_g", "carb_g", "fat_g")
VALUE_COLUMNS = {"kcal": "kcal_100g", "protein_g": "protein_g", "carb_g": "carb_g", "fat_g": "fat_g"}
VALUE_COLUMNS["fiber_g"] = "fiber_g"
COLUMNS = ["class_id", "name", *VALUE_COLUMNS.values(), "source", "recipe_assumption"]

Nutrients = dict[int, tuple[str, dict[str, float]]]


def load_recipes(path: Path = RECIPES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["recipes"]


def _read_member(archive: zipfile.ZipFile, filename: str, **kwargs) -> pd.DataFrame:
    member = next(n for n in archive.namelist() if n.endswith(f"/{filename}"))
    return pd.read_csv(io.BytesIO(archive.read(member)), **kwargs)


def load_usda(path: Path = USDA_ZIP) -> Nutrients:
    """fdc_id → (USDA açıklaması, 100 g besin değerleri)."""
    with zipfile.ZipFile(path) as archive:
        food = _read_member(archive, "food.csv", usecols=["fdc_id", "description"])
        values = _read_member(archive, "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    values = values[values.nutrient_id.isin(NUTRIENT_IDS)]
    out: Nutrients = {int(r.fdc_id): (r.description, {}) for r in food.itertuples()}
    for r in values.itertuples():
        out[int(r.fdc_id)][1][NUTRIENT_IDS[r.nutrient_id]] = float(r.amount)
    return out


def per_100g(recipe: dict, nutrients: Nutrients) -> dict[str, float]:
    name = recipe["name"]
    if "," in recipe["assumption"] or '"' in recipe["assumption"]:
        raise ValueError(f"{name}: assumption virgül/tırnak içeremez")
    if not recipe["ingredients"] or recipe["cooked_g"] <= 0:
        raise ValueError(f"{name}: malzeme ve pozitif cooked_g gerekli")
    totals = dict.fromkeys(VALUE_COLUMNS, 0.0)
    for item in recipe["ingredients"]:
        fdc_id, grams = item["fdc_id"], item["g"]
        if fdc_id not in nutrients:
            raise ValueError(f"{name}: USDA'da {fdc_id} yok")
        description, values = nutrients[fdc_id]
        if description != item["food"]:
            raise ValueError(f"{name}: {fdc_id} USDA'da '{description}', tarifte '{item['food']}'")
        if grams <= 0:
            raise ValueError(f"{name}: {item['food']} gramı pozitif olmalı")
        missing = [k for k in REQUIRED if k not in values]
        if missing:
            raise ValueError(f"{name}: {fdc_id} için eksik besin: {missing}")
        totals = {k: total + values.get(k, 0.0) * grams / 100 for k, total in totals.items()}
    return {k: total / recipe["cooked_g"] * 100 for k, total in totals.items()}


def source_text(recipe: dict) -> str:
    return "USDA FDC SR Legacy " + ";".join(str(i["fdc_id"]) for i in recipe["ingredients"])


def render(recipes: list[dict], nutrients: Nutrients) -> str:
    lines = [",".join(COLUMNS)]
    for class_id, recipe in enumerate(recipes):
        values = per_100g(recipe, nutrients)
        numbers = [f"{values[k]:.1f}" for k in VALUE_COLUMNS]
        lines.append(",".join([str(class_id), recipe["name"], *numbers, source_text(recipe), recipe["assumption"]]))
    return "\n".join(lines) + "\n"


def main() -> None:
    text = render(load_recipes(), load_usda())
    CSV_PATH.write_bytes(text.encode("utf-8"))
    print(text)


if __name__ == "__main__":
    main()
