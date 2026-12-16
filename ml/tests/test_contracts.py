import json

import pytest

from kalori.contracts import CONTRACTS_DIR, tools, validate


@pytest.mark.parametrize("p", sorted(CONTRACTS_DIR.glob("*.json")))
def test_json_parses(p):
    json.loads(p.read_text(encoding="utf-8"))


def test_tool_names_fixed():
    names = {t["name"] for t in tools()}
    assert names == {
        "classify_image",
        "measure_geometry",
        "estimate_grams",
        "show_topk",
        "ask_user",
        "lookup_nutrition",
        "log_meal",
        "update_personal_model",
    }


def test_classifier_output_example():
    validate(
        "classifier_output",
        {
            "schema_version": 1,
            "model_id": "mock",
            "temperature": 1.3,
            "topk": [{"class_id": 3, "prob": 0.7}, {"class_id": 8, "prob": 0.2}],
            "embedding": [0.0] * 768,
        },
    )
