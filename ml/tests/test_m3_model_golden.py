import json

import numpy as np

from kalori.m3_personal import make_model_golden as mg


def test_the_committed_golden_matches_the_python_model():
    golden = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))
    for got, want in zip(mg.replay(golden), golden["expected"], strict=True):
        np.testing.assert_allclose(got["x"], want["x"], atol=1e-12)
        if "posterior" in want:
            for key, value in want["posterior"].items():
                if value is None:
                    assert got["posterior"][key] is None, key
                else:
                    assert abs(got["posterior"][key] - value) < 1e-9, key


def test_the_golden_scenario_is_still_the_one_that_generated_the_file():
    golden = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))
    fresh = mg.scenario()
    assert golden["steps"] == fresh["steps"] and golden["priors"] == fresh["priors"] and golden["pca"] == fresh["pca"]


def test_the_golden_exercises_volume_bowl_and_missing_plate():
    steps = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))["steps"]
    geometries = [s["geometry"] for s in steps]
    assert any(g["container"] == "bowl" for g in geometries)
    assert any(not g["plate_found"] for g in geometries)
    assert any("log_volume_ratio" in g for g in geometries)
    assert {s["label_type"] for s in steps if s["op"] == "update"} == {"slider_moved", "weighed", "slider_untouched"}


def test_the_golden_exercises_knn_with_and_without_neighbours_and_a_capped_area_shift():
    golden = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))
    knn = [e["posterior"]["knn_mean_g"] for e in golden["expected"] if "posterior" in e]
    assert any(v is None for v in knn) and sum(v is not None for v in knn) >= 4
    assert any(s["geometry"].get("log_area_ratio") == -9.0 for s in golden["steps"])  # MAX_AREA_SHIFT yolu


def test_the_golden_covers_the_three_record_threshold():
    golden = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))
    remembered: dict[int, int] = {}
    below, at_or_above = 0, 0
    for step, expected in zip(golden["steps"], golden["expected"], strict=True):
        c = step["class_id"]
        if step["op"] == "update":
            remembered[c] = remembered.get(c, 0) + (step["label_type"] != "slider_untouched")
        elif 1 <= remembered.get(c, 0) < 3:
            below += 1
            assert expected["posterior"]["knn_mean_g"] is None  # eşik altı: yalnız Bayes
        elif remembered.get(c, 0) >= 3 and expected["posterior"]["knn_mean_g"] is not None:
            at_or_above += 1
    assert below >= 1 and at_or_above >= 1
