import json

import numpy as np

from kalori.m3_personal import make_model_golden as mg


def test_the_committed_golden_matches_the_python_model():
    golden = json.loads(mg.GOLDEN.read_text(encoding="utf-8"))
    for got, want in zip(mg.replay(golden), golden["expected"], strict=True):
        np.testing.assert_allclose(got["x"], want["x"], atol=1e-12)
        if "posterior" in want:
            for key, value in want["posterior"].items():
                assert got["posterior"][key] == np.float64(value) or abs(got["posterior"][key] - value) < 1e-9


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
