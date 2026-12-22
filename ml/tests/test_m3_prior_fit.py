import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kalori.m3_personal import prior_fit as pf
from kalori.m3_personal.class_map import ClassSource, load_class_map
from kalori.m3_personal.datasets import HOLDOUT_SHARE
from kalori.m3_personal.features import FEATURE_NAMES, build_x, log_area_cm2
from kalori.m3_personal.prior_data import (
    CACHE_INPUTS,
    IMAGES_PER_PORTION_MAPPED,
    IMAGES_PER_PORTION_OTHER,
    cache_path,
    select_portions,
)

ASSETS = Path(__file__).resolve().parents[2] / "app" / "assets" / "models"
PCA = {"mean": [0.0] * 10, "components": np.eye(8, 10).tolist()}


def geometry(**over) -> dict:
    return {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0} | over


def test_log_area_is_in_square_centimetres():
    assert log_area_cm2(0.0, 20.0) == pytest.approx(np.log(np.pi * 10**2))


def test_x_has_the_documented_layout():
    embedding = np.arange(10.0)
    x = build_x(geometry(container="bowl"), embedding, PCA, log_area_ref=5.0)
    assert len(x) == len(FEATURE_NAMES) == 14
    assert x[:3] == pytest.approx([1.0, log_area_cm2(-1.0, 26.0) - 5.0, 1.0])
    assert x[3:11] == pytest.approx(embedding[:8])
    assert x[11:].tolist() == [0.0, 0.0, 0.0]  # hacim alanı yok → bayrak 0


def test_x_without_plate_has_zero_geometry():
    x = build_x(geometry(plate_found=False, container="none", log_area_ratio=None), np.ones(10), PCA, log_area_ref=5.0)
    assert x[:3].tolist() == [0.0, 0.0, 0.0]


def test_pca_components_are_orthonormal_and_ordered():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(300, 12)) * np.linspace(5, 0.1, 12)
    pca = pf.fit_pca(data, 3)
    components = np.array(pca["components"])
    assert components @ components.T == pytest.approx(np.eye(3), abs=1e-6)
    projected = (data - pca["mean"]) @ components.T
    assert np.all(np.diff(projected.var(axis=0)) < 0)


def test_pooled_beta_ignores_differences_between_classes():
    rng = np.random.default_rng(1)
    classes = np.repeat(["a", "b"], 200)
    x = rng.normal(size=(400, 2))
    offset = np.where(classes == "a", 4.0, 6.0)
    y = offset + x @ [0.5, -0.2] + rng.normal(scale=0.01, size=400)
    beta = pf.pooled_beta(x, y, classes, ridge=1e-6)
    assert beta == pytest.approx([0.5, -0.2], abs=0.01)


def fit_rows(name: str, grams: list[float], copies: int = 4) -> list[pf.Sample]:
    x = np.zeros(len(FEATURE_NAMES))
    x[0] = 1.0
    return [pf.Sample(name, g, x) for g in grams for _ in range(copies)]


PORTIONS = {
    "lokum": pf.PortionGuess(40.0, "assumption", "2-3 parça"),
    "borek": pf.PortionGuess(150.0, "assumption", "x"),
}


def test_matched_class_uses_data_and_unmatched_uses_portion():
    samples = fit_rows("borek", [200, 250, 300]) + fit_rows("bagels", [95, 100])
    table = {
        "borek": ClassSource(("borek",), (), "exact"),
        "simit": ClassSource((), ("bagels",), "approx"),
        "lokum": ClassSource((), (), "none"),
    }
    beta = np.zeros(len(FEATURE_NAMES))
    beta[0] = 0.3
    priors = {p["name"]: p for p in pf.class_priors(table, samples, PORTIONS, beta)}
    assert np.exp(priors["borek"]["mu"] + 0.3) == pytest.approx(np.cbrt(200 * 250 * 300))
    assert np.exp(priors["lokum"]["mu"] + 0.3) == pytest.approx(40.0)
    assert priors["lokum"]["typical_g"] == pytest.approx(40.0)
    assert [priors[n]["origin"] for n in table] == ["fpb", "n5k", "portion"]
    matched = [priors["borek"]["var"], priors["simit"]["var"]]
    assert priors["lokum"]["var"] == pytest.approx(max(pf.UNMATCHED_WIDENING * np.median(matched), max(matched)))


def test_foreign_small_sample_class_is_not_narrower_than_typical_fpb_class():
    samples = fit_rows("borek", [100, 200, 400]) + fit_rows("bagels", [99, 100, 101])
    table = {"borek": ClassSource(("borek",), (), "exact"), "simit": ClassSource((), ("bagels",), "approx")}
    priors = pf.class_priors(table, samples, PORTIONS, np.zeros(len(FEATURE_NAMES)))
    assert priors[1]["var"] >= priors[0]["var"]


def test_only_validated_features_get_a_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = x @ np.ones(len(FEATURE_NAMES))
    classes = np.repeat(["a", "b"], 100)
    assert pf.fit_beta(x, y, classes, active=()).tolist() == [0.0] * len(FEATURE_NAMES)
    beta = pf.fit_beta(x, y, classes, active=("log_area",))
    assert np.flatnonzero(beta).tolist() == [FEATURE_NAMES.index("log_area")]


def test_fewer_portions_means_wider_prior():
    table = {"borek": ClassSource(("borek",), (), "exact")}
    beta = np.zeros(len(FEATURE_NAMES))
    few = pf.class_priors(table, fit_rows("borek", [200, 200]), PORTIONS, beta)[0]
    rows = fit_rows("borek", [200] * 9 + [201, 199, 202, 198, 203, 197])
    many = pf.class_priors(table, rows, PORTIONS, beta)[0]
    assert few["n_portions"] == 1 and many["n_portions"] == 7
    assert few["var"] > many["var"]


def test_matched_class_without_samples_is_an_error():
    table = {"borek": ClassSource(("borek",), (), "exact")}
    with pytest.raises(ValueError, match="borek"):
        pf.class_priors(table, [], PORTIONS, np.zeros(len(FEATURE_NAMES)))


def test_every_unmatched_class_has_a_portion_with_basis():
    portions = pf.load_portions()
    unmatched = [name for name, source in load_class_map().items() if source.match == "none"]
    assert set(portions) == set(unmatched)
    assert all(p.grams > 0 and p.basis in ("source", "assumption") and p.note for p in portions.values())


@pytest.mark.parametrize("entry", ["{grams: 0, basis: source, note: a}", "{grams: 10, basis: guess, note: a}"])
def test_bad_portion_is_an_error(tmp_path: Path, entry: str):
    path = tmp_path / "p.yaml"
    path.write_text(f"lokum: {entry}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        pf.load_portions(path)


def asset(name: str) -> dict:
    return json.loads((ASSETS / name).read_text(encoding="utf-8"))


def test_priors_asset_matches_contract():
    priors = asset("m3_priors.json")
    classes = priors["classes"]
    assert [c["name"] for c in classes] == list(load_class_map())
    assert [c["class_id"] for c in classes] == list(range(25))
    assert all(len(c["beta"]) == len(priors["feature_names"]) == 14 for c in classes)
    matched = [c["var"] for c in classes if c["origin"] != "portion"]
    unmatched = [c["var"] for c in classes if c["origin"] == "portion"]
    assert min(unmatched) >= np.median(matched) * 1.49
    assert min(unmatched) >= max(matched)
    assert all(20 < c["typical_g"] < 600 for c in classes)
    portions = pf.load_portions()
    for c in classes:
        if c["origin"] == "portion":
            assert c["typical_g"] == pytest.approx(portions[c["name"]].grams, abs=0.1)
    assert priors["pca_version"] == asset("m3_pca.json")["version"]
    # depodaki asset, simülatör havuzuna ayrılan tabaklar görülmeden fit edilmiş olmalı
    assert priors["dish_holdout_share"] == HOLDOUT_SHARE
    assert np.isfinite([priors["log_area_ref"], priors["log_volume_ref"], priors["depth_log_area_ref"]]).all()
    # yalnızca bilerek açılan özelliklerin eğimi olabilir
    for c in classes:
        used = {name for name, value in zip(priors["feature_names"], c["beta"], strict=True) if value}
        assert used <= set(priors["active_features"])
    assert "CC BY-NC 4.0" in priors["attribution"] and "CC BY 4.0" in priors["attribution"]


def test_pca_asset_is_usable():
    pca = asset("m3_pca.json")
    assert np.array(pca["components"]).shape == (8, 768) and len(pca["mean"]) == 768
    assert "CC BY-NC 4.0" in pca["attribution"]
    assert pca["embedding_model"] == asset("m1_meta.json")["model_id"]


def test_select_portions_limits_views_per_portion():
    df = pd.DataFrame(
        {"image": [f"{i:03d}" for i in range(60)], "class_name": ["rice"] * 30 + ["tea"] * 30, "grams": 100.0}
    )
    picked = select_portions(df, mapped={"rice"})
    counts = picked.class_name.value_counts()
    assert (counts["rice"], counts["tea"]) == (IMAGES_PER_PORTION_MAPPED, IMAGES_PER_PORTION_OTHER)


def test_cache_key_follows_inputs(tmp_path: Path):
    model, code = tmp_path / "m.tflite", tmp_path / "features.py"
    model.write_bytes(b"a")
    code.write_text("x = 1", encoding="utf-8")
    first = cache_path(tmp_path, (model, code))
    assert first == cache_path(tmp_path, (model, code))
    code.write_text("x = 2", encoding="utf-8")
    assert cache_path(tmp_path, (model, code)) != first


def test_cache_watches_the_geometry_code():
    watched = {path.relative_to(path.parents[1]).as_posix() for path in CACHE_INPUTS}
    assert {"m2_geometry/features.py", "m2_geometry/eval_fpb.py", "data/nutrition5k.py"} <= watched
    assert "m3_personal/prior_data.py" in watched  # #35 sonrası çap burada değişecek


def test_priors_are_centred_on_the_typical_photo_of_the_target_class():
    table = {"borek": ClassSource(("borek",), (), "exact"), "lokum": ClassSource((), (), "none")}
    beta = np.zeros(len(FEATURE_NAMES))
    beta[0], beta[3] = 0.3, 2.0
    typical = np.zeros(len(FEATURE_NAMES))
    typical[0], typical[3] = 1.0, 0.4
    priors = pf.class_priors(table, fit_rows("borek", [200, 250, 300]), PORTIONS, beta, {"borek": typical})
    assert np.exp(priors[0]["mu"] + beta @ typical) == pytest.approx(priors[0]["typical_g"])
    assert np.exp(priors[1]["mu"] + beta[0]) == pytest.approx(40.0)


def test_cross_validation_rewards_an_informative_feature():
    rng = np.random.default_rng(3)
    x = np.zeros((300, len(FEATURE_NAMES)))
    x[:, 1] = rng.normal(size=300)
    y = 5 + x[:, 1] + rng.normal(scale=0.05, size=300)
    classes = np.repeat(["a", "b", "c"], 100)
    groups = np.array([f"{c}:{i % 20}" for i, c in enumerate(classes)])
    assert pf.cv_rmse(x, y, classes, groups, ("log_area",)) < 0.2 < pf.cv_rmse(x, y, classes, groups, ())


def test_feature_sets_are_selectable_from_the_command_line():
    assert pf.FEATURE_SETS["none"] == ()
    assert pf.FEATURE_SETS["geometry"] == tuple(FEATURE_NAMES[:3])
    assert pf.FEATURE_SETS["all"] == tuple(FEATURE_NAMES)
    assert pf.parse_args(["--features", "geometry"]).features == "geometry"


def test_volume_refs_average_only_rows_with_both_finite_fields():
    rows = [
        {"plate_found": True, "log_volume_ratio": -4.0, "depth_log_area_ratio": -1.0},
        {"plate_found": True, "log_volume_ratio": -2.0, "depth_log_area_ratio": -3.0},
        {"plate_found": True, "log_volume_ratio": -9.0, "depth_log_area_ratio": None},
        {"plate_found": True, "log_volume_ratio": float("nan"), "depth_log_area_ratio": -9.0},
        {"plate_found": False, "log_volume_ratio": -9.0, "depth_log_area_ratio": -9.0},
    ]
    assert pf._volume_refs(rows) == pytest.approx((-3.0, -2.0))


def test_volume_refs_without_any_volume_row_is_an_error():
    with pytest.raises(ValueError, match="hacmi olan"):
        pf._volume_refs([{"plate_found": True, "log_volume_ratio": None, "depth_log_area_ratio": None}])


def test_typical_photo_vector_has_zero_volume_terms_and_pca_in_the_middle():
    emb = np.arange(10.0)
    data = SimpleNamespace(pca_embeddings=np.array([emb]), tf25_labels=np.array(["a"]))
    typical = pf._typical_photos(data, {"a": None}, PCA, 5.0)["a"]
    assert typical[:3].tolist() == [1.0, 0.0, 0.0] and typical[11:].tolist() == [0.0, 0.0, 0.0]
    assert typical[3:11] == pytest.approx(emb[:8])


def test_asset_writer_uses_lf_line_endings(tmp_path):
    # Windows'ta Path.write_text "\n"i CRLF yapar; repo .gitattributes ile LF ister (sahte "değişti" farkı çıkmasın)
    from kalori.m3_personal.prior_fit import _write

    _write(tmp_path / "a.json", {"x": 1})
    assert b"\r" not in (tmp_path / "a.json").read_bytes()
