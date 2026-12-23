import numpy as np

from kalori.m3_personal.features import FEATURE_NAMES, PCA_DIM, build_x

PCA = {"mean": np.zeros(4).tolist(), "components": np.eye(PCA_DIM, 4).tolist()}
EMB = np.array([1.0, 2.0, 3.0, 4.0])
FOUND = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}
VOLUME = {"log_volume_ratio": -4.0, "depth_log_area_ratio": -1.5}


def test_x_has_the_three_volume_features_at_the_end():
    assert len(FEATURE_NAMES) == 14
    assert FEATURE_NAMES[-3:] == ["volume_found", "log_volume", "depth_log_area"]
    assert len(build_x(FOUND, EMB, PCA, 0.0)) == 14


def test_volume_features_are_centered_with_their_refs_and_flagged():
    x = build_x({**FOUND, **VOLUME}, EMB, PCA, 0.0, volume_refs=(-3.0, -1.0))
    assert x[-3:].tolist() == [1.0, -1.0, -0.5]


def test_missing_volume_is_zero_with_flag_off():
    for geometry in (FOUND, {**FOUND, "log_volume_ratio": None, "depth_log_area_ratio": None}):
        assert build_x(geometry, EMB, PCA, 0.0, volume_refs=(-3.0, -1.0))[-3:].tolist() == [0.0, 0.0, 0.0]


def test_a_single_missing_volume_field_turns_the_flag_off():
    geometry = {**FOUND, "log_volume_ratio": -4.0, "depth_log_area_ratio": None}
    assert build_x(geometry, EMB, PCA, 0.0)[-3:].tolist() == [0.0, 0.0, 0.0]


def test_volume_is_ignored_when_the_plate_is_not_found():
    geometry = {"plate_found": False, **VOLUME}
    assert build_x(geometry, EMB, PCA, 0.0)[-3:].tolist() == [0.0, 0.0, 0.0]


def test_the_first_eleven_features_keep_their_positions():
    x = build_x({**FOUND, **VOLUME}, EMB, PCA, 0.0)
    assert x[0] == 1.0 and x[2] == 0.0
    np.testing.assert_allclose(x[3:7], EMB)


def test_a_non_finite_volume_value_turns_the_flag_off():
    for bad in (float("nan"), float("inf")):
        geometry = {**FOUND, "log_volume_ratio": bad, "depth_log_area_ratio": -1.0}
        assert build_x(geometry, EMB, PCA, 0.0)[-3:].tolist() == [0.0, 0.0, 0.0]


def test_a_found_plate_without_an_area_ratio_counts_as_not_found():
    geometry = {**FOUND, "log_area_ratio": None, **VOLUME}
    x = build_x(geometry, EMB, PCA, 0.0)
    assert x[:3].tolist() == [0.0, 0.0, 0.0] and x[-3:].tolist() == [0.0, 0.0, 0.0]


def test_a_non_finite_area_or_a_bad_diameter_counts_as_plate_not_found():
    for bad in ({"log_area_ratio": float("nan")}, {"log_area_ratio": float("inf")}, {"plate_diameter_cm": 0.0}):
        x = build_x({**FOUND, **VOLUME, **bad}, EMB, PCA, 0.0)
        assert np.isfinite(x).all() and x[:3].tolist() == [0.0, 0.0, 0.0] and x[-3:].tolist() == [0.0, 0.0, 0.0]


def test_knn_area_uses_the_same_plate_rule_as_build_x():
    from kalori.m3_personal.model import knn_area

    base = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}
    assert knn_area(base) == -1.0
    for broken in ({"plate_diameter_cm": 0.0}, {"plate_diameter_cm": float("nan")}, {"plate_diameter_cm": None}):
        assert knn_area({**base, **broken}) is None  # build_x de tabak yok sayar
