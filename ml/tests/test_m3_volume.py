import pandas as pd
import pytest

from kalori.m2_geometry import eval_volume
from kalori.m3_personal import volume


def _frame():
    return pd.DataFrame(
        {"image": ["a.jpg", "a.jpg", "b.jpg", "c.jpg"], "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2},
        index=[10, 11, 12, 13],
    )


def test_only_rows_with_a_plate_are_sent_to_the_m2_code(monkeypatch, tmp_path):
    seen = []

    def fake(path, comps, model, cache=None):
        seen.append((path, [row for row, _ in comps]))
        return [{"row": row, "dm_vol": -4.0, "dm_area3d": -1.0} for row, _ in comps]

    monkeypatch.setattr(volume, "process", fake)
    out = volume.volume_features(_frame(), {10, 12}, model=object(), cache=tmp_path)
    assert seen == [("a.jpg", [10]), ("b.jpg", [12])]
    assert out == {
        10: {"log_volume_ratio": -4.0, "depth_log_area_ratio": -1.0},
        12: {"log_volume_ratio": -4.0, "depth_log_area_ratio": -1.0},
    }


def test_rows_without_both_depth_features_are_left_out(monkeypatch, tmp_path):
    rows = [
        {"row": 10, "dm_vol": -4.0},  # derinlik hesaplanamadı
        {"row": 11, "dm_vol": float("nan"), "dm_area3d": -1.0},
    ]
    monkeypatch.setattr(volume, "process", lambda *a, **k: rows)
    assert volume.volume_features(_frame(), {10, 11}, model=object(), cache=tmp_path) == {}


def test_a_non_finite_depth_value_counts_as_missing(monkeypatch, tmp_path):
    rows = [{"row": 10, "dm_vol": float("inf"), "dm_area3d": -1.0}]
    monkeypatch.setattr(volume, "process", lambda *a, **k: rows)
    assert volume.volume_features(_frame(), {10}, model=object(), cache=tmp_path) == {}


def test_one_broken_image_is_skipped_not_fatal(monkeypatch, tmp_path):
    def fake(path, comps, model, cache=None):
        if path == "a.jpg":
            raise RuntimeError("bozuk görüntü")
        return [{"row": row, "dm_vol": -4.0, "dm_area3d": -1.0} for row, _ in comps]

    monkeypatch.setattr(volume, "process", fake)
    assert set(volume.volume_features(_frame(), {10, 12}, model=object(), cache=tmp_path)) == {12}


def test_a_stale_cache_that_lacks_requested_rows_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(volume, "process", lambda *a, **k: [{"row": 10, "dm_vol": -4.0, "dm_area3d": -1.0}])
    with pytest.raises(ValueError, match="önbellek"):
        volume.volume_features(_frame(), {10, 11}, model=object(), cache=tmp_path)


def test_the_cache_directory_changes_when_the_m2_code_changes(tmp_path):
    code = tmp_path / "m2.py"
    code.write_text("a = 1\n", encoding="utf-8")
    before = volume.cache_dir(tmp_path, (code,))
    code.write_text("a = 2\n", encoding="utf-8")
    assert volume.cache_dir(tmp_path, (code,)) != before


def test_the_m2_name_mapping_still_matches_our_field_names():
    # eval_volume'un anahtar adları kayarsa (ör. _MAP değişirse) eğitim özellikleri sessizce boşalmasın
    assert eval_volume._name("dm_log_vol_rel") == "dm_vol"
    assert eval_volume._name("dm_log_area_rel") == "dm_area3d"
    assert set(volume.FIELDS) == {"dm_vol", "dm_area3d"}
