import numpy as np
import pandas as pd
import pytest

from kalori.m3_personal.class_map import ClassSource
from kalori.m3_personal.prior_data import fit_frame
from kalori.sim.pool import labelled_fpb, pool_frame, pool_from_rows
from kalori.sim.users import Portion, VirtualUser, make_users, meal_stream

GEOMETRY = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}


def pool(class_ids=(0, 1, 2), grams=(100.0, 150.0, 220.0, 330.0)) -> list[Portion]:
    return [Portion(c, g, GEOMETRY, np.ones(4)) for c in class_ids for g in grams]


def test_weighed_label_is_the_truth_and_untouched_is_what_was_shown():
    weigher = VirtualUser(p_weigh=1.0, p_untouched=0.0)
    lazy = VirtualUser(p_weigh=0.0, p_untouched=1.0)
    assert weigher.label(shown_g=100, true_g=250) == (250, "weighed")
    assert lazy.label(shown_g=100, true_g=250) == (100, "slider_untouched")


@pytest.mark.parametrize(("alpha", "expected"), [(0.0, 400.0), (0.5, 200.0), (1.0, 100.0)])
def test_anchoring_pulls_the_label_towards_the_shown_value(alpha: float, expected: float):
    user = VirtualUser(anchoring=alpha, noise_std=0.0, p_weigh=0.0, p_untouched=0.0)
    grams, kind = user.label(shown_g=100, true_g=400)
    assert kind == "slider_moved" and grams == pytest.approx(expected)


@pytest.mark.parametrize("field", ["anchoring", "p_weigh", "p_untouched"])
def test_probabilities_outside_range_are_rejected(field: str):
    with pytest.raises(ValueError):
        VirtualUser(**{field: 1.5})


def test_users_are_reproducible_and_differ_from_each_other():
    first, again = (make_users(3, [0, 1, 2], seed=7) for _ in range(2))
    assert [u.portion_bias for u in first] == [u.portion_bias for u in again]
    assert len({u.portion_bias for u in first}) == 3
    assert all(set(u.favourites) <= {0, 1, 2} and u.favourites for u in first)


def test_meals_come_from_the_pool_and_follow_the_users_habit():
    big = VirtualUser(portion_bias=0.5, favourites=(1,), seed=1)
    small = VirtualUser(portion_bias=-0.5, favourites=(1,), seed=1)
    big_meals, small_meals = meal_stream(big, pool(), 200), meal_stream(small, pool(), 200)
    assert {m.class_id for m in big_meals} == {1}
    assert {m.grams for m in big_meals} <= {100.0, 150.0, 220.0, 330.0}
    assert np.mean([m.grams for m in big_meals]) > 1.3 * np.mean([m.grams for m in small_meals])


def test_stream_is_reproducible():
    user = make_users(1, [0, 1, 2], seed=3)[0]
    assert [(m.class_id, m.grams) for m in meal_stream(user, pool(), 20)] == [
        (m.class_id, m.grams) for m in meal_stream(user, pool(), 20)
    ]


def test_favourite_without_food_in_the_pool_is_an_error():
    with pytest.raises(ValueError, match="9"):
        meal_stream(VirtualUser(favourites=(9,)), pool(), 1)


def test_pool_assigns_fpb_rows_to_turkish_class_ids():
    table = {
        "asure": ClassSource((), (), "none"),
        "biber_dolmasi": ClassSource(("golubcy",), (), "approx"),
        "yaprak_sarma": ClassSource(("golubcy",), (), "approx"),
    }
    rows = [("golubcy", 200.0, GEOMETRY, np.ones(4)), ("tea", 250.0, GEOMETRY, np.ones(4))]
    assert [(p.class_id, p.grams) for p in pool_from_rows(rows, table)] == [(1, 200.0), (2, 200.0)]


def test_an_image_is_not_repeated_until_its_portion_is_used_up():
    images = [Portion(0, g, GEOMETRY, np.full(4, i)) for i, g in enumerate((100.0, 100.0, 100.0, 300.0, 300.0))]
    meals = meal_stream(VirtualUser(favourites=(0,), seed=2), images, 60)
    for grams, ids in ((100.0, [0, 1, 2]), (300.0, [3, 4])):
        seen = [int(m.embedding[0]) for m in meals if m.grams == grams]
        assert len(seen) >= 2 * len(ids)
        assert all(sorted(seen[i : i + len(ids)]) == ids for i in range(0, len(seen) - len(ids) + 1, len(ids)))


def test_the_habit_does_not_fade_as_images_run_out():
    big = VirtualUser(portion_bias=0.6, favourites=(1,), seed=1)
    meals = meal_stream(big, pool(), 400)
    early, late = (np.mean([np.log(m.grams) for m in part]) for part in (meals[:100], meals[-100:]))
    assert late == pytest.approx(early, abs=0.08)


def test_labels_depend_on_the_meal_not_on_how_often_label_was_called():
    first, again = (VirtualUser(seed=5) for _ in range(2))
    again.label(100, 200, meal=0)  # başka bir yöntem araya girse de sonuç değişmemeli
    assert [first.label(100, 200, meal=i) for i in (3, 1, 2)] == [again.label(100, 200, meal=i) for i in (3, 1, 2)]
    assert len({first.label(100, 200, meal=i) for i in range(40)}) > 5


def test_a_bigger_plate_makes_the_food_look_smaller():
    big_plate = VirtualUser(favourites=(0,), plate_bias=0.2, seed=1)
    seen = meal_stream(big_plate, pool(), 1)[0]
    assert seen.geometry["log_area_ratio"] == pytest.approx(GEOMETRY["log_area_ratio"] - 0.4)
    assert seen.geometry["plate_diameter_cm"] == 26.0
    hidden = [Portion(0, 100.0, {"plate_found": False, "log_area_ratio": None}, np.ones(4))]
    assert meal_stream(big_plate, hidden, 1)[0].geometry["log_area_ratio"] is None


def test_zero_habit_scale_gives_a_control_group():
    control = make_users(5, [0, 1, 2], seed=7, habit_scale=0.0)
    assert all(u.portion_bias == 0 and not any(u.class_bias.values()) for u in control)
    assert [u.favourites for u in control] == [u.favourites for u in make_users(5, [0, 1, 2], seed=7)]


def fpb_row(image_id: str, dish_id: str, split: str = "train") -> dict:
    grams = float(dish_id.rsplit(":", 1)[1])
    return {
        "image": f"{image_id}.jpg",
        "image_id": image_id,
        "split": split,
        "class_name": "golubcy",
        "grams": grams,
        "dish_id": dish_id,
    }


def fpb_frame(n_dishes: int = 300) -> pd.DataFrame:
    """Temizlenmiş FPB biçimi: her tabağın iki açısı."""
    rows = [
        fpb_row(f"d{d}_small_01Jan_{view:02d}_Color", f"fpb:golubcy:{100 + d}")
        for d in range(n_dishes)
        for view in (1, 2)
    ]
    return pd.DataFrame(rows)


def test_pool_never_contains_a_dish_the_prior_was_fit_on():
    df = fpb_frame()
    fit, pool_rows = fit_frame(df, {"golubcy"}), pool_frame(df, {"golubcy"})
    assert not set(fit.dish_id) & set(pool_rows.dish_id)
    assert set(fit.dish_id) | set(pool_rows.dish_id) == set(df.dish_id)
    assert set(pool_rows.dish_id) == set(pool_frame(df.sample(frac=1, random_state=1), {"golubcy"}).dish_id)
    assert 0.2 < pool_rows.dish_id.nunique() / df.dish_id.nunique() < 0.4


@pytest.mark.parametrize(
    "stem", ["set_small_11Dec_{:02d}_ref_Color_png", "set_small_RGB_IMG_{}_JPG.rf.ab12"], ids=["dated", "undated"]
)
def test_a_plate_seen_by_the_prior_stays_out_even_when_a_view_has_another_dish_id(stem: str):
    # aynı çekim: bir açıda bir bileşen etiketsiz olduğu için kimlik değişiyor
    dishes = [f"fpb:golubcy:{g}" for g in range(100, 160)]
    held = set(
        pool_frame(pd.DataFrame([fpb_row(f"x{i}_big_{i}", d) for i, d in enumerate(dishes)]), {"golubcy"}).dish_id
    )
    seen, unseen = next(d for d in dishes if d not in held), next(iter(sorted(held)))
    two_views = pd.DataFrame([fpb_row(stem.format(1), seen), fpb_row(stem.format(2), unseen, split="val")])
    assert pool_frame(two_views, {"golubcy"}).empty
    assert len(pool_frame(two_views.iloc[[1]], {"golubcy"})) == 1


def test_loading_the_pool_needs_both_fpb_splits():
    with pytest.raises(ValueError, match="val"):
        labelled_fpb(lambda split: fpb_frame(2) if split == "train" else fpb_frame(0))


def test_image_ids_follow_the_image_not_the_row():
    img_a, img_b = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])
    # aynı fotoğrafta aynı sınıftan iki etiket satırı (aynı embedding nesnesi/değeri) → aynı kimlik
    rows = [
        ("a", 100.0, GEOMETRY, img_a),
        ("a", 150.0, GEOMETRY, img_a.copy()),
        ("a", 90.0, GEOMETRY, img_b),
        ("b", 90.0, GEOMETRY, img_b.copy()),
    ]
    table = {"x": ClassSource(("a", "b"), (), "approx"), "y": ClassSource(("b",), (), "approx")}
    ids = {(p.class_id, p.grams): p.image_id for p in pool_from_rows(rows, table)}
    assert ids[0, 100.0] == ids[0, 150.0]
    assert ids[0, 90.0] == ids[1, 90.0] != ids[0, 100.0]


def test_meal_stream_repeats_keep_the_image_id():
    portions = pool(class_ids=(0,), grams=(100.0,))
    portions = [p._replace(image_id=i) for i, p in enumerate(portions)]
    user = VirtualUser(seed=1, favourites=(0,))
    stream = meal_stream(user, portions, len(portions) * 3)
    assert {p.image_id for p in stream} == set(range(len(portions)))
