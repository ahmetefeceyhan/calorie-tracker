import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.m3_personal.features import FEATURE_NAMES
from kalori.sim.personal import load_assets, run_user, summarize
from kalori.sim.users import Portion, VirtualUser

GEOMETRY = {"plate_found": False, "container": "none", "log_area_ratio": None, "plate_diameter_cm": 26.0}
POOL = [Portion(c, g, GEOMETRY, np.zeros(768)) for c in (0, 1) for g in (100.0, 200.0, 300.0, 400.0) for _ in range(20)]


def model() -> PersonalGramModel:
    return PersonalGramModel([ClassPrior(mu=np.log(200), beta=np.zeros(11), var=0.25) for _ in range(2)])


def x_of(portion: Portion) -> np.ndarray:
    return np.zeros(11)


def hungry(**behaviour) -> VirtualUser:
    return VirtualUser(favourites=(0, 1), portion_bias=0.5, noise_std=0.0, seed=4, **behaviour)


def test_each_meal_is_predicted_before_its_label_is_learned():
    records = run_user(model(), hungry(p_weigh=1.0, p_untouched=0.0), POOL, 6, x_of)
    assert records[0].n_labels == 0 and records[0].predicted_g == pytest.approx(200.0)
    seen: dict[int, int] = {}
    for r in records:
        assert r.n_labels == seen.get(r.class_id, 0)
        seen[r.class_id] = r.n_labels + 1


def test_the_model_learns_a_big_eater():
    records = run_user(model(), hungry(anchoring=0.0, p_weigh=0.0, p_untouched=0.0), POOL, 40, x_of)
    early = np.mean([np.log(r.predicted_g / r.true_g) for r in records[:2]])
    late = np.mean([np.log(r.predicted_g / r.true_g) for r in records[-20:]])
    assert early < -0.2 and abs(late) < abs(early) / 2


def test_summary_reports_error_and_coverage_per_label_count():
    users = [hungry(p_weigh=1.0, p_untouched=0.0)]
    records = [r for u in users for r in run_user(model(), u, POOL, 30, x_of)]
    table = summarize(records, buckets=(0, 1, 5))
    assert [row["labels"] for row in table] == ["0", "1-4", "5+"]
    assert sum(row["meals"] for row in table) == len(records)
    assert all(0.0 <= row["coverage90"] <= 1.0 and row["mape"] >= 0 for row in table)


def test_committed_assets_load_into_the_model():
    priors, pca, refs = load_assets()
    assert len(priors) == 25 and priors[0].beta.shape == (len(FEATURE_NAMES),)
    assert len(pca["mean"]) == 768 and np.isfinite(refs.log_area) and np.isfinite(refs.volume).all()
