import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.sim.personal import Measures, run_user
from kalori.sim.users import Portion, VirtualUser

GEOMETRY = {"plate_found": False, "container": "none", "log_area_ratio": None, "plate_diameter_cm": 26.0}
POOL = [Portion(c, g, GEOMETRY, np.zeros(768)) for c in (0, 1) for g in (100.0, 200.0, 300.0, 400.0) for _ in range(20)]
PRIOR_G = 150.0


class Recorder(PersonalGramModel):
    """Güncellemeye giden (gram, tür) çiftlerini kaydeder."""

    def __init__(self):
        super().__init__([ClassPrior(mu=np.log(200), beta=np.zeros(11), var=0.25) for _ in range(2)])
        self.seen: list[tuple[float, str]] = []

    def update(self, c, x, grams, label_type="slider_moved"):
        self.seen.append((grams, label_type))
        super().update(c, x, grams, label_type)


def x_of(portion):
    return np.zeros(11)


def prior_g(class_id, x):
    return PRIOR_G


def user(**behaviour):
    return VirtualUser(favourites=(0, 1), noise_std=0.0, seed=3, **behaviour)


def test_measures_validate_the_probability():
    with pytest.raises(ValueError):
        Measures(class_start_prob=1.5)


def test_class_start_needs_a_class_prior_function():
    with pytest.raises(ValueError):
        run_user(Recorder(), user(), POOL, 3, x_of, measures=Measures(class_start_prob=0.5))


def test_default_measures_do_not_change_the_old_behaviour():
    a, b = Recorder(), Recorder()
    ra = run_user(a, user(anchoring=0.5, p_untouched=0.3), POOL, 20, x_of)
    rb = run_user(b, user(anchoring=0.5, p_untouched=0.3), POOL, 20, x_of, measures=Measures())
    assert ra == rb and a.seen == b.seen


def test_with_class_start_the_label_anchors_on_the_class_prior_not_on_the_model():
    model = Recorder()
    # α=1: etiket = gösterilen. Hep sınıf öncülünden başlıyor → etiket öncül gramı (model tahmini değil).
    run_user(
        model, user(anchoring=1.0, p_weigh=0.0, p_untouched=0.0), POOL, 5, x_of,
        measures=Measures(class_start_prob=1.0), class_prior_g=prior_g,
    )  # fmt: skip
    assert all(g == pytest.approx(PRIOR_G) and kind == "slider_moved" for g, kind in model.seen)


def test_class_start_cannot_end_untouched_because_the_slider_must_be_moved():
    model = Recorder()
    run_user(
        model, user(anchoring=0.0, p_weigh=0.0, p_untouched=1.0), POOL, 5, x_of,
        measures=Measures(class_start_prob=1.0), class_prior_g=prior_g,
    )  # fmt: skip
    assert {kind for _, kind in model.seen} == {"slider_moved"}


def test_without_flagging_untouched_labels_look_like_moved_ones():
    model = Recorder()
    run_user(model, user(p_weigh=0.0, p_untouched=1.0), POOL, 5, x_of, measures=Measures(flag_untouched=False))
    assert {kind for _, kind in model.seen} == {"slider_moved"}
    flagged = Recorder()
    run_user(flagged, user(p_weigh=0.0, p_untouched=1.0), POOL, 5, x_of)
    assert {kind for _, kind in flagged.seen} == {"slider_untouched"}


def test_without_flagging_weighed_labels_look_like_moved_ones_but_keep_the_true_grams():
    model = Recorder()
    records = run_user(model, user(p_weigh=1.0, p_untouched=0.0), POOL, 5, x_of, measures=Measures(flag_weighed=False))
    assert {kind for _, kind in model.seen} == {"slider_moved"}
    assert [g for g, _ in model.seen] == pytest.approx([r.true_g for r in records])


def test_the_class_start_draw_is_reproducible_and_independent_of_the_model():
    runs = []
    for _ in range(2):
        model = Recorder()
        run_user(
            model, user(anchoring=1.0, p_weigh=0.0, p_untouched=0.0), POOL, 30, x_of,
            measures=Measures(class_start_prob=0.5), class_prior_g=prior_g,
        )  # fmt: skip
        runs.append([g == pytest.approx(PRIOR_G) for g, _ in model.seen])
    assert runs[0] == runs[1] and 5 < sum(runs[0]) < 25


def test_the_ablation_arms_and_alphas_are_defined():
    from kalori.sim.run_anchoring import ALPHAS, ARMS

    assert ARMS["hepsi_kapali"] == Measures(0.0, False, False)
    assert (
        ARMS["hepsi_acik"].class_start_prob > 0
        and ARMS["hepsi_acik"].flag_untouched
        and ARMS["hepsi_acik"].flag_weighed
    )
    singles = {"m1_kapali", "m2_kapali", "m3_kapali"}
    assert singles <= set(ARMS) and all(
        sum(a == b for a, b in zip(_bits(ARMS[n]), _bits(ARMS["hepsi_acik"]), strict=True)) == 2 for n in singles
    )
    assert 0.0 in ALPHAS and len(ALPHAS) >= 5


def _bits(m):
    return (m.class_start_prob > 0, m.flag_untouched, m.flag_weighed)


def test_a_small_experiment_runs_and_pairs_arms_per_user():
    from kalori.sim.run_anchoring import run_arms

    rows = run_arms(
        alpha=0.3, users=3, meals=12, seed=1, pool=POOL, priors=Recorder().priors, features=x_of, method="personal"
    )
    assert {r["arm"] for r in rows} >= {"hepsi_acik", "hepsi_kapali"}
    assert all(r["alpha"] == 0.3 for r in rows)
    assert all(r["meals"] > 0 for r in rows if not r["arm"].startswith("fark"))
    assert {"fark:tum_onlemler", "fark:onlem1"} <= {r["arm"] for r in rows}
    assert {r["labels"] for r in rows} <= {"0", "1-2", "3-4", "5-9", "10+", "3+"}


def test_paired_rows_carry_ordered_confidence_intervals():
    from kalori.sim.run_anchoring import run_arms

    rows = run_arms(
        alpha=0.3, users=6, meals=40, seed=2, pool=POOL, priors=Recorder().priors, features=x_of, method="personal"
    )
    paired = [r for r in rows if r["arm"].startswith("fark:") and np.isfinite(r["ci_lo"])]
    assert paired and all(r["ci_lo"] <= r["gain_vs_off"] <= r["ci_hi"] for r in paired)
    plain = {(r["arm"], r["labels"]): r for r in rows if not r["arm"].startswith("fark:")}
    off = plain[("hepsi_kapali", "0")]
    assert off["gain_vs_off"] == 0.0  # kapalı kolun kendine göre kazancı sıfır
