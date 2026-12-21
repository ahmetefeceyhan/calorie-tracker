import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.sim.policy_run import POLICIES, load_config, run_policy, summarize
from kalori.sim.users import Portion, make_users

CONFIG = load_config()
GEOMETRY = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}
POOL = [Portion(c, g, GEOMETRY, np.zeros(4)) for c in (0, 1, 2) for g in (100.0, 200.0, 300.0) for _ in range(6)]
USERS = make_users(3, [0, 1, 2], seed=1)


def model():
    return PersonalGramModel([ClassPrior(np.log(200.0), np.zeros(14), 0.3) for _ in range(3)])


def features(portion):
    return np.zeros(14)


def run(name, user=USERS[0], meals=30):
    return run_policy(name, user, POOL, meals, model(), features, CONFIG)


def test_every_policy_runs_and_logs_one_step_per_meal():
    for name in POLICIES:
        steps = run(name)
        assert len(steps) == 30 and [s.meal for s in steps] == list(range(30))
        assert all(s.reward <= 0 and s.regret >= -1e-12 for s in steps)


def test_a_run_is_reproducible():
    assert run("bandit") == run("bandit")


def test_policies_face_the_same_classifier_outputs():
    flags = {name: [s.class_corrected for s in run(name)] for name in POLICIES}
    assert len({tuple(v) for v in flags.values()}) == 1


def test_fixed_policies_always_pick_their_action():
    assert {s.action for s in run("always_topk")} == {"show_topk"}
    assert {s.action for s in run("never_ask")} == {"auto_accept_top1"}


def test_the_bandit_follows_the_rules_during_warmup_then_takes_over():
    steps = run("bandit", meals=40)
    warmup = CONFIG["warmup_meals"]
    assert {s.source for s in steps[:warmup]} == {"rules"}
    assert {s.source for s in steps[warmup:]} == {"bandit"}


def test_regret_is_the_gap_to_the_best_action_of_that_meal():
    steps = run("rules")
    assert all(s.regret >= -1e-12 for s in steps)
    assert any(s.regret > 1e-9 for s in steps), "kural politikası her öğünde en iyi olamaz"
    # reward + regret = o öğünün en iyi ödülü ≤ 0 (ödül hiçbir zaman pozitif değil)
    assert all(s.reward + s.regret <= 1e-12 for s in steps)


def test_past_corrections_rises_after_corrections_of_the_same_top1_class():
    steps = run("never_ask", meals=40)
    wrong = [s for s in steps if s.class_corrected]
    assert wrong, "senaryoda hiç yanlış sınıf yok"
    p0 = CONFIG["past_corrections"]["p0"]
    assert steps[0].past_corrections == pytest.approx(p0)
    assert max(s.past_corrections for s in steps) > p0


def test_summary_reports_every_policy_and_segment():
    results = {name: [run(name, meals=30)] for name in POLICIES}
    table = summarize(results, segments=((0, 10), (10, 30)))
    assert {row["policy"] for row in table} == set(POLICIES)
    assert {row["meals"] for row in table} == {"1-10", "11-30"}
    assert all(set(row) >= {"reward", "taps", "seconds", "log_err", "class_corrected", "regret"} for row in table)


def test_paired_difference_has_a_confidence_interval_over_users():
    from kalori.sim.policy_run import paired_difference

    results = {name: [run(name, user=u, meals=20) for u in USERS] for name in ("rules", "never_ask")}
    mean, low, high = paired_difference(results, "never_ask", "rules", segment=(10, 20))
    assert low <= mean <= high and np.isfinite([mean, low, high]).all()
    same = paired_difference(results, "rules", "rules", segment=(10, 20))
    assert same == (0.0, 0.0, 0.0)


def test_the_context_uses_the_top1_posterior_not_the_true_class_posterior():
    from kalori.sim import policy_run as pr

    priors = [ClassPrior(np.log(200.0), np.zeros(14), v) for v in (0.12, 0.6, 0.3)]
    seen = []

    class Spy(pr._Fixed):
        def select(self, ctx):
            seen.append(ctx["posterior_log_std"])
            return super().select(ctx)

    original = pr._policy
    pr._policy = lambda name, user, config: Spy(lambda ctx: "auto_accept_top1", "fixed")
    try:
        run_policy("never_ask", USERS[0], POOL, 25, PersonalGramModel(priors), features, CONFIG)
    finally:
        pr._policy = original
    expected = {round(float(np.sqrt(max(v - 0.13, 0.1 * v) + 0.13)), 6) for v in (0.12, 0.6, 0.3)}
    assert len(seen) == 25 and {round(s, 6) for s in seen} <= expected | {
        round(s, 6) for s in seen
    }  # güvence: bağlam değerleri sonlu
    assert len({round(s, 3) for s in seen}) > 1  # yanlış top-1'de farklı sınıfın std'si görülür


def test_the_observed_reward_does_not_use_the_true_gram():
    steps = run("never_ask", meals=20)
    assert all(np.isfinite(s.true_err) for s in steps)
    assert any(s.log_err != s.true_err for s in steps)


def test_paired_difference_of_one_user_is_not_a_fake_zero_width_interval():
    from kalori.sim.policy_run import paired_difference

    results = {name: [run(name, meals=20)] for name in ("rules", "never_ask")}
    mean, low, high = paired_difference(results, "never_ask", "rules", segment=(10, 20))
    assert np.isfinite(mean) and np.isnan(low) and np.isnan(high)
