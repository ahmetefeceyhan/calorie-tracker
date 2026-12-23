import math

import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.m4_policy.bandit import context_vector
from kalori.sim.policy_env import Outcome
from kalori.sim.policy_run import (
    MaskedLinTS,
    apply_reward_mode,
    load_config,
    run_policy,
)
from kalori.sim.users import Portion, make_users

CONFIG = load_config()
WEIGHTS = CONFIG["reward"]
GEOMETRY = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}
POOL = [Portion(c, g, GEOMETRY, np.zeros(4)) for c in (0, 1, 2) for g in (100.0, 200.0, 300.0) for _ in range(6)]
USERS = make_users(2, [0, 1, 2], seed=1)
CTX = {"top1_prob": 0.9, "margin12": 0.5, "plate_found": True, "posterior_log_std": 0.3, "past_corrections": 0.4}


def model():
    return PersonalGramModel([ClassPrior(np.log(200.0), np.zeros(14), 0.3) for _ in range(3)])


def features(portion):
    return np.zeros(14)


def outcome(label_type, log_err=0.0, true_err=0.4):
    return Outcome(2, 5.0, log_err, true_err, False, 200.0, 200.0, label_type)


def test_true_reward_uses_the_true_error_while_the_normal_reward_uses_the_observed_one():
    o = outcome("slider_moved", log_err=0.1, true_err=0.5)
    assert o.reward(WEIGHTS) == pytest.approx(-(0.05 * 2 + 0.01 * 5.0 + 0.1))
    assert o.true_reward(WEIGHTS) == pytest.approx(-(0.05 * 2 + 0.01 * 5.0 + 0.5))


def test_observed_mode_leaves_outcomes_alone():
    o = outcome("slider_untouched")
    assert apply_reward_mode(o, {"log_std": 0.3}, "observed") == o


def test_quick_expected_mode_charges_an_untouched_label_the_models_own_expected_error():
    o = outcome("slider_untouched")
    changed = apply_reward_mode(o, {"log_std": 0.3}, "quick_expected")
    assert changed.log_err == pytest.approx(0.3 * math.sqrt(2 / math.pi))  # E|N(0, σ²)|
    assert changed.true_err == o.true_err and changed.taps == o.taps  # gerçek hata ve diğer alanlar aynı


def test_quick_expected_mode_does_not_touch_moved_or_weighed_labels_or_the_free_text_path():
    for label_type in ("slider_moved", "weighed", None):
        o = outcome(label_type, log_err=0.12)
        assert apply_reward_mode(o, {"log_std": 0.3}, "quick_expected") == o


def test_an_unknown_reward_mode_is_an_error():
    with pytest.raises(ValueError):
        apply_reward_mode(outcome("slider_moved"), {"log_std": 0.3}, "bilinmeyen")


def test_steps_carry_the_true_reward_and_the_posterior_spread():
    steps = run_policy("bandit", USERS[0], POOL, 20, model(), features, CONFIG)
    assert all(s.true_reward <= 0 and s.log_std > 0 for s in steps)
    assert any(s.true_reward != s.reward for s in steps)  # gözlenen ve gerçek hata ayrışır


def test_the_reward_mode_changes_what_the_bandit_learns_but_not_the_classifier_draws():
    base = run_policy("bandit", USERS[0], POOL, 30, model(), features, CONFIG)
    alt = run_policy("bandit", USERS[0], POOL, 30, model(), features, {**CONFIG, "reward_mode": "quick_expected"})
    assert [s.class_corrected for s in base[:10]] == [s.class_corrected for s in alt[:10]]  # aynı ısınma, aynı çekim
    assert [s.reward for s in base] != [s.reward for s in alt]


def test_masked_bandit_learns_from_the_masked_context():
    policy = MaskedLinTS(drop=("posterior_log_std",), warmup=0, seed=0, rules=CONFIG["rules"], v=0.5)
    action, source = policy.select(CTX)
    assert source == "bandit"
    policy.update(CTX, action, -1.0)
    masked = context_vector({**CTX, "posterior_log_std": 0.0})
    assert np.allclose(policy.B[action], np.eye(6) + np.outer(masked, masked))
    assert np.allclose(policy.f[action], -1.0 * masked)


def test_the_warmup_rules_see_the_real_context_even_when_a_feature_is_masked():
    policy = MaskedLinTS(drop=("posterior_log_std",), warmup=1, seed=0, rules=CONFIG["rules"], v=0.5)
    assert policy.select(CTX) == ("slider_narrow", "rules")  # gerçek log_std 0,3 → dar slider
    assert policy.select({**CTX, "posterior_log_std": 0.0})[0] == "quick_log"


def test_masking_an_unknown_feature_is_an_error():
    with pytest.raises(ValueError):
        MaskedLinTS(drop=("yok",))


def test_the_ablation_arms_cover_reward_hyperparameters_features_and_rule_thresholds():
    from kalori.sim.run_bandit_ablation import ARMS, FAMILIES

    assert {"bandit", "rules", "never_ask"} <= set(ARMS)
    assert (
        "bandit_quick_expected" in ARMS and ARMS["bandit_quick_expected"]["config"]["reward_mode"] == "quick_expected"
    )
    assert {"v", "warmup", "ozellik", "kural_esik", "odul"} <= set(FAMILIES)
    thresholds = {(a["config"]["rules"]["quick_log_log_std"], a["config"]["rules"]["wide_log_std"])
                  for n, a in ARMS.items() if n.startswith("rules_")}  # fmt: skip
    assert (0.10, 0.35) in thresholds and len(thresholds) >= 5


def test_a_small_ablation_runs_and_pairs_every_arm_with_the_bandit():
    from kalori.sim.run_bandit_ablation import run_ablation

    rows = run_ablation(
        arms=["bandit", "bandit_quick_expected", "rules"],
        users=3, meals=25, seed=1, pool=POOL, priors=model().priors, features=features,
    )  # fmt: skip
    arms = {r["arm"] for r in rows}
    assert {"bandit", "bandit_quick_expected", "rules"} <= arms
    paired = [r for r in rows if r["row"] == "fark"]
    assert paired and all(r["arm"] != "bandit" for r in paired)
    assert all(np.isfinite(r["ci_lo"]) and r["ci_lo"] <= r["true_reward"] <= r["ci_hi"] for r in paired)


def test_true_reward_is_the_same_in_both_reward_modes():
    base = run_policy("never_ask", USERS[0], POOL, 25, model(), features, CONFIG)
    alt = run_policy("never_ask", USERS[0], POOL, 25, model(), features, {**CONFIG, "reward_mode": "quick_expected"})
    assert [s.true_reward for s in base] == pytest.approx([s.true_reward for s in alt])  # sabit eylem: aynı yol
    assert any(a.reward != b.reward for a, b in zip(base, alt, strict=True))  # ama öğrenme ödülü farklı


def test_dropping_a_feature_runs_end_to_end_and_changes_only_the_bandit_part():
    base = run_policy("bandit", USERS[0], POOL, 30, model(), features, CONFIG)
    dropped = run_policy("bandit", USERS[0], POOL, 30, model(), features, {**CONFIG, "drop_features": ["top1_prob"]})
    warmup = CONFIG["warmup_meals"]
    assert [s.action for s in base[:warmup]] == [s.action for s in dropped[:warmup]]  # ısınma: aynı kural
    assert len(dropped) == 30


def test_a_masked_bandit_ignores_the_masked_feature_when_choosing():
    ctx_a = {**CTX, "posterior_log_std": 0.05}
    ctx_b = {**CTX, "posterior_log_std": 0.9}
    picks = []
    for ctx in (ctx_a, ctx_b):
        z = iter(np.linspace(-1, 1, 1000))
        policy = MaskedLinTS(drop=("posterior_log_std",), warmup=0, v=0.5, normal=z.__next__)
        picks.append(policy.select(ctx)[0])
    assert picks[0] == picks[1]
