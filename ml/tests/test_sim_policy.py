import numpy as np
import pytest

from kalori.m4_policy.bandit import ACTIONS, reward
from kalori.sim.policy_env import ClassifierDraw, Costs, draw_classifier, gram_action, play
from kalori.sim.policy_run import load_config
from kalori.sim.users import VirtualUser

COSTS = Costs()
WEIGHTS = load_config()["reward"]
RULES = {"auto_accept_conf": 0.85, "quick_log_log_std": 0.10, "wide_log_std": 0.35}
USER = VirtualUser(anchoring=0.0, noise_std=0.0, p_weigh=0.0, p_untouched=0.0, seed=1)
RIGHT = ClassifierDraw(top1_prob=0.9, margin12=0.6, top1_class=3, correct=True, in_top3=True)
WRONG = ClassifierDraw(top1_prob=0.9, margin12=0.2, top1_class=7, correct=False, in_top3=True)
LOST = ClassifierDraw(top1_prob=0.5, margin12=0.1, top1_class=7, correct=False, in_top3=False)


def post(mean=200.0, std=0.2):
    return {"mean_g": mean, "lo90_g": mean * np.exp(-1.645 * std), "hi90_g": mean * np.exp(1.645 * std), "log_std": std}


def run(action, draw=RIGHT, p=None, true_g=200.0, user=USER, plate=True):
    return play(action, draw, p or post(), user, true_g, meal=0, plate_found=plate, costs=COSTS, rules=RULES)


def test_the_classifier_draw_does_not_depend_on_the_action_and_is_reproducible():
    a = draw_classifier(USER, 5, true_class=3, class_ids=[1, 3, 7, 9])
    b = draw_classifier(USER, 5, true_class=3, class_ids=[1, 3, 7, 9])
    assert a == b and 0 < a.top1_prob < 1
    assert (a.top1_class == 3) == a.correct


def test_a_wrong_top1_is_a_different_class_and_the_margin_is_never_negative():
    for meal in range(300):
        d = draw_classifier(USER, meal, true_class=3, class_ids=[1, 3, 7, 9])
        assert d.correct == (d.top1_class == 3)
        assert d.margin12 >= 0 and (d.correct or d.top1_class in (1, 7, 9))


def test_a_single_class_cannot_produce_a_wrong_top1():
    with pytest.raises(ValueError):
        draw_classifier(USER, 0, true_class=3, class_ids=[3])


def test_the_classifier_is_calibrated_on_average():
    draws = [draw_classifier(USER, m, 3, [1, 3, 7, 9]) for m in range(4000)]
    assert abs(np.mean([d.correct for d in draws]) - np.mean([d.top1_prob for d in draws])) < 0.03


def test_gram_step_rule_matches_the_state_machine():
    assert gram_action(False, 0.05, RULES) == "slider_wide"
    assert gram_action(True, 0.05, RULES) == "quick_log"
    assert gram_action(True, 0.2, RULES) == "slider_narrow"
    assert gram_action(True, 0.5, RULES) == "slider_wide"


def test_quick_log_is_cheap_and_exact_when_the_estimate_is_close():
    o = run("quick_log", true_g=210.0)
    assert (o.taps, o.seconds) == (COSTS.quick_taps, COSTS.quick_seconds)
    assert o.served_g == pytest.approx(200.0) and o.label_type == "slider_untouched"
    assert o.log_err == 0.0  # cihazda gözlenen hata: kaydedilen = tahmin
    assert o.true_err == pytest.approx(abs(np.log(200 / 210)))  # yalnız değerlendirme metriği


def test_quick_log_falls_back_to_a_wide_slider_when_the_estimate_is_far():
    o = run("quick_log", true_g=400.0)
    assert o.taps == COSTS.quick_taps + COSTS.reject_taps
    assert o.seconds == COSTS.quick_seconds + COSTS.reject_seconds
    assert o.served_g == pytest.approx(400.0)  # gürültüsüz, çapasız kullanıcı


def test_a_narrow_slider_clips_a_far_answer_to_its_edge_a_wide_one_does_not():
    p = post(200.0, 0.2)
    narrow = run("slider_narrow", p=p, true_g=600.0)
    wide = run("slider_wide", p=p, true_g=600.0)
    assert narrow.served_g == pytest.approx(p["hi90_g"]) and narrow.true_err > wide.true_err
    assert wide.served_g == pytest.approx(600.0) and wide.seconds > narrow.seconds


def test_a_weighed_label_is_exact_even_outside_the_slider_range():
    user = VirtualUser(anchoring=0.0, noise_std=0.0, p_weigh=1.0, p_untouched=0.0, seed=1)
    o = run("slider_narrow", user=user, true_g=600.0)
    assert o.served_g == 600.0 and o.label_type == "weighed"


def test_only_show_topk_resolves_a_wrong_class_cheaply():
    cheap = run("show_topk", WRONG)
    blind = run("auto_accept_top1", WRONG)
    assert cheap.class_corrected and blind.class_corrected
    assert cheap.reward(WEIGHTS) > blind.reward(WEIGHTS)
    assert not run("show_topk", RIGHT).class_corrected and not run("auto_accept_top1", RIGHT).class_corrected


def test_a_class_missing_from_the_top3_costs_the_free_text_path_and_the_model_does_not_learn():
    lost, wrong = run("show_topk", LOST), run("show_topk", WRONG)
    assert lost.seconds > wrong.seconds
    assert lost.log_err == 0.0 and lost.label_type is None  # state_machine.dart: tahmin yok → hata 0, M3 öğrenmez


def test_ask_plate_costs_time_and_makes_the_plate_found():
    # tabak bulunamamışsa auto_accept slider_wide'a gider; ask_plate sonrası posterior'a göre slider_narrow seçilir
    blind = run("auto_accept_top1", plate=False)
    asked = run("ask_plate", plate=False)
    assert blind.taps == COSTS.wide_taps and blind.seconds == COSTS.wide_seconds
    assert asked.taps == COSTS.plate_taps + COSTS.narrow_taps
    assert asked.seconds == COSTS.plate_seconds + COSTS.narrow_seconds


def test_outcomes_are_consistent_with_the_reward_formula():
    o = run("slider_narrow", true_g=300.0)
    expected = reward(o.taps, o.seconds, o.log_err, o.class_corrected)
    assert expected < 0 and o.reward(WEIGHTS) == pytest.approx(expected)


def test_every_action_is_playable():
    for action in ACTIONS:
        o = run(action)
        assert o.taps >= 0 and o.seconds >= 0 and np.isfinite(o.log_err)
