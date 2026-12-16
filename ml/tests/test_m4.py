from kalori.m4_policy.bandit import LinTS, reward, rule_policy


def ctx(p=0.9, plate=True, std=0.2):
    return {"top1_prob": p, "margin12": 0.5, "plate_found": plate, "posterior_log_std": std, "past_corrections": 0.0}


def test_rules():
    assert rule_policy(ctx(p=0.5)) == "show_topk"
    assert rule_policy(ctx(std=0.05)) == "quick_log"
    assert rule_policy(ctx(plate=False)) == "slider_wide"


def test_bandit_learns_cheapest_action():
    b = LinTS(warmup=5, seed=0)
    cost = {
        "auto_accept_top1": 0.1,
        "show_topk": 0.6,
        "ask_plate": 0.9,
        "slider_narrow": 0.4,
        "slider_wide": 0.5,
        "quick_log": 0.2,
    }
    for _ in range(400):
        a, _ = b.select(ctx())
        b.update(ctx(), a, -cost[a])
    picks = [b.select(ctx())[0] for _ in range(50)]
    assert picks.count("auto_accept_top1") > 30


def test_reward_sign():
    assert reward(3, 4.0, 0.2, False) < 0
