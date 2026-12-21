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


def test_thompson_sampling_uses_injected_normals_through_a_cholesky_factor():
    # Dart portuyla aynı sayıları üretebilmek için: theta = B⁻¹f + v·chol(B⁻¹)·z, z dışarıdan verilebilir
    import numpy as np

    zs = iter(np.arange(1.0, 1000.0) / 10)
    b = LinTS(warmup=0, v=0.5, normal=lambda: next(zs))
    c = ctx()
    b.update(c, "quick_log", -0.3)
    z = np.arange(1.0, 7.0) / 10  # ilk eylem (auto_accept_top1) için çekilen 6 değer
    binv = np.linalg.inv(b.B["auto_accept_top1"])
    expected = binv @ b.f["auto_accept_top1"] + 0.5 * np.linalg.cholesky(binv) @ z
    np.testing.assert_allclose(b.sample_theta("auto_accept_top1", z), expected)
    assert b.select(c)[1] == "bandit"


def test_warmup_uses_the_given_rule_thresholds():
    b = LinTS(warmup=5, rules={"auto_accept_conf": 0.99})
    assert b.select(ctx(p=0.95))[0] == "show_topk"  # varsayılan eşikle (0,85) show_topk olmazdı
