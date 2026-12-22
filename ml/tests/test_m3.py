import json

import numpy as np

from kalori.contracts import CONTRACTS_DIR, validate
from kalori.m3_personal.bayes import BayesLinear, ClassPrior, PersonalGramModel


def _model():
    priors = [ClassPrior(mu=np.log(250), beta=np.array([0.8, 0.0]), var=0.09) for _ in range(25)]
    return PersonalGramModel(priors)


def test_cold_start_is_population():
    m = _model()
    p = validate("gram_posterior", m.posterior(0, np.zeros(2)))
    assert abs(p["mean_g"] - 250) < 1e-6
    assert p["lo90_g"] < 250 < p["hi90_g"]


def test_learns_user_bias_and_narrows():
    m = _model()
    x = np.zeros(2)
    w0 = m.posterior(4, x)
    for _ in range(10):  # kullanıcı hep %40 daha fazla koyuyor (ör. küçük tabak / büyük porsiyon)
        m.update(4, x, 350.0)
    w1 = m.posterior(4, x)
    assert abs(w1["mean_g"] - 350) < 25
    assert (w1["hi90_g"] - w1["lo90_g"]) < (w0["hi90_g"] - w0["lo90_g"])
    # kullanıcı sapması diğer sınıflara da kısmen taşınmalı (δ_u)
    assert m.posterior(5, x)["mean_g"] > 250


def test_golden_matches_if_present():
    g = json.loads((CONTRACTS_DIR / "examples" / "m3_update_golden.json").read_text(encoding="utf-8"))
    m = BayesLinear(np.array(g["prior"]["mean"]), np.diag(g["prior"]["cov_diag"]))
    for o in g["observations"]:
        m.update(np.array(o["x"]), o["log_g"], g["noise_var"])
    if g["expected"]:
        np.testing.assert_allclose(m.mean, g["expected"]["mean"], atol=1e-9)


def test_wider_class_prior_is_corrected_faster():
    priors = [ClassPrior(mu=np.log(100), beta=np.zeros(2), var=v) for v in (0.2, 0.4)]
    x = np.zeros(2)
    moved = []
    for c in (0, 1):
        m = PersonalGramModel(priors)
        m.update(c, x, 200.0)
        moved.append(m.posterior(c, x)["log_mean"] - np.log(100))
    assert moved[1] > moved[0]


def test_cold_start_interval_matches_population_variance():
    # Soğuk başlangıçta toplam belirsizlik = sınıfın popülasyon varyansı; kullanıcı + artık iki kez sayılmaz.
    priors = [ClassPrior(mu=np.log(100), beta=np.zeros(2), var=v) for v in (0.2, 0.4, 0.6)]
    m = PersonalGramModel(priors)
    for c, p in enumerate(priors):
        assert abs(m.posterior(c, np.zeros(2))["log_std"] ** 2 - p.var) < 1e-9


def test_cold_start_is_never_narrower_than_population_for_a_tight_class():
    p = ClassPrior(mu=np.log(100), beta=np.zeros(2), var=0.05)
    assert PersonalGramModel([p]).posterior(0, np.zeros(2))["log_std"] ** 2 >= p.var


def test_interval_keeps_the_in_plate_residual_after_many_labels():
    # Etiket kullanıcı sapmasını öğrenir ama aynı kullanıcının tabaktan tabağa değişimi azalmaz.
    p = ClassPrior(mu=np.log(100), beta=np.zeros(2), var=0.4)
    m = PersonalGramModel([p])
    x = np.zeros(2)
    for _ in range(30):
        m.update(0, x, 150.0)
    assert m.posterior(0, x)["log_std"] ** 2 >= m.resid_var[0]


def test_a_tight_class_keeps_a_residual_floor_after_many_labels():
    p = ClassPrior(mu=np.log(100), beta=np.zeros(2), var=0.05)
    m = PersonalGramModel([p])
    x = np.zeros(2)
    for _ in range(30):
        m.update(0, x, 150.0)
    assert m.posterior(0, x)["log_std"] ** 2 >= 0.1 * p.var
