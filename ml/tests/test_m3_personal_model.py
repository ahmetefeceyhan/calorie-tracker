import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.m3_personal.model import PersonalModel

PRIORS = [ClassPrior(np.log(200.0), np.zeros(14), 0.3), ClassPrior(np.log(120.0), np.zeros(14), 0.4)]
X = np.zeros(14)
E1, E2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


def test_without_memory_it_equals_the_bayes_model_and_reports_no_knn():
    model, base = PersonalModel(PRIORS), PersonalGramModel(PRIORS)
    p = model.posterior(0, X, E1, -1.0)
    q = base.posterior(0, X)
    assert p["knn_mean_g"] is None
    assert p["mean_g"] == pytest.approx(q["mean_g"]) and p["log_std"] == pytest.approx(q["log_std"])


def test_a_moved_label_enters_the_memory_and_pulls_the_prediction_to_the_neighbour():
    model = PersonalModel(PRIORS, min_records=1)
    model.update(0, X, E1, -1.0, 400.0, "slider_moved")
    p = model.posterior(0, X, E1, -1.0)
    bayes = PersonalGramModel(PRIORS)
    bayes.update(0, X, 400.0, "slider_moved")
    b = bayes.posterior(0, X)
    assert p["knn_mean_g"] == pytest.approx(400.0)
    assert b["mean_g"] < p["mean_g"] < 400.0  # birleşim posterior ile komşu arasında
    assert p["n_user_labels"] == 1


def test_untouched_labels_are_not_remembered_because_they_echo_our_own_estimate():
    model = PersonalModel(PRIORS)
    model.update(0, X, E1, -1.0, 400.0, "slider_untouched")
    assert model.posterior(0, X, E1, -1.0)["knn_mean_g"] is None
    assert model.posterior(0, X, E1, -1.0)["n_user_labels"] == 1  # Bayes yine öğrenir (zayıf etiket)


def test_other_classes_do_not_leak_into_the_query():
    model = PersonalModel(PRIORS)
    model.update(1, X, E1, -1.0, 500.0, "weighed")
    assert model.posterior(0, X, E1, -1.0)["knn_mean_g"] is None


def test_excluding_the_same_image_hides_its_own_label():
    model = PersonalModel(PRIORS)
    model.update(0, X, E1, -1.0, 400.0, "weighed", key=3)
    assert model.posterior(0, X, E1, -1.0, exclude_key=3)["knn_mean_g"] is None
    assert model.posterior(0, X, E2, -1.0, exclude_key=3)["knn_mean_g"] is None


def test_knn_can_be_switched_off_for_the_ablation():
    model = PersonalModel(PRIORS, use_knn=False)
    model.update(0, X, E1, -1.0, 400.0, "weighed")
    p = model.posterior(0, X, E1, -1.0)
    bayes = PersonalGramModel(PRIORS)
    bayes.update(0, X, 400.0, "weighed")
    assert p["knn_mean_g"] is None and p["mean_g"] == pytest.approx(bayes.posterior(0, X)["mean_g"])


def test_state_round_trip_restores_bayes_and_memory():
    model = PersonalModel(PRIORS)
    for g, e in ((300.0, E1), (180.0, E2), (260.0, E1)):
        model.update(0, X, e, -1.0, g, "slider_moved")
    restored = PersonalModel.from_state(PRIORS, model.to_state())
    assert restored.posterior(0, X, E1, -0.8) == model.posterior(0, X, E1, -0.8)


def _state():
    model = PersonalModel(PRIORS)
    model.update(0, X, E1, -1.0, 300.0, "slider_moved")
    return model.to_state()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("lam"),
        lambda s: s.pop("eta"),
        lambda s: s.pop("n_labels"),
        lambda s: s.pop("memory"),
        lambda s: s.update(lam=[[1.0, 0.0], [0.0, 1.0]]),  # boyut uyuşmuyor
        lambda s: s.update(eta=[0.0]),
        lambda s: s.update(n_labels=[1, 0, 0]),
        lambda s: s.update(n_labels=[1.5, 0]),
        lambda s: s.update(n_labels=[-1, 0]),
        lambda s: s["eta"].__setitem__(0, float("nan")),
        lambda s: s["lam"][0].__setitem__(1, 9.0),  # simetrik değil
        lambda s: s["lam"][0].__setitem__(0, -1.0),  # pozitif tanımlı değil
        lambda s: s["memory"]["items"][0].__setitem__(0, 99),  # bilinmeyen sınıf
    ],
)
def test_a_bad_state_is_rejected_not_half_applied(mutate):
    state = _state()
    mutate(state)
    with pytest.raises(ValueError):
        PersonalModel.from_state(PRIORS, state)


def test_the_posterior_shows_no_knn_estimate_until_the_class_has_three_remembered_labels():
    model = PersonalModel(PRIORS)
    x, emb = np.zeros(14), np.ones(8)
    for n, grams in enumerate((150.0, 160.0, 170.0), start=1):
        model.update(0, x, emb, None, grams, "slider_moved")
        expected_none = n < 3
        assert (model.posterior(0, x, emb, None)["knn_mean_g"] is None) == expected_none
