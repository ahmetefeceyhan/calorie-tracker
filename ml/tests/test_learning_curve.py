import numpy as np
import pytest

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.sim.run_learning_curve import (
    METHODS,
    ClassMedian,
    KnnPersonal,
    RunningMedian,
    curve_table,
    paired_gain,
    run_method,
    users_in_bucket,
    write_csv,
)
from kalori.sim.users import Portion, make_users

GEOMETRY = {"plate_found": True, "container": "plate", "log_area_ratio": -1.0, "plate_diameter_cm": 26.0}
POOL = [
    Portion(c, g, GEOMETRY, np.random.default_rng(i).normal(size=4), i)
    for i, (c, g, _) in enumerate((c, g, k) for c in (0, 1, 2) for g in (100.0, 160.0, 250.0, 400.0) for k in range(5))
]
PRIORS = [ClassPrior(np.log(200.0), np.zeros(14), v) for v in (0.5, 0.5, 0.2)]
USERS = make_users(6, [0, 1, 2], seed=3)


def features(portion):
    return np.zeros(14)


def test_resid_update_noise_learns_faster_than_class_var_noise_on_wide_classes():  # G-007 (K-081): resid varsayılan
    # G-007: güncelleme gürültüsünde sınıfın tüm varyansı yerine tabak-içi artık varyans kullanılırsa
    # (öncülün kullanıcıya düşen payı iki kez sayılmaz) tek etiket tahmini daha çok kaydırır.
    x = np.zeros(14)
    slow = PersonalGramModel(PRIORS, update_noise="class")
    fast = PersonalGramModel(PRIORS)
    for m in (slow, fast):
        m.update(0, x, 400.0, "slider_moved")
    assert fast.posterior(0, x)["mean_g"] > slow.posterior(0, x)["mean_g"] > 200.0


def test_default_update_noise_is_resid_as_shipped_in_dart():
    assert PersonalGramModel(PRIORS).update_noise == "resid"
    assert PersonalGramModel(PRIORS, update_noise="class").update_noise == "class"
    with pytest.raises(ValueError):
        PersonalGramModel(PRIORS, update_noise="bilinmeyen")


def test_class_median_never_learns_and_running_median_follows_the_users_labels():
    cm = ClassMedian(PRIORS)
    x = np.zeros(14)
    before = cm.posterior(0, x)["mean_g"]
    cm.update(0, x, 999.0, "slider_moved")
    assert cm.posterior(0, x)["mean_g"] == before == pytest.approx(200.0)
    rm = RunningMedian(PRIORS)
    assert rm.posterior(0, x)["mean_g"] == pytest.approx(200.0)  # etiket yok → sınıf medyanı
    for g in (100.0, 120.0, 400.0):
        rm.update(0, x, g, "weighed")
    assert rm.posterior(0, x)["mean_g"] == pytest.approx(120.0)
    assert rm.posterior(0, x)["n_user_labels"] == 3 and rm.posterior(1, x)["n_user_labels"] == 0


def test_every_method_runs_and_records_the_same_meals():
    runs = {name: run_method(name, PRIORS, USERS[0], POOL, 30, features) for name in METHODS}
    assert len({tuple(r.true_g for r in recs) for recs in runs.values()}) == 1  # eşleştirilmiş öğün akışı
    assert all(len(recs) == 30 for recs in runs.values())


def test_curve_table_reports_every_method_and_bucket_with_gain_over_class_median():
    results = {name: [run_method(name, PRIORS, u, POOL, 40, features) for u in USERS] for name in METHODS}
    rows = curve_table(results, buckets=(0, 1, 3, 5, 10))
    assert {r["method"] for r in rows} == set(METHODS)
    assert {r["labels"] for r in rows} <= {"0", "1-2", "3-4", "5-9", "10+"}
    base = [r for r in rows if r["method"] == "class_median"]
    assert all(r["log_mae_gain"] == 0.0 for r in base)  # kendine kıyasla kazanç 0
    assert all({"mape", "log_mae", "coverage90", "meals"} <= set(r) for r in rows)


def test_paired_gain_has_a_confidence_interval_over_users_and_nan_for_one_user():
    results = {name: [run_method(name, PRIORS, u, POOL, 40, features) for u in USERS] for name in METHODS}
    mean, low, high = paired_gain(results, "personal", "class_median", bucket=(10, None))
    assert low <= mean <= high
    one = {name: [recs[0]] for name, recs in results.items()}
    _, lo, hi = paired_gain(one, "personal", "class_median", bucket=(0, 1))
    assert np.isnan(lo) and np.isnan(hi)


def test_csv_is_written_with_lf_line_endings(tmp_path):
    rows = [
        {
            "method": "personal",
            "labels": "0",
            "meals": 3,
            "mape": 0.2,
            "log_mae": 0.2,
            "coverage90": 0.9,
            "log_mae_gain": 0.0,
        }
    ]
    path = tmp_path / "curve.csv"
    write_csv(path, rows)
    data = path.read_bytes()
    assert b"\r" not in data and data.startswith(b"method,labels")


def test_running_median_clean_ignores_echoed_untouched_labels():
    from kalori.sim.run_learning_curve import RunningMedianClean

    x = np.zeros(14)
    rm = RunningMedianClean(PRIORS)
    rm.update(0, x, 100.0, "slider_untouched")  # kendi tahminimizin yankısı
    rm.update(0, x, 300.0, "slider_moved")
    assert rm.posterior(0, x)["mean_g"] == pytest.approx(300.0)
    assert rm.posterior(0, x)["n_user_labels"] == 2  # kova sayacı etiket türünden bağımsız (eşleştirme)


def test_methods_without_their_own_interval_report_nan_coverage():
    results = {name: [run_method(name, PRIORS, u, POOL, 30, features) for u in USERS] for name in METHODS}
    rows = curve_table(results)
    for r in rows:
        if r["method"] in ("running_median", "running_median_clean"):
            assert np.isnan(r["coverage90"])
        else:
            assert np.isfinite(r["coverage90"])


def test_label_counts_match_across_methods_so_buckets_pair_up():
    runs = {name: run_method(name, PRIORS, USERS[1], POOL, 30, features) for name in METHODS}
    assert len({tuple(r.n_labels for r in recs) for recs in runs.values()}) == 1


def test_paired_gain_sign_is_positive_when_the_first_method_is_better():
    from kalori.sim.personal import Record

    good = [[Record(0, 0, 100.0, 100.0, 80.0, 120.0)] * 2, [Record(0, 0, 100.0, 105.0, 80.0, 120.0)] * 2]
    bad = [[Record(0, 0, 100.0, 200.0, 80.0, 120.0)] * 2, [Record(0, 0, 100.0, 210.0, 80.0, 120.0)] * 2]
    mean, low, high = paired_gain({"a": good, "b": bad}, "a", "b", bucket=(0, None))
    assert mean > 0 and low > 0 and users_in_bucket({"a": good, "b": bad}, (0, None)) == 2


def test_users_in_bucket_counts_only_users_with_data():
    results = {name: [run_method(name, PRIORS, u, POOL, 12, features) for u in USERS] for name in METHODS}
    n = users_in_bucket(results, (10, None))
    assert 0 <= n <= len(USERS)
    assert n == users_in_bucket({k: v for k, v in results.items() if k == "personal"}, (10, None))


def test_default_update_noise_matches_the_explicit_resid_variant_numerically():
    x = np.zeros(14)
    a, b = PersonalGramModel(PRIORS), PersonalGramModel(PRIORS, update_noise="resid")
    for m in (a, b):
        for g in (150.0, 320.0, 90.0):
            m.update(1, x, g, "slider_moved")
    assert a.posterior(1, x) == b.posterior(1, x)


def test_the_shipped_priors_have_no_beta_so_class_median_equals_the_general_model():
    from kalori.sim.personal import load_assets

    priors, _, _ = load_assets()
    assert all(not p.beta.any() for p in priors)  # aksi halde class_median x'i yok saydığı için adil taban olmaz


def test_write_csv_rejects_empty_rows(tmp_path):
    with pytest.raises(ValueError):
        write_csv(tmp_path / "x.csv", [])


def _portion(image_id, emb=(1.0, 0.0, 0.0, 0.0), grams=300.0):
    return Portion(0, grams, GEOMETRY, np.array(emb), image_id)


def test_the_same_image_never_finds_its_own_earlier_label_in_the_knn_memory():
    model = KnnPersonal(PRIORS, min_records=1)
    first = _portion(image_id=5)
    x = features(first)
    model.update_for(first, x, 300.0, "weighed")
    assert model.posterior_for(first, x)["knn_mean_g"] is None  # aynı görüntü tekrarı: dışlanır
    other = _portion(image_id=6)  # aynı embedding ama başka görüntü: komşu olabilir
    assert model.posterior_for(other, x)["knn_mean_g"] == pytest.approx(300.0)


def test_a_meal_without_a_plate_queries_the_memory_without_area():
    from kalori.m3_personal.model import knn_area

    assert knn_area(GEOMETRY) == -1.0
    assert knn_area({**GEOMETRY, "plate_found": False}) is None
    assert knn_area({**GEOMETRY, "log_area_ratio": float("nan")}) is None
    assert knn_area({**GEOMETRY, "log_area_ratio": None}) is None


def test_knn_methods_are_part_of_the_experiment_and_pair_with_the_others():
    assert {"personal", "personal_class", "personal_knn", "personal_knn_all"} <= set(METHODS)
    assert not {"personal_resid", "personal_resid_knn"} & set(METHODS)  # resid artık varsayılan
    runs = {name: run_method(name, PRIORS, USERS[2], POOL, 30, features) for name in METHODS}
    assert len({tuple(r.n_labels for r in recs) for recs in runs.values()}) == 1


def test_the_knn_model_refuses_portions_without_an_image_id_instead_of_leaking_silently():
    model = KnnPersonal(PRIORS)
    anonymous = Portion(0, 300.0, GEOMETRY, np.ones(4))
    with pytest.raises(ValueError):
        model.posterior_for(anonymous, features(anonymous))
    with pytest.raises(ValueError):
        model.update_for(anonymous, features(anonymous), 300.0, "weighed")


def test_when_every_meal_repeats_the_same_image_knn_never_engages_so_it_equals_plain_personal():
    one_image = [Portion(c, 200.0, GEOMETRY, np.random.default_rng(c).normal(size=4), c) for c in (0, 1, 2)]
    with_knn = run_method("personal_knn", PRIORS, USERS[0], one_image, 25, features)
    without = run_method("personal", PRIORS, USERS[0], one_image, 25, features)
    assert [r.predicted_g for r in with_knn] == [r.predicted_g for r in without]  # sızıntı olsaydı farklı olurdu


def test_knn_changes_predictions_when_images_differ():
    with_knn = run_method("personal_knn", PRIORS, USERS[0], POOL, 30, features)
    without = run_method("personal", PRIORS, USERS[0], POOL, 30, features)
    assert [r.predicted_g for r in with_knn] != [r.predicted_g for r in without]


def test_the_all_arm_uses_knn_from_the_first_record_and_the_shipped_arm_waits():
    from kalori.sim.run_learning_curve import KnnPersonal

    first, other = _portion(image_id=1), _portion(image_id=2)
    x = features(first)
    for name, min_records, expected_none in (("personal_knn", 3, True), ("personal_knn_all", 1, False)):
        model = KnnPersonal(PRIORS, **({"min_records": 1} if name == "personal_knn_all" else {}))
        assert model.min_records == min_records
        model.update_for(first, x, 300.0, "weighed")
        assert (model.posterior_for(other, x)["knn_mean_g"] is None) == expected_none
