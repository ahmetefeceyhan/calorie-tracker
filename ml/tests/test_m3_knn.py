import numpy as np
import pytest

from kalori.m3_personal.knn import MAX_AREA_SHIFT, KnnMemory, combine

E1, E2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def test_known_area_corrects_the_neighbours_grams():
    memory = KnnMemory(min_records=1)
    memory.add(0, E1, -1.0, 100.0)
    log_g, n = memory.query(0, E1, -0.5)
    assert n == 1 and np.exp(log_g) == pytest.approx(100.0 * np.exp(0.5))


@pytest.mark.parametrize(("stored", "asked"), [(None, -1.0), (-1.0, None), (None, None)])
def test_a_meal_without_a_plate_uses_the_neighbour_as_it_is(stored, asked):
    memory = KnnMemory(min_records=1)
    memory.add(0, E1, stored, 100.0)
    log_g, n = memory.query(0, E1, asked)
    assert n == 1 and np.exp(log_g) == pytest.approx(100.0)


def test_without_a_query_area_the_picture_decides():
    memory = KnnMemory(k=1, min_records=1)
    memory.add(0, E1, -3.0, 100.0)
    memory.add(0, E2, None, 300.0)
    assert np.exp(memory.query(0, E1, None)[0]) == pytest.approx(100.0)


def test_a_neighbour_with_unknown_area_does_not_beat_an_equal_one_with_matching_area():
    memory = KnnMemory(k=1, min_records=1)
    memory.add(0, E1, None, 300.0)
    memory.add(0, E1, -1.0, 100.0)
    assert np.exp(memory.query(0, E1, -1.0)[0]) == pytest.approx(100.0)


def test_neighbours_from_the_excluded_image_are_ignored():
    memory = KnnMemory(k=3, min_records=1)
    memory.add(0, E1, -1.0, 100.0, key=7)
    assert memory.query(0, E1, -1.0, exclude_key=7) is None
    memory.add(0, E1, -1.0, 200.0, key=8)
    log_g, n = memory.query(0, E1, -1.0, exclude_key=7)
    assert n == 1 and np.exp(log_g) == pytest.approx(200.0)
    assert memory.query(0, E1, -1.0)[1] == 2  # dışlama verilmezse (uygulama) hepsi kullanılır


def test_memory_keeps_only_the_latest_items_per_class():
    memory = KnnMemory(k=1, max_per_class=3, min_records=1)
    for i, g in enumerate((100.0, 110.0, 120.0, 130.0)):
        memory.add(0, E1, None, g, key=i)
    assert [round(float(np.exp(m[2]))) for m in memory.items[0]] == [110, 120, 130]


def test_state_round_trip_gives_identical_queries():
    memory = KnnMemory(k=2, min_records=1)
    memory.add(0, np.array([0.6, 0.8]), -1.0, 150.0)
    memory.add(0, E2, None, 90.0)
    memory.add(1, E1, -0.5, 300.0)
    restored = KnnMemory.from_state(memory.to_state(), k=2, min_records=1)
    probe = np.array([0.8, 0.6])
    assert restored.query(0, probe, -0.9) == memory.query(0, probe, -0.9)
    assert restored.query(1, probe, None) == memory.query(1, probe, None)
    assert restored.query(2, probe, None) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"items": [[0, [1.0, 0.0], None, float("nan")]]},
        {"items": [[0, [0.0, 0.0], None, 1.0]]},
        {"items": [[0, [1.0], None, 1.0, 5]]},
        {"items": "x"},
        {},
    ],
)
def test_bad_memory_state_is_rejected(bad):
    with pytest.raises(ValueError):
        KnnMemory.from_state(bad)


def test_area_correction_is_capped_so_a_bogus_plate_detection_cannot_explode_the_estimate():
    memory = KnnMemory(k=1, min_records=1)
    memory.add(0, E1, -11.0, 100.0)  # sahte tabak tespiti: log alan oranı −11
    log_g, _ = memory.query(0, E1, -1.0)
    assert np.exp(log_g) == pytest.approx(100.0 * np.exp(MAX_AREA_SHIFT))
    log_g, _ = memory.query(0, E1, -20.0)
    assert np.exp(log_g) == pytest.approx(100.0 * np.exp(-MAX_AREA_SHIFT))


def test_a_far_area_neighbour_stays_far_even_though_its_correction_is_capped():
    memory = KnnMemory(k=1, min_records=1)
    memory.add(0, E1, -8.0, 100.0)  # alan çok uzak
    memory.add(0, E1, -1.2, 300.0)  # alan yakın
    assert np.exp(memory.query(0, E1, -1.0)[0]) == pytest.approx(300.0 * np.exp(0.2))


@pytest.mark.parametrize("emb", [np.zeros(2), np.array([np.nan, 1.0]), np.array([1.0, 0.0, 0.0])])
def test_an_invalid_or_mismatched_query_embedding_finds_no_neighbour(emb):
    memory = KnnMemory(min_records=1)
    memory.add(0, E1, None, 100.0)
    assert memory.query(0, emb, None) is None


def test_add_rejects_non_finite_area_and_bad_grams_without_changing_the_memory():
    memory = KnnMemory(min_records=1)
    for bad in ((E1, float("nan"), 100.0), (E1, None, 0.0), (np.zeros(2), None, 100.0), (E1, float("inf"), 100.0)):
        with pytest.raises(ValueError):
            memory.add(0, bad[0], bad[1], bad[2])
    assert memory.items == {}


def test_combine_weights_by_inverse_variance():
    # post std .3 (var .09), n=2 → v_knn = .06/2 + .02 = .05
    w = (1 / 0.09) / (1 / 0.09 + 1 / 0.05)
    assert combine(5.0, 0.3, 6.0, 2) == pytest.approx(w * 5.0 + (1 - w) * 6.0)
    assert combine(5.0, 0.3, 6.0, 8) > combine(5.0, 0.3, 6.0, 1)  # daha çok komşu → k-NN'e daha çok güven
    assert combine(5.0, 3.0, 6.0, 2) > 5.9  # belirsiz posterior → k-NN baskın
    assert combine(5.0, 0.0, 6.0, 2) == 5.0  # sıfır std: posterior'a tam güven, bölme hatası yok


def test_state_round_trip_is_bit_identical_so_live_and_restored_memories_agree():
    memory = KnnMemory(k=3)
    rng = np.random.default_rng(5)
    for i in range(30):
        memory.add(i % 2, rng.normal(size=16), -1.0 + 0.05 * i, 100.0 + i)
    restored = KnnMemory.from_state(memory.to_state(), k=3)
    assert restored.to_state() == memory.to_state()
    probe = rng.normal(size=16)
    for c in (0, 1):
        assert restored.query(c, probe, -0.5) == memory.query(c, probe, -0.5)


def test_stored_embeddings_are_rounded_so_the_state_stays_small():
    memory = KnnMemory()
    memory.add(0, np.array([1.0, 2.0, 3.0]), None, 100.0)
    row = memory.to_state()["items"][0][1]
    assert all(round(v, 5) == v for v in row)


def test_tied_neighbours_are_picked_in_insertion_order():
    memory = KnnMemory(k=3)
    for g in (100.0, 110.0, 120.0, 130.0):
        memory.add(0, E1, None, g)
    log_g, n = memory.query(0, E1, None)
    assert n == 3 and np.exp(log_g) == pytest.approx(np.exp((np.log(100) + np.log(110) + np.log(120)) / 3))


def test_mixed_embedding_sizes_are_rejected():
    memory = KnnMemory()
    memory.add(0, E1, None, 100.0)
    with pytest.raises(ValueError):
        memory.add(1, np.array([1.0, 0.0, 0.0]), None, 100.0)


def test_fewer_than_min_records_gives_no_neighbour_estimate():  # G-011 (K-081): sınıfta <3 kayıt → yalnız Bayes
    memory = KnnMemory(k=3)
    memory.add(0, E1, None, 100.0)
    memory.add(0, E1, None, 110.0)
    assert memory.query(0, E1, None) is None
    memory.add(0, E1, None, 120.0)
    assert memory.query(0, E1, None)[1] == 3


def test_the_threshold_counts_records_left_after_excluding_the_same_image():
    memory = KnnMemory(k=3)
    for key, g in ((1, 100.0), (2, 110.0), (3, 120.0)):
        memory.add(0, E1, None, g, key)
    assert memory.query(0, E1, None, exclude_key=2) is None  # 2 kayıt kaldı
    assert memory.query(0, E1, None) is not None


def test_min_records_can_be_lowered_for_the_ablation_arm():
    memory = KnnMemory(k=3, min_records=1)
    memory.add(0, E1, None, 100.0)
    assert memory.query(0, E1, None) is not None


@pytest.mark.parametrize("kwargs", [{"min_records": 0}, {"min_records": 21}, {"k": 0}])
def test_the_constructor_rejects_settings_that_would_silently_disable_or_break_the_memory(kwargs):
    with pytest.raises(ValueError):
        KnnMemory(**kwargs)


def test_a_restored_two_record_memory_still_waits_for_the_threshold():
    memory = KnnMemory(min_records=1)
    memory.add(0, E1, None, 100.0)
    memory.add(0, E1, None, 110.0)
    restored = KnnMemory.from_state(memory.to_state())
    assert restored.query(0, E1, None) is None
    restored.add(0, E1, None, 120.0)
    assert restored.query(0, E1, None) is not None
