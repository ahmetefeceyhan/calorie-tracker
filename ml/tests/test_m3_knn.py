import numpy as np
import pytest

from kalori.m3_personal.knn import KnnMemory

E1, E2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def test_known_area_corrects_the_neighbours_grams():
    memory = KnnMemory()
    memory.add(0, E1, -1.0, 100.0)
    log_g, n = memory.query(0, E1, -0.5)
    assert n == 1 and np.exp(log_g) == pytest.approx(100.0 * np.exp(0.5))


@pytest.mark.parametrize(("stored", "asked"), [(None, -1.0), (-1.0, None), (None, None)])
def test_a_meal_without_a_plate_uses_the_neighbour_as_it_is(stored, asked):
    memory = KnnMemory()
    memory.add(0, E1, stored, 100.0)
    log_g, n = memory.query(0, E1, asked)
    assert n == 1 and np.exp(log_g) == pytest.approx(100.0)


def test_without_a_query_area_the_picture_decides():
    memory = KnnMemory(k=1)
    memory.add(0, E1, -3.0, 100.0)
    memory.add(0, E2, None, 300.0)
    assert np.exp(memory.query(0, E1, None)[0]) == pytest.approx(100.0)


def test_a_neighbour_with_unknown_area_does_not_beat_an_equal_one_with_matching_area():
    memory = KnnMemory(k=1)
    memory.add(0, E1, None, 300.0)
    memory.add(0, E1, -1.0, 100.0)
    assert np.exp(memory.query(0, E1, -1.0)[0]) == pytest.approx(100.0)
