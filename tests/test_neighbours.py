import numpy as np
import pytest

from tampered_aps.locators.neighbours import Neighbours, Sfknn

NONE = np.nan


def fitted(levels, floor, xy, **settings):
    model = Neighbours(**settings)
    return model.fit(np.array(levels, float), np.array(floor), np.array(xy, float))


def test_the_floor_by_votes_then_a_weighted_mean_on_it():
    levels = [[0.0], [0.1], [0.3], [0.05]]
    model = fitted(levels, ["1", "1", "1", "2"], [[0, 0], [2, 0], [8, 0], [100, 0]], k=3)
    floor, xy = model.predict(np.array([[0.05 + 1e-3]]))
    assert floor.tolist() == ["1"]
    weight = 1 / np.array([0.051, 0.049, 0.249])
    np.testing.assert_allclose(xy[0], [weight @ [0, 2, 8] / weight.sum(), 0])


def test_the_nearest_of_the_tied_floors_wins():
    model = fitted(
        [[0.0], [0.2], [0.3], [0.5]], list("1221"), [[0, 0], [2, 0], [4, 0], [6, 0]], k=4
    )
    assert model.predict(np.array([[0.05], [0.24]]))[0].tolist() == ["1", "2"]


def test_equal_scans_share_all_the_weight():
    model = fitted([[0.5], [0.5], [0.6]], ["1"] * 3, [[0, 0], [2, 0], [90, 0]], k=3)
    np.testing.assert_allclose(model.predict(np.array([[0.5]]))[1], [[1, 0]])


def test_the_median_ignores_a_few_aps_and_those_not_heard():
    levels = np.array([[0.5, 0.5, 0.5, 0.5, 0.0], [0.7, 0.7, 0.7, 0.7, 0.9]])
    scan = np.array([[0.95, 0.5, 0.5, 0.5, 0.0]])
    xy = [[0, 0], [9, 0]]
    median = fitted(levels, ["1"] * 2, xy, k=1, median=True)
    np.testing.assert_allclose(next(median._distances(scan)), [[0, 0.2]])
    assert median.predict(scan)[1].tolist() == [[0, 0]]


def test_many_scans_in_parts_give_the_same(monkeypatch):
    random = np.random.default_rng(0)
    levels, scans = random.random((40, 5)), random.random((25, 5))
    model = fitted(levels, random.choice(["1", "2"], 40), random.random((40, 2)), k=5)
    whole = model.predict(scans)
    monkeypatch.setattr("tampered_aps.locators.neighbours.CELLS_AT_ONCE", 90)
    for a, b in zip(whole, model.predict(scans)):
        np.testing.assert_array_equal(a, b)
    assert [len(x) for x in model.predict(scans[:0])] == [0, 0]


@pytest.fixture
def corridor():
    """APs a and b at the two ends, 100 m apart, c in the middle, and d that no scan of the map
    hears."""
    x = np.array([0.0, 10, 20, 50, 80, 90, 100])
    dbm = np.array(
        [
            [-30, NONE, NONE, NONE],
            [-50, NONE, NONE, NONE],
            [-60, NONE, -70, NONE],
            [NONE, NONE, -40, NONE],
            [NONE, -60, -70, NONE],
            [NONE, -50, NONE, NONE],
            [NONE, -30, NONE, NONE],
        ]
    )
    return Sfknn().fit(dbm, np.full(7, "1"), np.column_stack([x, np.zeros(7)]))


def test_two_aps_out_of_each_others_reach_reject_the_scan(corridor):
    scans = np.array([[-50, NONE, -70, NONE], [-50, -50, NONE, NONE], [-50, NONE, NONE, -40]])
    rejected, _, xy = corridor.predict(scans)
    assert rejected.tolist() == [False, True, False]  # nothing is known about d
    assert np.isnan(xy[1]).all() and np.isfinite(xy[[0, 2]]).all()


@pytest.mark.parametrize("x, impossible", [(-8.0, False), (-9.5, True)])
def test_an_ap_sits_where_it_is_loud(x, impossible):
    """-40 dBm at 0 m and -50 dBm at 11 m put the first AP at 1 m, with a reach of 10 m. The second
    was heard at one place, so it reaches 0 m."""
    dbm = np.array([[-40.0, NONE], [-50.0, NONE], [NONE, -50.0]])
    model = Sfknn().fit(dbm, np.full(3, "1"), np.array([[0.0, 0], [11, 0], [x, 0]]))
    assert model.impossible.tolist() == [[False, impossible], [impossible, False]]


def test_sfknn_takes_four_neighbours_with_equal_weights():
    dbm = np.array([[-40.0], [-41], [-42], [-43], [-90]])
    xy = np.array([[0.0, 0], [4, 0], [8, 0], [12, 0], [500, 0]])
    model = Sfknn().fit(dbm, np.full(5, "1"), xy)
    np.testing.assert_allclose(model.predict(np.array([[-40.0]]))[2], [[6, 0]])
