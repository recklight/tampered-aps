import numpy as np
import pytest
from made_up import House

from tampered_aps.locators import trained
from tampered_aps.locators.trained import Nets, Trees, train, with_copies
from tampered_aps.radiomap import scaled


@pytest.fixture(scope="module")
def house():
    return House(side=4, step=6.0, floors=("1", "2"), seed=2)


@pytest.fixture(scope="module")
def scans(house):
    return house.scans(12)


def fit(model, scans, training="clean"):
    known = np.ones(len(scans.aps), dtype=bool)
    return train(model, scans.dbm, scans.floor, scans.xy, known, training)


def test_copies_lose_a_fifth_of_the_aps_and_change_nothing_else(scans):
    dbm, floor, xy = with_copies(scans.dbm, scans.floor, scans.xy, "dropped")
    n = len(scans)
    assert len(dbm) == len(floor) == len(xy) == 6 * n
    np.testing.assert_array_equal(dbm[:n], scans.dbm)
    copies = dbm[n:].reshape(5, n, -1)
    kept = ~np.isnan(copies)
    assert (kept <= scans.heard).all()
    np.testing.assert_allclose(kept.sum() / (5 * scans.heard.sum()), 0.8, atol=0.02)
    np.testing.assert_array_equal(copies[kept], np.broadcast_to(scans.dbm, copies.shape)[kept])
    np.testing.assert_array_equal(xy[n : 2 * n], scans.xy)


def test_shifted_copies_move_one_to_five_aps_by_one_step(scans):
    dbm = with_copies(scans.dbm, scans.floor, scans.xy, "shifted")[0]
    n = len(scans)
    seen = set()
    for copy in dbm[n:].reshape(5, n, -1):
        for before, after in zip(scans.dbm, copy):
            moved = (before != after) & ~np.isnan(before)
            assert not (~np.isnan(after) & np.isnan(before)).any()
            if moved.any():
                step = (after - before)[moved]
                inside = step[after[moved] < -10]
                assert len(np.unique(inside[~np.isnan(inside)])) <= 1
                assert 1 <= moved.sum() <= 5 and moved.sum() + 2 <= (~np.isnan(before)).sum()
                seen.add(int(moved.sum()))
    assert seen == {1, 2, 3, 4, 5}


def test_the_copies_are_those_of_my_results():
    scan = np.array([[-50.0, -60, -70, -80, -40, np.nan]])
    dropped, shifted = (
        with_copies(scan, np.array(["1"]), np.zeros((1, 2)), training)[0][1:]
        for training in ("dropped", "shifted")
    )
    lost = [[2, 3], [], [1, 3], [2, 3], []]
    assert [np.flatnonzero(np.isnan(copy[:5])).tolist() for copy in dropped] == lost
    moved = [[0] * 5, [10, 10, 10, 0, 0], [0] * 5, [0] * 5, [20, 20, 0, 20, 0]]
    assert (shifted - scan)[:, :5].tolist() == moved


def test_training_on_the_scans_alone_adds_nothing(scans):
    assert len(with_copies(scans.dbm, scans.floor, scans.xy, "clean")[0]) == len(scans)
    with pytest.raises(ValueError, match="there are clean, dropped, shifted"):
        with_copies(scans.dbm, scans.floor, scans.xy, "noisy")


def test_the_first_trees_of_a_fit_are_the_fit_with_fewer_trees(scans):
    large, small = fit(Trees(7, 30), scans), fit(Trees(7, 10), scans)
    levels = scaled(scans.dbm, np.ones(len(scans.aps), dtype=bool))
    for a, b in zip(large.predict(levels, trees=10), small.predict(levels)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("model", [Trees(15, 60), Nets()], ids=["trees", "nets"])
def test_trained_models_locate_new_scans(model, scans, house):
    fresh = house.scans(2)
    fit(model, scans)
    floor, xy = model.predict(scaled(fresh.dbm, np.ones(len(scans.aps), dtype=bool)))
    assert (floor == fresh.floor).mean() > 0.95
    assert np.hypot(*(xy - fresh.xy).T).mean() < 4  # the places are 6 m apart


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_the_nets_are_averaged(scans):
    one_floor = scans.pick(scans.floor == "1")
    model = fit(Nets(), one_floor)
    assert model.which_floor is None  # nothing to choose from
    levels = scaled(one_floor.dbm, np.ones(len(scans.aps), dtype=bool))
    nets, middle, spread = model.where[0]
    assert len(nets) == len(trained.NET_SEEDS) == 3
    mean = np.mean([net.predict(levels) for net in nets], axis=0)
    np.testing.assert_allclose(model.predict(levels)[1], mean * spread + middle)
