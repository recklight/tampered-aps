import numpy as np
import pytest
from made_up import House

from tampered_aps import radiomap
from tampered_aps.radiomap import Scans

NONE = np.nan


def three_scans() -> Scans:
    dbm = np.array([[-40.0, NONE, -70.0], [NONE, NONE, NONE], [-55.0, -60.0, NONE]])
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0004, 0.0]])
    return Scans(dbm, xy, np.array(["2", "10", "2"]), np.array([0, 1, 0]), ["a", "b", "c"])


def test_scans_that_hear_nothing_are_dropped_and_counted():
    kept, empty = three_scans().without_empty()
    assert empty == 1 and kept.floor.tolist() == ["2", "2"]


def test_saving_and_loading_keeps_everything(tmp_path):
    scans = House().scans(2, phone=np.full(50, "S3"))
    scans.save(tmp_path / "scans.npz")
    back = Scans.load(tmp_path / "scans.npz")
    assert back.aps == scans.aps and back.group is None
    for name in ("dbm", "xy", "floor", "storey", "phone"):
        np.testing.assert_array_equal(getattr(back, name), getattr(scans, name))


def test_columns_are_matched_by_name_and_other_aps_are_only_counted():
    dbm, elsewhere = three_scans().on_columns(["c", "x", "a"])
    np.testing.assert_array_equal(dbm, [[-70, NONE, -40], [NONE] * 3, [NONE, NONE, -55]])
    assert elsewhere.tolist() == [[False], [False], [True]]  # b


def test_places_are_the_same_up_to_a_millimetre_and_differ_by_floor():
    scans = three_scans()
    assert radiomap.number_places(scans.floor, scans.xy).tolist() == [1, 0, 1]
    names = radiomap.name_places(scans.floor, scans.xy)
    assert names.tolist() == ["2|0.000|0.000", "10|1.000|0.000", "2|0.000|0.000"]
    assert radiomap.number_places(["1", "2"], np.zeros((2, 2))).tolist() == [0, 1]
    minus_zero = np.array([[-0.0001, 0.0], [0.0, 0.0]])
    assert radiomap.number_places(["1", "1"], minus_zero).tolist() == [0, 0]


def test_rows_of_a_place_come_in_their_order():
    groups = dict(radiomap.rows_by_place(np.array([3, 1, 3, 1, 1])))
    assert {k: v.tolist() for k, v in groups.items()} == {1: [1, 3, 4], 3: [0, 2]}


def test_storeys_of_floor_names():
    assert three_scans().storeys(np.array(["10", "2", "2"])).tolist() == [1, 0, 0]


def test_scaled_levels_run_from_zero_for_an_ap_that_was_not_heard():
    known = np.array([True, True, False])
    levels = radiomap.scaled(three_scans().dbm, known)
    np.testing.assert_allclose(levels[:, 0], [(110 - 40) / 80, 0, (110 - 55) / 80])
    assert levels.shape == (3, 2)


def test_aps_the_map_does_not_know_are_forgotten():
    dbm = radiomap.forget_unknown(three_scans().dbm, np.array([True, False, True]))
    assert np.isnan(dbm[:, 1]).all() and dbm[2, 0] == -55


def test_a_wrong_floor_costs_three_metres_each():
    error = radiomap.distance_with_floors([[0, 0], [3, 4]], [0, 3], [[3, 4], [3, 4]], [0, 1])
    assert error.tolist() == [5.0, 6.0]


@pytest.mark.parametrize("floors", [("1",), ("1", "2")])
def test_the_made_up_building_has_gaps(floors):
    """Most of the tests lean on it, and without APs that go missing they would check little."""
    heard = House(floors=floors).scans(4).heard
    assert 0.4 < heard.mean() < 0.95 and np.median(heard.sum(axis=1)) >= 5
