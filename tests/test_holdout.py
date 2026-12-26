import numpy as np
import pytest

from tampered_aps import holdout

PLACE = np.repeat(np.arange(9), 6)


def test_a_third_of_the_places_goes_with_all_scans_and_half_of_the_others():
    split = holdout.mock_test(PLACE, whole_places=True, half_the_scans=True)
    assert sorted([*split.map_rows, *split.test_rows]) == list(range(len(PLACE)))
    new = PLACE[split.test_rows[split.kind == "new"]]
    seen = PLACE[split.test_rows[split.kind == "seen"]]
    assert np.unique(new, return_counts=True)[1].tolist() == [6, 6, 6]
    assert np.unique(seen, return_counts=True)[1].tolist() == [3] * 6
    assert not np.isin(new, PLACE[split.map_rows]).any()


@pytest.mark.parametrize("whole, half, kinds", [(True, False, ["new"]), (False, True, ["seen"])])
def test_a_split_can_have_one_kind_only(whole, half, kinds):
    split = holdout.mock_test(PLACE, whole, half)
    assert np.unique(split.kind).tolist() == kinds
    assert len(split.test_rows) == (18 if whole else 27)


def test_the_seed_alone_decides():
    first, again = (holdout.mock_test(PLACE, True, True) for _ in range(2))
    np.testing.assert_array_equal(first.test_rows, again.test_rows)
    other = holdout.mock_test(PLACE, True, True, seed=1)
    assert not np.array_equal(first.test_rows, other.test_rows)


def test_the_splits_are_those_of_my_results():
    place = np.repeat([4, 5, 7], [5, 3, 4])
    kind = np.where(place == 5, "seen", "new")
    assert holdout.mock_test(place, True, True).test_rows.tolist() == [2, 4, 6, 8, 9, 10, 11]
    assert holdout.deal(np.arange(7), whole_places=True).tolist() == [0, 1, 0, 2, 1, 4, 3]
    spread = holdout.deal(place, whole_places=False)
    assert spread.tolist() == [3, 4, 0, 2, 1, 1, 2, 0, 2, 0, 1, 3]
    assert holdout.split_in_two(np.arange(6), np.full(6, "new")).tolist() == [1, 1, 0, 0, 1, 0]
    kept = holdout.thin(place, kind, {"seen": 2, "new": 3})
    assert np.flatnonzero(kept).tolist() == [2, 3, 4, 5, 7, 8, 10, 11]


def test_folds_take_whole_places_or_some_scans_of_each():
    whole = holdout.deal(PLACE, whole_places=True)
    assert all(len(set(whole[PLACE == p])) == 1 for p in range(9))
    assert np.bincount(whole).tolist() == [12, 12, 12, 12, 6]
    spread = holdout.deal(PLACE, whole_places=False)
    assert all(len(set(spread[PLACE == p])) == 5 for p in range(9))


def test_halves_share_no_place_and_every_kind_is_split():
    kind = np.where(PLACE < 4, "seen", "new")
    half = holdout.split_in_two(PLACE, kind)
    assert not set(PLACE[half == 0]) & set(PLACE[half == 1])
    assert [len(set(PLACE[(half == 0) & (kind == k)])) for k in ("seen", "new")] == [2, 2]


def test_places_are_thinned_to_the_size_of_their_kind():
    kind = np.where(PLACE < 4, "seen", "new")
    kept = holdout.thin(PLACE, kind, {"seen": 2, "new": 10})
    assert np.bincount(PLACE[kept]).tolist() == [2] * 4 + [6] * 5
    assert holdout.thin(PLACE, kind, {}).all()
