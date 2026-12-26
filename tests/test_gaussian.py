from itertools import combinations

import numpy as np
import pytest
from made_up import a_map
from scipy import stats

from tampered_aps.locators import gaussian
from tampered_aps.locators.gaussian import PlaceModel, SubsetSums

NONE = np.nan


@pytest.fixture
def logs():
    return np.random.default_rng(1).normal(-4, 3, (5, 6))  # places x APs


def model_of(dbm, place, least_sd=1.0, **more):
    xy = np.column_stack([place, np.zeros(len(place))]).astype(float)
    return PlaceModel.of(
        np.array(dbm, dtype=float), place, xy, np.full(len(place), "1"), least_sd, **more
    )


def test_a_place_has_the_mean_and_sd_of_its_readings():
    model = model_of(
        [[-50, -60], [-54, NONE], [-58, NONE], [-70, -40], [-70, -44]], [0, 0, 0, 1, 1]
    )
    np.testing.assert_allclose(model.mean, [[-54, -110], [-70, -42]])  # one reading is not enough
    np.testing.assert_allclose(model.sd, [[4, 1], [1, np.sqrt(8)]])
    assert model.readings.tolist() == [[3, 1], [2, 2]]
    np.testing.assert_allclose(model.common_sd, np.sqrt((16 + 0 + 8) / 3))
    assert model_of([[-50.0], [-50.0]], [0, 0], least_sd=3.0).common_sd == 3.0


def test_the_variance_is_added_up_in_the_order_of_my_results():
    """Another order changes the last digit, and with it now and then what the check rejects."""
    random = np.random.default_rng(3)
    place = random.permutation(np.repeat(np.arange(4), 30))
    dbm = random.integers(-90, -40, (120, 5)).astype(float)
    model = model_of(dbm, place)
    for p in range(4):
        there = dbm[place == p]
        off = (there - there.sum(axis=0) / 30) ** 2
        np.testing.assert_array_equal(model.variance[p], np.add.reduceat(off, [0], axis=0)[0] / 29)


def test_the_mean_of_rarely_heard_aps_can_be_set():
    assert model_of([[-50.0]], [0], faintest=-100.0).mean.item() == -100


def test_densities_are_normal_and_only_of_the_aps_heard():
    model = model_of([[-50, -60, -70], [-54, -66, -70]], [0, 0])
    aps, logs = model.log_density(np.array([-49.0, NONE, -75.0]))
    assert aps.tolist() == [0, 2]
    expected = stats.norm.logpdf([-49, -75], model.mean[0, aps], model.sd[0, aps])
    np.testing.assert_allclose(logs[0], expected)


def test_the_recursion_adds_up_all_subsets(logs):
    sums = gaussian.log_subset_sums(logs, 6)
    for size in range(1, 7):
        by_hand = sum(np.exp(logs[:, list(s)].sum(axis=1)) for s in combinations(range(6), size))
        np.testing.assert_allclose(np.exp(sums[size]), by_hand)
    np.testing.assert_array_equal(gaussian.log_subset_sums(logs, 3), sums[:4])


def test_nothing_underflows_for_a_scan_that_fits_nowhere(logs):
    sums = SubsetSums(logs - 5000)
    np.testing.assert_allclose(sums.posterior(2), SubsetSums(logs).posterior(2), rtol=1e-6)


def test_m_0_is_the_product_and_m_n_minus_1_the_sum(logs):
    sums = SubsetSums(logs)
    product, added = np.exp(logs.sum(axis=1)), np.exp(logs).sum(axis=1)
    np.testing.assert_allclose(sums.posterior(0), product / product.sum())
    np.testing.assert_allclose(sums.posterior(5), added / added.sum())
    np.testing.assert_allclose(sums.peaks, [sums.posterior(m).max() for m in range(6)])


def test_m_is_where_the_peak_falls_most(logs):
    sums = SubsetSums(logs)
    fall = sums.peaks[:-1] - sums.peaks[1:]
    assert sums.estimate(np.inf) == fall.argmax() + 1
    assert sums.estimate(np.inf, by_ratio=True) == (sums.peaks[:-1] / sums.peaks[1:]).argmax() + 1
    fit = gaussian.best_fit(logs)
    np.testing.assert_allclose(fit, np.log10(np.exp(logs.sum(axis=1)).max()))
    assert sums.estimate(fit) == 0 and sums.estimate(fit + 1e-9) > 0
    assert SubsetSums(logs[:, :1]).estimate(np.inf) == 0  # one AP has to be left


def test_the_floor_comes_first_and_the_mean_stays_on_it():
    xy = np.array([[0.0, 0], [2, 0], [100, 0], [102, 0]])
    dbm = np.full((4, 1), -50.0)
    model = PlaceModel.of(dbm, np.arange(4), xy, np.array(["1", "1", "2", "2"]), 1.0)
    floor, at = model.answer(np.array([0.30, 0.15, 0.35, 0.20]))
    assert floor == "2"
    np.testing.assert_allclose(at, [(35 * 100 + 20 * 102) / 55, 0])
    assert model.answer(np.full(4, 0.25))[0] == "1"


def test_untampered_scans_are_located_and_ignoring_shifted_aps_helps():
    house, whole = a_map(each=10, side=6)
    model = whole.gaussians(2.0)
    scans = house.scans(1)
    shifted = scans.dbm.copy()
    for row in shifted:
        row[np.flatnonzero(~np.isnan(row))[:3]] += 25
    errors = {}
    for name, dbm, m in (("calm", scans.dbm, 0), ("plain", shifted, 0), ("told", shifted, 3)):
        found = [model.answer(SubsetSums(model.log_density(s)[1]).posterior(m))[1] for s in dbm]
        errors[name] = np.hypot(*(np.array(found) - scans.xy).T).mean()
    assert errors["calm"] < 1.5 and errors["told"] < errors["plain"] / 2


def test_the_middle_counts_every_place_once():
    place = np.array([0, 0, 0, 1, 2])
    xy = np.array([[0.0, 0], [0, 0], [0, 0], [4, 2], [50, 50]])
    floor, at = gaussian.middle_of_map(place, xy, np.array(["1", "1", "1", "1", "2"]))
    assert floor == "1" and at.tolist() == [2, 1]
