from itertools import combinations

import numpy as np

from tampered_aps.locators import hiding
from tampered_aps.locators.hiding import COPIES, locate_with_hidden, suspicion


def test_the_probability_counts_the_subsets_without_the_ap():
    logs = np.random.default_rng(3).normal(-3, 2, (4, 5))
    n, expected, total = 5, np.zeros(5), 0.0
    for m in range(n):
        subsets = list(combinations(range(n), n - m))
        weight = np.array([np.exp(logs[:, list(s)].sum(axis=1)) for s in subsets])
        weight /= weight.sum()  # subsets x places
        peak = weight.sum(axis=0).max()
        without = np.array([[ap not in s for ap in range(n)] for s in subsets])
        expected += peak * (weight.sum(axis=1) @ without)
        total += peak
    np.testing.assert_allclose(suspicion(logs), expected / total)


def test_the_probabilities_add_up_to_the_expected_m():
    logs = np.random.default_rng(4).normal(-3, 2, (6, 7))
    peaks = hiding.SubsetSums(logs).peaks
    np.testing.assert_allclose(suspicion(logs).sum(), peaks @ np.arange(7) / peaks.sum())


def test_floors_are_voted_on_and_a_tie_goes_to_the_whole_scan():
    xy = np.array([[0.0, 0], [2, 0], [9, 0]])
    floor, at = hiding._agree(np.array(["1", "1", "2"]), xy, "2", np.array([5.0, 5]))
    assert floor == "1" and at.tolist() == [1, 0]
    floor, at = hiding._agree(np.array(["1", "2"]), xy[1:], "2", np.array([5.0, 5]))
    assert floor == "2" and at.tolist() == [9, 0]
    floor, at = hiding._agree(np.array(["1", "2"]), xy[1:], "3", np.array([5.0, 5]))
    assert floor == "3" and at.tolist() == [5, 5]


def test_aps_are_hidden_with_their_probability():
    scans = np.array([[-50.0, np.nan, -60.0, -70.0]] * 200)
    seen = []

    def locate(copies):
        seen.append(copies)
        return np.full(len(copies), "1"), np.zeros((len(copies), 2))

    locate_with_hidden(scans, [np.array([0.0, 0.5, 1.0])] * 200, locate)
    copies = seen[0]
    assert len(copies) == 200 * COPIES and len(seen[1]) == 200
    gone = np.isnan(copies).mean(axis=0)
    assert gone[0] == 0 and gone[1] == 1 and gone[3] == 1 and abs(gone[2] - 0.5) < 0.03
    locate_with_hidden(scans, [np.array([0.0, 0.5, 1.0])] * 200, locate, even=True)
    np.testing.assert_allclose(np.isnan(seen[2]).mean(axis=0)[[0, 2, 3]], 0.5, atol=0.03)


def test_without_suspicion_the_answer_is_that_of_the_scan():
    scans = np.random.default_rng(0).uniform(-80, -40, (5, 3))

    def locate(copies):
        return np.where(copies[:, 0] > -60, "1", "2"), copies[:, :2]

    floor, xy = locate_with_hidden(scans, [np.zeros(3)] * 5, locate)
    np.testing.assert_array_equal(floor, locate(scans)[0])
    np.testing.assert_allclose(xy, scans[:, :2])
