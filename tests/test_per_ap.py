import numpy as np
import pytest
from made_up import SEEN_PLACES, House, a_map

from tampered_aps.calibration import MapScans, Mock, collect_references, pooled
from tampered_aps.locators.gaussian import SubsetSums, product
from tampered_aps.locators.per_ap import PerApCheck, References, benjamini_hochberg, rarely_heard


@pytest.fixture(scope="module")
def calm():
    """Mock test, model and reference values of a map."""
    mock = Mock(a_map(each=8, side=7, aps=16)[1], SEEN_PLACES)
    model = mock.map.gaussians(2.0)
    return mock, model, collect_references(mock, model)


def test_p_counts_equal_values_as_at_least_as_far():
    references = References({"seen": np.array([1.0, 2, 2, 3])}, {"seen": 1.0})
    np.testing.assert_allclose(references.p(np.array([0, 2, 2.5, 9])), [1, 4 / 5, 2 / 5, 1 / 5])


def test_p_mixes_the_kinds_by_their_shares():
    values = {"seen": np.array([1.0]), "new": np.array([1.0, 5, 6])}
    p = References(values, {"seen": 0.25, "new": 0.75}).p(np.array([4.0]))
    np.testing.assert_allclose(p, 0.25 * 1 / 2 + 0.75 * 3 / 4)
    assert References(values, {"seen": 1.0, "new": 0.0}).p(np.array([4.0])).item() == 0.5
    with pytest.raises(ValueError, match="no reference values for new places"):
        References({"seen": np.ones(3)}, {"seen": 0.5, "new": 0.5})


def test_benjamini_hochberg_steps_up():
    p = np.array(
        [0.04, 0.001, 0.03, 0.9]
    )  # 0.03 alone is above 0.025 but 0.04 is not passed either
    assert benjamini_hochberg(p).tolist() == [False, True, False, False]
    p = np.array([0.037, 0.001, 0.036, 0.9])  # the third is below 0.0375 and takes the second along
    assert benjamini_hochberg(p).tolist() == [True, True, True, False]
    assert not benjamini_hochberg(np.array([0.5, 0.6])).any()


def test_a_shifted_ap_is_found_and_left_out():
    """Here every place hears every AP. Where some are heard now and then, the reference values
    have a long tail, and 30 dB can stay below it."""
    house = House(side=7, aps=12)
    mock = Mock(MapScans.of(house.scans(10, quietest=-200)), SEEN_PLACES)
    model = mock.map.gaussians(2.0)
    references, check = pooled(collect_references(mock, model), SEEN_PLACES), PerApCheck()
    found_it, errors = [], []
    for row, scan in enumerate(mock.test.dbm):
        scan = scan.copy()
        scan[row % 12] += 30
        found = check(model, scan, references)
        found_it.append(found.rejected[row % 12])
        errors.append(np.hypot(*(found.xy - mock.test.xy[row])))
    assert np.mean(found_it) > 0.95 and np.mean(errors) < 0.5


def test_false_alarms_are_rare_when_each_half_is_judged_by_the_other(calm):
    mock, model, halves = calm
    check, flagged = PerApCheck(), []
    for half in (0, 1):
        references = pooled([halves[1 - half]], SEEN_PLACES)
        for row in np.flatnonzero(mock.counts & (mock.half == half)):
            flagged.append(check(model, mock.test.dbm[row], references).rejected.any())
    assert np.mean(flagged) < 0.12


def test_the_second_round_tests_only_what_the_first_left(calm):
    mock, model, halves = calm
    references = pooled(halves, SEEN_PLACES)
    scan = mock.test.dbm[np.flatnonzero(mock.counts)[0]].copy()
    heard = np.flatnonzero(~np.isnan(scan))
    scan[heard[:2]] = [-15, -99]
    once, twice = (
        PerApCheck(rounds=1)(model, scan, references),
        PerApCheck()(model, scan, references),
    )
    assert once.rejected.any() and (twice.rejected >= once.rejected).all()
    np.testing.assert_array_equal(once.off, twice.off)
    left = np.flatnonzero(~once.rejected)
    again = PerApCheck().how_far(
        model, scan, once.aps[left], product(model.log_density(scan)[1][:, left])
    )
    expected = once.rejected.copy()
    expected[left] = benjamini_hochberg(references.p(again))
    np.testing.assert_array_equal(twice.rejected, expected)


def test_with_every_ap_rejected_all_places_weigh_the_same(calm):
    _, model, _ = calm
    references = References({"seen": np.full(10_000, 1e-9)}, {"seen": 1.0})
    scan = np.full(model.mean.shape[1], -20.0)
    found = PerApCheck()(model, scan, references)
    assert found.rejected.all()
    np.testing.assert_allclose(found.xy, model.xy.mean(axis=0))


def test_what_the_variants_change(calm):
    mock, model, _ = calm
    scan = mock.test.dbm[np.flatnonzero(mock.counts)[1]]
    aps, _, guess, off = PerApCheck().first_round(model, scan)
    gap = np.abs(scan[aps] - model.mean[:, aps])
    np.testing.assert_allclose(off, guess @ (gap / model.sd[:, aps]))
    best = PerApCheck(best_place_only=True).first_round(model, scan)[-1]
    np.testing.assert_allclose(best, (gap / model.sd[:, aps])[guess.argmax()])
    one_sd = PerApCheck(one_sd=True).first_round(model, scan)[-1]
    np.testing.assert_allclose(one_sd, guess @ gap / model.common_sd)
    references = References({"new": np.arange(99.0)}, {"new": 1.0})  # p = 0.05 at 95 and 0.04 at 96
    fixed = PerApCheck(fixed_p=True)._unlikely(np.array([95.0, 96.0]), references)
    assert fixed.tolist() == [False, True]


def test_the_guess_assumes_that_nearly_half_of_the_aps_are_off(calm):
    mock, model, _ = calm
    scan = mock.test.dbm[np.flatnonzero(mock.counts)[2]]
    _, logs, guess, _ = PerApCheck().first_round(model, scan)
    np.testing.assert_allclose(guess, SubsetSums(logs).posterior((logs.shape[1] - 1) // 2))


def test_rarely_heard_aps_are_marked(calm):
    mock, model, halves = calm
    references, check = pooled(halves, SEEN_PLACES), PerApCheck()
    scan = mock.test.dbm[np.flatnonzero(mock.counts)[3]]
    found = check(model, scan, references)
    share = found.guess @ (model.readings[:, found.aps] < 2)
    np.testing.assert_array_equal(rarely_heard(model, found), share >= 0.5)
