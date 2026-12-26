import numpy as np
import pytest
from scipy import stats

from tampered_aps.study import bootstrap
from tampered_aps.study.bootstrap import Interval, PlaceDraws, decisive

RANDOM = np.random.default_rng(8)
DRAWS = bootstrap.DRAWS  # before the tests take fewer


def extent(interval):
    return interval.upper - interval.lower


@pytest.fixture(autouse=True)
def fewer_draws(monkeypatch):
    monkeypatch.setattr(bootstrap, "DRAWS", 5000)


def some(places=30, each=4, kinds=1):
    place = np.repeat(np.arange(places), each)
    kind = np.where(place % 3 < kinds - 1, "seen", "new")
    values = RANDOM.normal(0, 1, (len(place), 2)) + RANDOM.normal(0, 2, places)[place][:, None]
    return place, kind, values


def test_the_estimate_is_the_mean_over_scans_and_a_draw_takes_whole_places():
    place = np.array([0, 0, 0, 1])
    values = np.array([[1.0], [1], [1], [5]])
    found = PlaceDraws(place, np.full(4, "all")).mean(values)[0]
    assert found.estimate == 2
    # draws of two places give 1, 5 or the mean of all four scans
    assert (found.lower, found.upper) == (1, 5)


def test_bootstrap_and_t_agree_for_many_places():
    place, kind, values = some(400, 3)
    places = PlaceDraws(place, kind)
    by_draws, by_t = places.mean(values)[0], places.mean_t(values, 0.95)[0]
    np.testing.assert_allclose(extent(by_draws), extent(by_t), rtol=0.06)


def test_t_with_equal_places_is_the_t_interval_of_their_means():
    place, kind, values = some(12, 5)
    means = values[:, 0].reshape(12, 5).mean(axis=1)
    found = PlaceDraws(place, kind).mean_t(values, 0.9)[0]
    expected = stats.t.interval(0.9, 11, means.mean(), stats.sem(means))
    np.testing.assert_allclose(found, (means.mean(), *expected))


def test_t_with_two_kinds_by_hand():
    """The kinds have the means 3 and 4 and weigh 0.4 and 0.6. How far the sums of their places are
    off, in units of the mean number of scans, is -2 and 2, and -2, -1 and 3. That makes 8 / 1 / 2
    and 14 / 2 / 3 for the squared errors of the two means."""
    place = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 4])
    kind = np.where(place < 2, "seen", "new")
    values = np.array([0.0, 2, 4, 6, 0, 3, 3, 6, 6, 6])[:, None]
    half = stats.t.ppf(0.975, 3) * np.sqrt(0.4**2 * 4 + 0.6**2 * 7 / 3)  # five places, two means
    found = PlaceDraws(place, kind).mean_t(values, 0.95)[0]
    np.testing.assert_allclose(found, (3.6, 3.6 - half, 3.6 + half))
    half = stats.t.ppf(0.975, 3) * np.sqrt(0.9**2 * 4 + 0.1**2 * 7 / 3)
    found = PlaceDraws(place, kind, {"seen": 0.9, "new": 0.1}).mean_t(values, 0.95)[0]
    np.testing.assert_allclose(found, (3.1, 3.1 - half, 3.1 + half))


def test_the_draws_are_those_of_my_results():
    """The second row of a block comes from the same call as the first, and row 2,000 starts the
    second block, after the turn of the other kind."""
    assert (DRAWS, bootstrap.SEED, bootstrap.BLOCK) == (100_000, 20261205, 2_000)
    assert bootstrap.FAMILY_LEVEL == 1 - 0.05 / 12
    drawn = bootstrap._drawn((2, 3), 2_001)
    assert drawn[[0, 1, 2_000]].tolist() == [[1, 1, 2, 0, 1], [1, 1, 1, 1, 1], [0, 2, 2, 1, 0]]


def test_kinds_weigh_what_they_are_told():
    place, kind, values = some(30, 4, kinds=2)
    seen, new = (values[kind == k, 0].mean() for k in ("seen", "new"))
    shares = {"seen": 0.9, "new": 0.1}
    np.testing.assert_allclose(
        PlaceDraws(place, kind, shares).mean(values)[0].estimate, 0.9 * seen + 0.1 * new
    )
    np.testing.assert_allclose(
        PlaceDraws(place, kind).mean(values)[0].estimate, values[:, 0].mean()
    )


def test_a_kind_without_scans_leaves_its_weight_to_the_other():
    place, _, values = some()
    kind = np.full(len(place), "new")
    alone = PlaceDraws(place, kind, {"seen": 0.4, "new": 0.6}).mean(values)
    assert alone == PlaceDraws(place, kind).mean(values)


def test_kinds_are_drawn_apart():
    """Within each kind all values are equal, so nothing can vary unless a draw mixes the kinds."""
    place = np.arange(20)
    kind = np.where(place < 5, "seen", "new")
    values = np.where(kind == "seen", 1.0, 0.0)[:, None]
    assert extent(PlaceDraws(place, kind).mean(values)[0]) == pytest.approx(0, abs=1e-12)


def test_all_columns_get_the_same_draws():
    place, kind, values = some()
    a, b = PlaceDraws(place, kind).mean(np.column_stack([values[:, 0], 3 * values[:, 0]]))
    np.testing.assert_allclose(np.array(a) * 3, b)


def test_ratio_and_quantiles_by_hand():
    place, kind, values = some(9, 3)
    above, below = np.abs(values), np.abs(values) + 1
    places = PlaceDraws(place, kind)
    drawn = np.concatenate(list(places.in_turns()))
    a, b = places.totals(above), places.totals(below)
    ends = np.quantile((drawn @ a[:, 0]) / (drawn @ b[:, 0]), [0.025, 0.975])
    np.testing.assert_allclose(
        places.ratio(above, below)[0], (above[:, 0].sum() / below[:, 0].sum(), *ends)
    )

    middle = places.quantiles(values, (0.5, 0.9))[1]
    for share, found in zip((0.5, 0.9), middle):
        each = []
        for draw in drawn.astype(int):
            sample = np.sort(np.repeat(values[:, 1], draw[place]))
            each.append(sample[int(np.ceil(share * len(sample) - 1e-9)) - 1])
        whole = np.sort(values[:, 1])[int(np.ceil(share * 27)) - 1]
        np.testing.assert_allclose(found, (whole, *np.quantile(each, [0.025, 0.975])))


def test_no_interval_from_a_single_place():
    places = PlaceDraws(np.array([0, 0, 1]), np.array(["a", "a", "b"]))
    for found in (*places.mean(np.ones((3, 1))), *places.ratio(np.ones((3, 1)), np.ones((3, 1)))):
        assert found.estimate == 1 and np.isnan(found.lower)
    assert np.isnan(places.quantiles(np.ones((3, 1)), (0.5,))[0][0].upper)


def test_the_expected_half_width_shrinks_with_the_root_of_the_places():
    place, kind, values = some(50, 4)
    places = PlaceDraws(place, kind)
    now, later = (places.expected_half_width(values, {"new": n}) for n in (50, 5000))
    np.testing.assert_allclose(now / later, 10, rtol=0.12)  # t has more degrees of freedom later
    at = bootstrap.FAMILY_LEVEL
    widths = [extent(i) / 2 for i in (places.mean(values, at)[0], places.mean_t(values, at)[0])]
    np.testing.assert_allclose(now[0], max(widths))


def test_the_wider_interval_decides_and_the_first_on_a_tie():
    a, b = Interval(0, -1, 1), Interval(0, -1, 1.5)
    assert decisive(a, b) is b and decisive(b, a) is b
    same = Interval(5, -1, 1)
    assert decisive(a, same) is a
