import json

import numpy as np
import pytest
from made_up import NEW_PLACES, SEEN_PLACES, House, a_map

from tampered_aps import calibration, holdout
from tampered_aps.calibration import Calibrated, MapScans, Mock, Relation
from tampered_aps.locators.gaussian import best_fit
from tampered_aps.locators.per_ap import PerApCheck
from tampered_aps.radiomap import Scans, forget_unknown
from tampered_aps.study import bootstrap
from tampered_aps.tampering import Setting

BOTH = Relation(0.25, True, True, {"seen": 2, "new": 3}, {"seen": 40, "new": 100})


@pytest.fixture(scope="module")
def whole():
    return a_map(each=8, side=5, aps=12, floors=("1", "2"))[1]


def test_shares_name_only_the_kinds_there_are():
    assert BOTH.shares == {"seen": 0.25, "new": 0.75}
    assert SEEN_PLACES.shares == {"seen": 1.0} and NEW_PLACES.shares == {"new": 1.0}


def test_the_mock_test_forgets_aps_that_only_it_hears():
    house = House(side=3, aps=5)
    scans = house.scans(4, quietest=-200)
    away = np.random.default_rng(0).permutation(9)[:3]  # as `holdout.mock_test` picks them
    scans.dbm[:, 4] = np.where(np.isin(np.repeat(np.arange(9), 4), away), -50.0, np.nan)
    mock = Mock(MapScans.of(scans), NEW_PLACES)
    assert not mock.map.known[4] and np.isnan(mock.test.dbm[:, 4]).all()
    assert not mock.counts.any()  # four APs are left, one too few


def test_mock_scans_are_thinned_per_kind(whole):
    mock = Mock(whole, BOTH)
    kept = mock.thinned()
    for kind, most in (("seen", 2), ("new", 3)):
        scans = np.bincount(mock.place[kept & (mock.kind == kind)])
        assert scans.max() <= most
    assert (kept <= mock.counts).all()


def test_the_least_sd_has_the_smallest_error_and_the_larger_wins_a_tie(whole, monkeypatch):
    mock = Mock(whole, SEEN_PLACES)
    best, errors = calibration.smallest_sd(mock)
    assert errors[best] == min(errors.values()) and set(errors) == set(calibration.LEAST_SDS)
    monkeypatch.setattr(Mock, "off_by", lambda *_: np.ones(3))
    assert calibration.smallest_sd(mock)[0] == 32.0


def test_sizes_are_chosen_by_error_and_the_first_wins_a_tie(whole, monkeypatch):
    monkeypatch.setattr(calibration, "LEAVES", (3, 7))
    monkeypatch.setattr(calibration, "TREES", (2, 6))
    mock = Mock(whole, SEEN_PLACES)
    best, errors = calibration.best_sizes(mock)
    assert set(best) == {
        f"{k}_{t}" for k in ("knn", "trees") for t in ("clean", "dropped", "shifted")
    }
    for name, setting in best.items():
        label = " ".join(f"{k}={v}" for k, v in setting.items())
        assert errors[name][label] == min(errors[name].values())
    monkeypatch.setattr(Mock, "off_by", lambda *_: np.ones(3))
    best = calibration.best_sizes(mock)[0]
    assert best["knn_clean"] == {"k": 1} and best["trees_clean"] == {"leaves": 3, "trees": 2}


def test_the_threshold_is_reached_by_ninety_percent():
    fits = {"seen": np.arange(20.0), "new": np.arange(20.0) - 5}
    assert calibration.reached_by_most({"seen": fits["seen"]}, {"seen": 1.0}) == 2  # 18 of 20
    mixed = calibration.reached_by_most(fits, {"seen": 0.4, "new": 0.6})
    reach = {
        t: 0.4 * np.mean(fits["seen"] >= t) + 0.6 * np.mean(fits["new"] >= t)
        for t in (mixed, mixed + 1)
    }
    assert reach[mixed] >= 0.9 - 1e-12 > reach[mixed + 1]


def test_fits_come_from_maps_without_the_scans(whole):
    fits = calibration.held_out_fits(whole, True, 2.0)
    fold = holdout.deal(whole.place, True)
    rest, scan = whole.pick(fold != 0), whole.scans.dbm[fold == 0][0]
    scan = forget_unknown(scan, rest.known)
    assert best_fit(rest.gaussians(2.0).log_density(scan)[1]) == pytest.approx(fits[0])
    own = calibration.threshold_from_own_scans(whole, whole.gaussians(2.0))
    assert own > calibration.subset_threshold(whole, NEW_PLACES, 2.0)


def test_reference_values_are_kept_by_half_and_kind(whole):
    mock = Mock(whole, BOTH)
    model = mock.map.gaussians(2.0)
    halves = calibration.collect_references(mock, model)
    for half in (0, 1):
        for kind in ("seen", "new"):
            rows = mock.counts & (mock.half == half) & (mock.kind == kind)
            assert len(halves[half][kind]) == mock.test.heard[rows].sum()
    row = np.flatnonzero(mock.counts & (mock.half == 0) & (mock.kind == "new"))[0]
    off = PerApCheck().first_round(model, mock.test.dbm[row])[-1]
    np.testing.assert_allclose(halves[0]["new"][: len(off)], off)
    together = calibration.pooled(halves, BOTH)
    assert len(together.values["seen"]) == sum(len(h["seen"]) for h in halves)


def test_squares_start_at_the_smallest_coordinate():
    xy = np.array([[10.0, 5], [11.1, 5], [11.2, 5], [13.6, 5], [10, 6.3]])
    assert calibration.squares(xy, 1.2).tolist() == [0, 0, 2, 3, 1]  # 3.6 m opens the fourth


def test_a_square_sits_at_the_mean_of_its_places():
    xy = np.array([[0.0, 0], [0, 0], [0, 0], [1, 0], [5, 0]])
    scans = Scans(np.full((5, 1), -50.0), xy, np.full(5, "1"), np.zeros(5, int), ["a"])
    model = MapScans.of(scans, np.array([0, 0, 0, 0, 1])).gaussians(1.0)
    assert model.xy.tolist() == [[0.5, 0], [5, 0]] and model.readings.tolist() == [[4], [1]]


def test_everything_together_is_saved_and_loaded(whole, tmp_path):
    found = calibration.calibrate(whole, BOTH)
    found.save(tmp_path / "maps" / "here")
    back = Calibrated.load(tmp_path / "maps" / "here")
    assert (back.least_sd, back.enough, back.facts) == (found.least_sd, found.enough, found.facts)
    for a, b in zip(back.halves, found.halves):
        for kind in ("seen", "new"):
            np.testing.assert_array_equal(a[kind], np.sort(b[kind]))
    text = json.loads((tmp_path / "maps" / "here.json").read_text(encoding="utf-8"))
    assert text["facts"]["mock_scans"] == int(Mock(whole, BOTH).counts.sum())
    with pytest.raises(FileNotFoundError, match="tampered-aps calibrate"):
        Calibrated.load(tmp_path / "elsewhere")


def test_other_means_for_rarely_heard_aps_reach_threshold_and_references(whole):
    planned, other = (calibration.calibrate(whole, NEW_PLACES, 2.0, f) for f in (-110.0, -100.0))
    assert planned.enough != other.enough and planned.faintest != other.faintest
    assert not np.array_equal(planned.halves[0]["new"], other.halves[0]["new"])


def test_only_half_widths_come_out_of_the_width_check(whole, monkeypatch):
    monkeypatch.setattr(bootstrap, "DRAWS", 2000)
    found = calibration.calibrate(whole, BOTH, 2.0)
    found.best = {"trees_dropped": {"leaves": 5, "trees": 10}}
    widths = calibration.expected_half_widths(whole, BOTH, found, Setting("shift", 3, 20.0), [0, 1])
    assert list(widths)[1:] == ["subset minus learned", "check minus subset", "false alarms"]
    assert all(0 < w < 5 for w in list(widths.values())[1:])
