import numpy as np
import pytest
from made_up import House

from tampered_aps.tampering import KINDS, Setting, can_take, tamper

NONE = np.nan


@pytest.fixture(scope="module")
def dbm():
    return House(aps=16).scans(6).dbm


def hit(dbm, kind, aps=2, db=None, seed=0, known=None):
    known = np.ones(dbm.shape[1], dtype=bool) if known is None else known
    return tamper(dbm, Setting(kind, aps, db), seed, known)


def test_names_of_the_settings():
    assert str(Setting("shift", 3, 20.0)) == "shift+20dB_3ap"
    assert str(Setting("shift", 1, -10.0)) == "shift-10dB_1ap"
    assert str(Setting("ghost", 5)) == "ghost_5ap"


def test_a_shift_moves_exactly_the_chosen_readings(dbm):
    before = dbm.copy()
    out = hit(dbm, "shift", 3, 10.0)
    np.testing.assert_array_equal(dbm, before)
    assert (out.touched.sum(axis=1) == 3 * out.able).all()
    np.testing.assert_allclose(out.dbm[out.touched], before[out.touched] + 10)
    np.testing.assert_array_equal(out.dbm[~out.touched], before[~out.touched])


def test_levels_stop_at_the_loudest_and_vanish_below_the_faintest():
    scan = np.array([[-15.0, -95.0, 0.0, -50.0, -50.0, -50.0, -50.0]])
    up, down = hit(scan, "shift", 5, 20.0), hit(scan, "shift", 5, -20.0)
    touched = up.touched[0]
    assert (up.dbm[0, touched] <= -10).all() and np.nanmin(down.dbm) >= -100
    everything = [hit(scan, "shift", 5, db, seed) for db in (20.0, -20.0) for seed in range(20)]
    for out in everything:
        assert out.capped == int(out.touched[0, 2] and out.dbm[0, 2] == -10)  # 0 dBm came down
        assert out.faded == np.isnan(out.dbm[0, 1])
    assert any(o.capped for o in everything) and any(o.faded for o in everything)


def test_one_seed_hits_the_same_aps_and_fewer_are_some_of_them(dbm):
    three = hit(dbm, "shift", 3, 20.0, seed=4)
    for kind in ("random", "silenced", "copied"):
        other = hit(dbm, kind, 3, seed=4)
        both = three.able & other.able
        np.testing.assert_array_equal(three.touched[both], other.touched[both])
    one = hit(dbm, "shift", 1, -20.0, seed=4)
    assert (one.touched[three.able] <= three.touched[three.able]).all()
    assert not np.array_equal(three.touched, hit(dbm, "shift", 3, 20.0, seed=5).touched)


def test_every_heard_ap_is_hit_about_as_often():
    scan = np.full((6000, 8), -50.0)
    scan[:, 6:] = NONE
    share = hit(scan, "silenced", 2).touched.mean(axis=0)
    np.testing.assert_allclose(share[:6], 1 / 3, atol=0.03)
    assert not share[6:].any()


@pytest.mark.parametrize("kind", KINDS)
def test_two_aps_have_to_be_left_alone(kind):
    db = 10.0 if kind == "shift" else None
    needed = 2 * 2 + 2 if kind == "copied" else 2 + 2
    scans = np.full((2, 12), NONE)
    scans[0, :needed], scans[1, : needed - 1] = -50.0, -50.0
    out = hit(scans, kind, 2, db)
    assert out.able.tolist() == [True, False]
    np.testing.assert_array_equal(out.dbm[1], scans[1])
    assert not out.touched[1].any()


def test_random_levels_lie_between_the_limits(dbm):
    out = hit(dbm, "random", 3)
    made_up = out.dbm[out.touched]
    assert made_up.min() >= -70 and made_up.max() <= -30 and np.ptp(made_up) > 30


def test_a_copy_is_up_to_10_db_louder_than_the_reading_it_replaces():
    scan = np.array([[-40.0, -50.0, -60.0, -70.0, -80.0]])
    out = hit(scan, "copied", 1)
    gone = np.isnan(out.dbm[0])
    assert gone.sum() == 1 and not out.touched[0, gone].any()
    more = out.dbm[out.touched] - scan[0, gone]
    assert 0 <= more <= 10


@pytest.mark.parametrize(
    "kind, first, third",
    [
        ("random", [-50, -60, -70, -35.704], [-55, -65, -75, -40.814]),
        ("copied", [-50, -60, NONE, -61.426], [NONE, -65, -75, -47.703]),
    ],
)
def test_the_random_levels_are_those_of_my_results(kind, first, third):
    """The scan in the middle cannot take part, but uses up its random numbers all the same."""
    scans = np.array([[-50.0, -60, -70, -80], [-50, -60, NONE, NONE], [-55, -65, -75, -85]])
    out = hit(scans, kind, 1)
    np.testing.assert_allclose(out.dbm, [first, scans[1], third], atol=5e-4)


def test_silenced_aps_are_gone(dbm):
    out = hit(dbm, "silenced", 2)
    assert np.isnan(out.dbm[out.touched]).all() and out.faded == 0


def test_ghosts_are_aps_of_the_map_that_the_scan_did_not_hear():
    known = np.array([True] * 7 + [False] * 3)
    scan = np.full((50, 10), NONE)
    scan[:, :4] = -60.0
    out = hit(scan, "ghost", 2, known=known)
    assert out.able.all() and not out.touched[:, :4].any() and not out.touched[:, 7:].any()
    assert (np.isfinite(out.dbm).sum(axis=1) == 6).all()
    assert not can_take(scan, Setting("ghost", 4), known).any()  # only three are left


@pytest.mark.parametrize("setting", [("louder", 1, None), ("shift", 1, None), ("random", 1, 10.0)])
def test_unknown_settings_are_refused(setting):
    with pytest.raises(ValueError, match="no such tampering"):
        hit(np.full((1, 5), -50.0), *setting)
