import numpy as np
import pandas as pd
import pytest
from made_up import House

from tampered_aps import own_files
from tampered_aps.own_files import AT_MAP_PLACES, Columns

XY = Columns()


@pytest.fixture(scope="module")
def house():
    return House(side=7, step=3.0, aps=12, seed=5)


@pytest.fixture
def files(house, tmp_path):
    """Files of a map with 8 scans at 49 places, and of 10 scans at these places. The last scan has
    one AP 35 dB louder."""

    def table(scans):
        return pd.DataFrame(scans.dbm, columns=scans.aps)

    whole = house.scans(8, quietest=-90)
    table(whole).assign(x=whole.xy[:, 0], y=whole.xy[:, 1]).to_csv(
        tmp_path / "map.csv", index=False
    )
    scans = table(house.scans(1, np.arange(0, 50, 5), quietest=-90))
    scans.iloc[9, int(np.nanargmin(scans.iloc[9]))] += 35
    scans.to_csv(tmp_path / "scans.csv", index=False)
    return tmp_path / "map.csv", tmp_path / "scans.csv", scans


def rewrite(path, function):
    function(pd.read_csv(path)).to_csv(path, index=False)


def test_the_raised_ap_is_named(files, house):
    map_file, scans_file, scans = files
    report = own_files.check(map_file, scans_file, XY, AT_MAP_PLACES)
    assert report.table["scan"].tolist() == list(range(1, 11))
    raised = scans.columns[(scans.iloc[9] - house.level[45]).abs().argmax()]
    assert raised in report.table["suspicious"][9].split()
    away = report.table[["x", "y"]].to_numpy() - house.xy[np.arange(0, 50, 5)]
    assert np.hypot(*away.T).mean() < 1.5
    text = str(report)
    assert f"{report.false_alarms} of {report.held_out} held-out scans were flagged" in text
    assert "one map against itself. Expect more with another phone or months later" in text


def test_the_share_on_the_map_leaves_places_out_unless_told(files):
    new, seen = (
        own_files.check(*files[:2], XY, r) for r in (own_files.AT_NEW_PLACES, AT_MAP_PLACES)
    )
    assert (
        new.held_out == 16 * 8 and seen.held_out == 49 * 4
    )  # a third of the places, half of the scans


def test_floors_columns_and_a_number_for_not_heard(files):
    map_file, scans_file, _ = files
    named = Columns("east", "north", "level", 100)

    def rename(table):
        table = table.rename(columns={"x": "east", "y": "north"})
        return table.fillna(100)

    before = own_files.check(map_file, scans_file, XY).table
    rewrite(map_file, lambda t: rename(t).assign(level="ground"))
    rewrite(scans_file, rename)
    after = own_files.check(map_file, scans_file, named).table
    assert set(after["floor"]) == {"ground"}
    pd.testing.assert_frame_equal(after.drop(columns="floor"), before)


def test_floors_are_ordered_by_number():
    where = pd.DataFrame({"x": 0.0, "y": 0.0, "f": [10, 2, -1, 10]})
    scans = own_files.as_scans(pd.DataFrame({"a": [-50.0] * 4}), where, Columns(floor="f"))
    assert scans.storey.tolist() == [3, 2, 1, 3] and scans.floor.tolist() == ["10", "2", "-1", "10"]


def test_scans_with_few_aps_are_left_out_and_unknown_aps_named(files):
    map_file, scans_file, _ = files

    def thin_out(table):
        table.iloc[0, 3:] = np.nan
        return table.assign(cafe=-60)

    rewrite(scans_file, thin_out)
    report = own_files.check(map_file, scans_file, XY)
    assert np.isnan(report.table["x"][0]) and report.table["aps"][0] <= 3
    assert report.ignored == ["cafe"]
    text = str(report)
    assert (
        "1 scans hear fewer than 5 APs" in text and "1 APs of the scans are not on the map" in text
    )


@pytest.mark.parametrize(
    "which, spoil, message",
    [
        (0, lambda t: t.drop(columns="y"), "no column y"),
        (0, lambda t: t.assign(x=t["x"].where(t.index != 4)), "row 5 has no full position"),
        (
            0,
            lambda t: t.assign(ap00=100),
            r"ap00 is 100 in row 1, which no phone reports in dBm \(392 such",
        ),
        (
            0,
            lambda t: t.assign(ap00=t["ap00"].where(t.index != 6, 0)),
            "ap00 is 0 in row 7, .*pass it as --unheard",
        ),
        (0, lambda t: t.assign(level=1), "If level is not an AP, name it with --x, --y or --floor"),
        (0, lambda t: t.assign(note="ok"), "column note is neither an AP nor"),
        (0, lambda t: t.query("x == 0 and y < 15"), "at least 6 places"),
        (0, lambda t: t.assign(**{ap: np.nan for ap in t if ap[:2] == "ap"}), "at least 6 places"),
        (0, lambda t: t.assign(x=t["x"] / 1e5, y=t["y"] / 1e5), "less than a metre. Are they degr"),
        (1, lambda t: t.rename(columns=str.upper), "have no AP in common"),
        (1, lambda t: t - 100, "no phone reports in dBm"),
    ],
)
def test_files_that_do_not_fit_are_refused(files, which, spoil, message):
    rewrite(files[which], spoil)
    with pytest.raises(ValueError, match=message):
        own_files.check(*files[:2], XY)


def test_equal_names_and_rows_that_are_too_long_are_refused(files):
    """pandas reads both without a word. It numbers the equal names, and moves every level to the AP
    before if the rows end with a comma."""
    path = files[1]
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0].replace("ap02", "ap01"), *lines[1:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one column is called ap01"):
        own_files.check(*files[:2], XY)
    path.write_text("\n".join([lines[0], *(f"{x}," for x in lines[1:])]), encoding="utf-8")
    with pytest.raises(ValueError, match="the rows have more cells than the header"):
        own_files.check(*files[:2], XY)


def some_places(table, places, scans):
    each = table.groupby(["x", "y"], as_index=False).head(scans)
    return each[each.groupby(["x", "y"]).ngroup() < places]


def test_a_map_that_is_too_small_to_find_anything_is_refused(files):
    """With n reference values p is at least 1 / (n + 1), and one AP among 12 needs 0.05 / 12.
    Both halves need as many: 12 places with 4 scans give about 190 values, but 96 in a half."""
    rewrite(files[0], lambda t: some_places(t, 12, 4))
    with pytest.raises(ValueError, match="too few held-out readings .9. in the smaller half."):
        own_files.check(*files[:2], XY)


@pytest.mark.parametrize("relation", [own_files.AT_NEW_PLACES, AT_MAP_PLACES])
def test_a_map_with_one_scan_per_place_is_refused(files, relation):
    """No place has a spread then, all are alike, and every scan would be put in their middle."""
    rewrite(files[0], lambda t: some_places(t, 49, 1))
    with pytest.raises(ValueError, match="a single scan at 49 of 49 places. The check needs sev"):
        own_files.check(*files[:2], XY, relation)


def test_some_places_with_one_scan_are_reported(files):
    rewrite(files[0], lambda t: t.drop(index=range(1, 8)))
    assert "a single scan at 1 of 49 places" in str(own_files.check(*files[:2], XY))


def test_a_number_for_not_heard_that_looks_like_a_level_is_suspected(files):
    """-100 dBm could be a reading, so this is only said."""
    map_file, scans_file, _ = files
    for file in (map_file, scans_file):
        rewrite(file, lambda t: t.assign(ap00=t["ap00"].where(t.index != 0)))
    assert "Every AP is heard" not in str(own_files.check(map_file, scans_file, XY))
    rewrite(scans_file, lambda t: t.fillna(-100))
    text = str(own_files.check(map_file, scans_file, XY))
    assert f"Every AP is heard in every scan of {scans_file}." in text
    assert f"every scan of {map_file}" not in text


def test_a_scan_that_fits_nowhere_gets_no_position(files):
    map_file, scans_file, scans = files
    rewrite(scans_file, lambda t: t.assign(**{ap: np.where(t.index == 0, -1, t[ap]) for ap in t}))
    report = own_files.check(map_file, scans_file, XY)
    first = report.table.iloc[0]
    assert first["suspicious"].split() == list(scans.columns)
    assert np.isnan(first["x"]) and np.isnan(first["y"])
    text = str(report)
    assert "of 10 scans have suspicious APs" in text
    assert "1 scans fit nowhere: every AP is suspicious" in text and "were left out" not in text
