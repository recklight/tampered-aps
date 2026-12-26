"""The tables of the second study."""

import numpy as np
import pandas as pd
import pytest

from tampered_aps.study import bootstrap, scoring_untouched
from tampered_aps.study.predicting import PLANNED, map_without, month_part
from tampered_aps.study.scoring import AnswerReader
from tampered_aps.study.scoring_untouched import (
    COST,
    DETECTORS,
    FLAGGED,
    UNDER,
    UNDER_GHOSTS,
    Detections,
    due_to_each_phone,
    next_to,
)


@pytest.fixture(scope="module")
def table(studies):
    return studies.of_second["months_and_phones"]


@pytest.fixture(scope="module")
def by_month(studies):
    second = studies.second
    results, of_main, ghosts = AnswerReader(second), AnswerReader(studies.main), second.for_sfknn
    out = {1: Detections(of_main, "uji_library", PLANNED, ghosts)}
    return out | {m: Detections(results, "uji_library", month_part(m), ghosts) for m in (2, 3, 25)}


def pick(rows, /, **where):
    for column, value in where.items():
        rows = rows[rows[column] == value]
    return rows


def test_every_month_and_phone_has_its_rows(table):
    months = pick(table, table="months", group="all", method="check", quantity=FLAGGED)
    assert months["scans_of"].tolist() == [
        "S3, month 1",
        "S3, month 2",
        "S3, month 3",
        "S3, month 25",
        "A5, month 25",
    ]
    assert set(pick(table, table="months")["quantity"]) >= {
        FLAGGED,
        UNDER,
        UNDER_GHOSTS,
        COST,
        "APs flagged",
    }
    np.testing.assert_allclose(
        months["estimate"], months["count"].astype(float) / months["of"].astype(float)
    )


def test_shares_and_costs_scan_by_scan(studies, table):
    second = studies.second
    jobs = [
        j
        for s in second.stages()
        for j in s
        if (j.survey, j.variant) == ("uji_library", "month-03")
    ]
    calm = second.answers(next(j for j in jobs if j.setting is None))
    tested = second.tested("uji_library", "month-03")
    rows = calm["rows"]
    on = tested.heard[rows] >= 5
    head = {"table": "months", "scans_of": "S3, month 3", "group": "all"}

    def estimate(method, quantity):
        return pick(table, **head, method=method, quantity=quantity)["estimate"].item()

    np.testing.assert_allclose(estimate("check", FLAGGED), (calm["check.count"][on] > 0).mean())
    np.testing.assert_allclose(estimate("sfknn", FLAGGED), (calm["sfknn.floor"][on] == -1).mean())
    test = tested.scans
    storey = tested.storeys

    def off(name):
        away = np.hypot(*(calm[f"{name}.xy"] - test.xy[rows]).T)
        return away + 3 * np.abs(storey[calm[f"{name}.floor"]] - test.storey[rows])

    np.testing.assert_allclose(
        estimate("subset", COST), (off("subset") - off("product"))[on].mean()
    )
    shifted = [second.answers(j) for j in jobs if j.setting == second.main]
    flags = np.concatenate([a["subset.count"] > 0 for a in shifted])
    np.testing.assert_allclose(estimate("subset", UNDER), flags.mean())
    heard = pick(table, **head, method="scans", quantity="APs heard, median")["estimate"].item()
    assert heard == np.median(tested.heard[tested.heard >= 5])


def test_a_difference_compares_places_that_both_have(by_month, table):
    first, last = by_month[1], by_month[25]
    s3 = last.phone == "S3"
    places = sorted(set(first.place[first.counts]) & set(last.place[last.counts & s3]))
    change = {"seen": [], "new": []}
    for place in places:
        a = first.values["check", FLAGGED][first.counts & (first.place == place)].mean()
        b = last.values["check", FLAGGED][last.counts & s3 & (last.place == place)].mean()
        change[first.kind[first.place == place][0]].append(b - a)
    share = 48 * 24 / 3120
    expected = share * np.mean(change["seen"]) + (1 - share) * np.mean(change["new"])
    row = pick(
        table,
        table="differences",
        scans_of="S3, month 25 minus month 1",
        method="check",
        quantity=FLAGGED,
    )
    np.testing.assert_allclose(row["estimate"].item(), expected)
    assert row["places"].item() == len(places)


def test_the_months_next_to_each_other(table):
    rows = pick(table, scans_of="S3, a month minus the one before", method="check")
    assert rows["quantity"].tolist() == [
        f"{FLAGGED}, {w}" for w in ("smallest", "median", "largest")
    ]
    assert rows["estimate"].is_monotonic_increasing and (rows["note"] == "2 differences").all()


def test_the_phone_is_held_against_the_months():
    steps = [-0.1, 0.0, 0.2]
    assert next_to(0.2, steps, 3).startswith("within") and next_to(0.21, steps, 3).startswith(
        "outside"
    )
    assert next_to(0.5, steps, 24) == "only 3 of the 24 differences between months to compare with"
    assert next_to(np.nan, steps, 3) == ""


def test_a_month_without_answers_is_no_step(by_month, studies, monkeypatch):
    """The other months still have their steps, and nothing is said about the phone."""
    for month in (3, 25):
        nothing = np.full(len(by_month[month].place), np.nan)
        monkeypatch.setitem(by_month[month].values, ("check", FLAGGED), nothing)
    months = scoring_untouched.Months(by_month, studies.second.relation("uji_library"))
    lines = scoring_untouched.RowsOfDetectors()
    monkeypatch.setattr(
        months, "_at_the_mix_of_month_1", lambda *_: (scoring_untouched.NOTHING, [], "")
    )
    months.between_months(lines, 1)
    table = pd.DataFrame(lines, columns=scoring_untouched.COLUMNS)
    steps = pick(table, scans_of="S3, a month minus the one before", method="check")
    assert (steps["note"] == "1 differences").all() and np.isfinite(steps["estimate"]).all()
    phone = pick(table, scans_of="month 25, A5 minus S3", method="check", quantity=FLAGGED)
    assert phone["estimate"].isna().all() and (phone["note"] == "").all()


def test_the_same_mix_of_aps_on_both_sides(by_month, studies, monkeypatch):
    """Where a detector flags by the number of APs heard alone, there is nothing left to
    compare."""
    monkeypatch.setattr(bootstrap, "DRAWS", 200)
    months = scoring_untouched.Months(by_month, studies.second.relation("uji_library"))
    np.testing.assert_allclose(months.mix.sum(), 1)
    for batch in by_month.values():
        depends = np.array([0.1, 0.2, 0.5, 0.9])[months.which_quarter(batch.heard)]
        monkeypatch.setitem(batch.values, ("check", FLAGGED), depends)
    last = by_month[25]
    sides = (by_month[1], by_month[1].phone == "S3"), (last, last.phone == "S3")
    found, places, note = months._at_the_mix_of_month_1(*sides, "check")
    np.testing.assert_allclose(found, 0, atol=1e-12)
    assert len(places) > 5 and "of the draws another group is empty" in note


def test_the_share_of_a_phone_comes_back():
    random = np.random.default_rng(6)
    row, column, own = random.random((3, 5))
    table = row[:, None] + column + np.diag(own)
    np.testing.assert_allclose(due_to_each_phone(table), own)
    many = random.random((7, 5, 5))
    off = many[:, ~np.eye(5, dtype=bool)].mean(axis=1)
    diagonal = np.einsum("nii->n", many) / 5
    np.testing.assert_allclose(due_to_each_phone(many).mean(axis=1), diagonal - off)


def test_every_phone_on_every_map(studies, table):
    rows = pick(table, table="phones left out", method="check", quantity=FLAGGED)
    cells = rows[rows["scans_of"].str.contains("map without")]
    assert len(cells) == 25 and len(rows) == 25 + 5 + 3
    second = studies.second
    batch = Detections(
        AnswerReader(second),
        "tuji_phones",
        map_without("S20"),
        second.for_sfknn,
        second.limited_to("tuji_phones"),
    )
    on = batch.counts & (batch.phone == "POCO")
    cell = pick(cells, scans_of="POCO, map without S20")
    np.testing.assert_allclose(cell["estimate"].item(), batch.values["check", FLAGGED][on].mean())
    maps = studies.of_second["maps_without_a_phone"]
    assert set(maps["map_without"]) == {"A12", "POCO", "S20", "S7", "tabS7"}


def test_few_falsely_flagged_places_give_no_mean(table):
    rows = pick(table, quantity=f"{COST} of the flagged scans")
    few = rows["places"] < 10
    assert few.any() and rows[few]["estimate"].isna().all()
    assert (rows[few]["note"] == "fewer than 10 places").all() and (rows[~few]["note"] == "").all()


def test_phones_that_the_map_has_and_others(studies, table):
    rows = pick(table, table="phones of the map", method="check", quantity=FLAGGED)
    assert rows["scans_of"].tolist() == ["phones the map has", "phones the map does not have"]
    assert (
        rows["of"].astype(int).sum()
        == (studies.main.tested("uji_buildings", PLANNED).heard >= 5).sum()
    )


def test_days_since_the_map(studies):
    days = studies.of_second["days"].set_index("scans_of")
    assert days.loc["S3, month 1", "days_after_the_map"] == 26
    assert days.loc["A5, month 25", ["first_day", "last_day"]].tolist() == ["2018-07-13"] * 2


def test_the_figure_is_drawn(studies, tmp_path):
    scoring_untouched.draw_months(studies.of_second, tmp_path / "months.png")
    assert (tmp_path / "months.png").stat().st_size > 20_000


def test_detectors_are_the_three_of_the_plan():
    assert DETECTORS == ("check", "subset", "sfknn")
