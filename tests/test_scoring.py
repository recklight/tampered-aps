"""The tables, compared with the stored answers worked out one scan at a time."""

import numpy as np
import pandas as pd
import pytest
from made_up import SEEN_PLACES

from tampered_aps.radiomap import Scans
from tampered_aps.study import scoring
from tampered_aps.study.bench import LEARNED, ToLocate
from tampered_aps.study.bootstrap import Interval, PlaceDraws
from tampered_aps.study.predicting import MOCK, PLANNED
from tampered_aps.study.scoring import (
    Evaluated,
    RowsOfMethods,
    verdict_on_difference,
    verdict_on_false_alarms,
)

NONE = np.nan
MAIN = "shift+20dB_3ap"


@pytest.fixture
def worked():
    """Four scans of three APs on two floors, of which three take part, and two seeds."""
    xy = np.array([[0.0, 0], [10, 0], [20, 0], [30, 0]])
    floor, storey = np.array(["a", "a", "b", "b"]), np.array([0, 0, 1, 1])
    dbm = np.full((4, 3), -50.0)
    scans = Scans(dbm, xy, floor, storey, ["x", "y", "z"])
    tested = ToLocate(scans, scans, SEEN_PLACES)
    both = []
    for right in (3.0, 9.0):
        both.append(
            {
                "rows": np.array([0, 2, 3]),
                "heard": np.array([3, 3, 2]),
                "tampered": np.array([1, 1, 0]),
                "tampered_scan": np.array([0, 2, 3]),
                "tampered_ap": np.array([0, 1, 2]),
                "capped": 1,
                "faded": 2,
                # right by 3 m or 9 m, then on the wrong floor, then no answer
                "check.floor": np.array([0, 0, -1]),
                "check.xy": np.array([[right, 0], [20, 4], [NONE, NONE]]),
                "check.count": np.array([1, 0, 2]),
                "check.rejected": np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=bool),
                "check.rare": np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=bool),
            }
        )
    both[1]["extra.floor"], both[1]["extra.xy"] = np.zeros(3, int), np.zeros((3, 2))
    return Evaluated(tested, both)


def test_errors_counts_and_floors_by_hand(worked):
    error = scoring.over_seeds(worked.error["check"])
    np.testing.assert_allclose(error, [6, NONE, 4 + 3, NONE])  # a floor is 3 m
    np.testing.assert_allclose(worked.right_floor["check"][0], [1, NONE, 0, NONE])
    np.testing.assert_allclose(worked.count["check"][1], [1, NONE, 0, 2])
    assert (worked.capped, worked.faded) == (2, 4)
    assert list(worked.error) == ["check"]  # `extra` has answers for one seed only


def test_a_setting_that_no_scan_can_take_is_not_a_missing_one(worked):
    nobody = {"rows": np.empty(0, dtype=int), "tampered": np.empty(0)}
    assert Evaluated(worked.tested, [nobody, nobody]).complete and worked.complete
    assert not Evaluated(worked.tested, [nobody, {}]).complete


def test_what_the_check_did_by_hand(worked):
    np.testing.assert_array_equal(worked.rejected, [2, 0, 0, 4])  # both seeds
    np.testing.assert_array_equal(worked.hit, [2, 0, 2, 2])
    np.testing.assert_array_equal(worked.caught, [2, 0, 0, 0])
    np.testing.assert_array_equal(worked.rare_rejected, [0, 0, 0, 2])
    np.testing.assert_array_equal(worked.none_left, [0, 0, 0, 2])
    assert worked.hears_rare.tolist() == [True, False, False, True]
    np.testing.assert_allclose(worked.suspects("check")[0], [1, NONE, 0, 1])


@pytest.mark.parametrize(
    "found, said",
    [
        (Interval(-0.2, -0.8, 0.4), "practically the same"),
        (Interval(-1.5, -2.0, -0.1), "first more accurate"),
        (Interval(1.5, 0.1, 2.9), "second more accurate"),
        (Interval(-1.0, -1.5, -0.5), "first more accurate"),  # exactly the margin is enough
        (Interval(1.0, 0.5, 1.5), "second more accurate"),
        (Interval(-0.8, -1.5, -0.1), "uncertain"),  # not 0, but smaller than the margin
        (Interval(-1.5, -3.5, 0.5), "uncertain"),
        (Interval(0.0, -1.0, 0.5), "uncertain"),
    ],
)
def test_verdicts_on_a_difference(found, said):
    assert verdict_on_difference(found, 1.0) == said


@pytest.mark.parametrize(
    "ends, said",
    [
        ((0.05, 0.10), "under"),
        ((0.05, 0.11), None),
        ((0.10, 0.20), None),
        ((0.11, 0.20), "not under"),
    ],
)
def test_verdicts_on_false_alarms(ends, said):
    expected = "uncertain" if said is None else f"{said} control"
    assert verdict_on_false_alarms(Interval(0.08, *ends), 0.10) == expected


def test_a_table_has_its_columns(studies):
    table = RowsOfMethods()
    table.enter(("a", "b", "c", "d"), "check", "error (m)", Interval(1, 0, 2), np.array([1, 1, 2]))
    assert table.as_table().iloc[0][["scans", "places", "upper"]].tolist() == [3, 2, 2]
    assert list(studies.tables["every_setting"].columns) == scoring.COLUMNS


def one_by_one(main, survey, setting, method):
    """Error per scan as the mean over the seeds, without any of the scoring."""
    test, scans = main.tested(survey, PLANNED), {}
    names = np.unique(test.floors)
    for stage in main.stages():
        for job in stage:
            if job.what != "answers" or (job.survey, job.variant, job.setting) != (
                survey,
                PLANNED,
                setting,
            ):
                continue
            found = main.answers(job)
            for i, row in enumerate(found["rows"]):
                if (code := found[f"{method}.floor"][i]) < 0:
                    continue
                here = np.flatnonzero(test.scans.floor == names[code])
                up = abs(test.scans.storey[row] - test.scans.storey[here[0]])
                error = np.hypot(*(test.scans.xy[row] - found[f"{method}.xy"][i])) + 3 * up
                scans.setdefault(row, []).append(error)
    return {row: np.mean(errors) for row, errors in scans.items()}, test


@pytest.mark.parametrize("method", ["check", "subset", LEARNED, "sfknn"])
def test_the_mean_error_is_that_of_the_answers(studies, method):
    table = studies.tables["every_setting"]
    table = table.query("survey == 'uji_library' and scans_of == 'all' and variant == 'as_planned'")
    for name, setting in ((MAIN, studies.main.main), ("untampered", None)):
        errors, test = one_by_one(studies.main, "uji_library", setting, method)
        if setting is None:
            errors = {row: e for row, e in errors.items() if test.heard[row] >= 5}
        row = table.query(
            "setting == @name and method == @method and quantity == 'error (m)'"
        ).iloc[0]
        assert row["scans"] == len(errors)
        np.testing.assert_allclose(row["estimate"], np.mean(list(errors.values())))
        assert row["lower"] < row["estimate"] < row["upper"]


def test_the_verdict_table(studies):
    table = studies.tables["comparisons"]
    counts = table.groupby(["survey", "variant"]).size()
    assert (counts == 3).all() and len(
        counts
    ) == 3 * 4 + 1  # three data sets, one with a fourth change
    row = table.query("survey == 'uji_library' and variant == 'as_planned'").iloc[0]
    first, test = one_by_one(studies.main, "uji_library", studies.main.main, "subset")
    second, _ = one_by_one(studies.main, "uji_library", studies.main.main, LEARNED)
    rows = [r for r in first if test.heard[r] >= 5]
    difference = np.array([first[r] - second[r] for r in rows])
    np.testing.assert_allclose(row["estimate"], difference.mean())
    level = scoring.FAMILY_LEVEL
    expected = PlaceDraws(test.place[rows], test.kind[rows]).mean_t(difference[:, None], level)[0]
    np.testing.assert_allclose(row[["t_lower", "t_upper"]].tolist(), expected[1:])
    ends = (
        row[["t_lower", "t_upper"]]
        if row["decides"] == "t"
        else row[["bootstrap_lower", "bootstrap_upper"]]
    )
    assert row["verdict"] == verdict_on_difference(Interval(row["estimate"], *ends), 0.9)
    assert table.query("quantity == 'false alarms'")["margin"].eq(0.1).all()


def test_changes_that_the_trees_do_not_see_reuse_their_answers(studies):
    table = studies.tables["comparisons"].set_index(["survey", "variant", "quantity"])["estimate"]
    first = one_by_one(studies.main, "uminho", studies.main.main, LEARNED)[0]
    jobs = [
        j
        for s in studies.main.stages()
        for j in s
        if j.variant == "least_sd_doubled" and j.survey == "uminho"
    ]
    assert not any(LEARNED in j.methods for j in jobs) and first
    assert np.isfinite(table["uminho", "least_sd_doubled", "subset minus learned"])


def test_the_parts_of_a_data_set_add_up(studies):
    table = studies.tables["every_setting"].query("quantity == 'error (m)' and method == 'check'")
    for survey, parts in (("uji_library", 2), ("uji_buildings", 2), ("uminho", 2)):
        here = table[
            (table["survey"] == survey)
            & (table["variant"] == PLANNED)
            & (table["setting"] == "untampered")
        ]
        whole = here[here["scans_of"] == "all"].iloc[0]
        part = here[here["scans_of"] != "all"]
        assert len(part) == parts and part["scans"].sum() == whole["scans"]
        np.testing.assert_allclose(
            np.average(part["estimate"], weights=part["scans"]), whole["estimate"]
        )


def test_false_alarms_by_aps_heard_add_up(studies):
    table = studies.tables["every_setting"].query("quantity == 'flagged' and method == 'check'")
    here = table.query(
        "survey == 'uji_library' and variant == 'as_planned' and setting == 'untampered'"
    )
    whole = here[here["scans_of"] == "all"].iloc[0]
    quarters = here[here["scans_of"].str.contains("quarter")]
    assert quarters["scans"].sum() == whole["scans"]
    np.testing.assert_allclose(
        np.average(quarters["estimate"], weights=quarters["scans"]), whole["estimate"]
    )
    rare = here[here["scans_of"].str.contains("rarely")]
    assert rare["scans"].sum() == whole["scans"]


def test_silenced_aps_cannot_be_found(studies):
    table = studies.tables["every_setting"].query("quantity == 'recall per AP'")
    silenced = table[table["setting"].str.startswith("silenced")]
    assert (silenced["estimate"] == 0).all() and (silenced["note"] == scoring.NOTHING_TO_TEST).all()
    others = table[~table["setting"].str.startswith("silenced")]
    assert (others["note"] == "").all() and others["estimate"].mean() > 0


def test_what_was_left_out_is_counted(studies):
    counts = studies.tables["what_took_part"].set_index(
        ["survey", "variant", "scans_of", "setting", "quantity"]
    )
    counts = counts["value"]
    main = studies.main
    tested = main.tested("uji_library", PLANNED)
    head = "uji_library", PLANNED, "all"
    assert counts[(*head, "before tampering", "scans")] == len(tested.place)
    assert (
        counts[(*head, "before tampering", "readings of unknown APs")] == tested.unknown.sum() > 0
    )
    assert counts[(*head, "before tampering", "APs unknown to the map")] == 1
    assert (*head, "shift+20dB_1ap", "tampered readings below -100 dBm") in counts
    took = counts[(*head, MAIN, "scans")]
    assert (
        took
        == (tested.heard >= 5).sum()
        == len(tested.place) - counts[(*head, MAIN, "scans left out")]
    )


def test_the_mock_test_gives_the_half_width_that_was_held_back(studies):
    counts = studies.tables["what_took_part"].query("variant == 'mock_test'")
    widths = counts[counts["quantity"].str.startswith("expected")]
    assert len(widths) == 3 and widths["value"].between(0, 1).all()


def test_missing_answers_are_named_and_give_no_result(studies, monkeypatch):
    main, answers = studies.main, studies.main.answers
    jobs = [j for s in main.stages() for j in s if (j.survey, j.setting) == ("uminho", main.main)]
    lost = next(j for j in jobs if j.variant == PLANNED)
    monkeypatch.setattr(main, "answers", lambda job: None if job == lost else answers(job))
    results = scoring.AnswerReader(main)
    found = results.evaluated(main.tested("uminho", PLANNED), "uminho", PLANNED, main.main)
    assert results.missing == [lost.stored_as] and "check" not in found.error
    untampered = results.evaluated(main.tested("uminho", PLANNED), "uminho", PLANNED, None)
    assert scoring.three_quantities(untampered, found, 1.8, 0.1) is None


def test_a_run_that_is_not_complete_counts_nothing_it_lacks(studies, monkeypatch):
    """A setting without all its seeds has no row, not one with zeros or half of the numbers."""
    main, answers = studies.main, studies.main.answers
    jobs = [j for s in main.stages() for j in s if (j.survey, j.variant) == ("uminho", PLANNED)]
    one_seed = next(j for j in jobs if str(j.setting) == "ghost_1ap" and j.seed == 1)
    mock = next(j for j in jobs if j.what == MOCK)
    monkeypatch.setattr(main, "answers", lambda j: None if j in (one_seed, mock) else answers(j))
    results, counts = scoring.AnswerReader(main), scoring.Counts()
    scoring.score_survey(results, "uminho", RowsOfMethods(), counts)
    assert sorted(results.missing) == sorted([one_seed.stored_as, mock.stored_as])
    planned = studies.tables["what_took_part"].query("survey == 'uminho'")
    lost = planned[(planned["setting"] == "ghost_1ap") | (planned["variant"] == MOCK)]
    assert len(lost) == 6 + 2 and len(counts) == len(planned) - len(lost)


def test_tables_are_written_as_csv(studies, tmp_path):
    scoring.write_tables(studies.tables, tmp_path / "deep" / "down")
    for name, table in studies.tables.items():
        path = tmp_path / "deep" / "down" / f"{name}.csv"
        assert b"\r" not in path.read_bytes()
        pd.testing.assert_frame_equal(
            pd.read_csv(path, keep_default_na=False)[["survey"]], table[["survey"]]
        )
