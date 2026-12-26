"""What the runs store. The made-up data and the runs are in conftest.py."""

import shutil

import numpy as np
import pytest

from tampered_aps.calibration import Calibrated
from tampered_aps.locators.gaussian import SubsetSums
from tampered_aps.study import predicting, settings
from tampered_aps.study.bench import ALL, LEARNED, STORED
from tampered_aps.study.predicting import (
    BEFORE,
    MASKED,
    MOCK,
    PLANNED,
    Folders,
    Job,
    Tampered,
    Untouched,
    time_methods,
)
from tampered_aps.tampering import Setting, tamper


def job_for(study, survey, variant, setting=None, seed=0) -> Job:
    wanted = survey, variant, setting, seed
    jobs = [j for stage in study.stages() for j in stage if j.what == "answers"]
    return next(j for j in jobs if (j.survey, j.variant, j.setting, j.seed) == wanted)


def test_the_planned_work():
    """36 settings with 5 seeds and no tampering, for four data sets."""
    study = Tampered(Folders())
    jobs = [j for stage in study.stages() for j in stage]
    assert len({j.stored_as for j in jobs}) == len(jobs)
    planned = [j for j in jobs if (j.variant, j.what) == (PLANNED, "answers")]
    assert len(planned) == 4 * (36 * 5 + 1) and all(j.methods == ALL for j in planned)
    masked = {j.setting for j in jobs if j.variant == MASKED}
    assert len(masked) == 1 + 9 + 3  # untampered, all with 3 APs, and +20 dB on 1, 2 and 5
    strong = {j.survey for j in jobs if j.variant == "without_strong"}
    assert strong == {"uji_buildings"}
    second = [j for stage in Untouched(Folders()).stages() for j in stage if j.what == "answers"]
    assert len(second) == (24 + 5) * 11


def test_every_job_leaves_its_file(studies):
    for study in (studies.main, studies.second):
        for stage in study.stages():
            assert all((study.folder / job.stored_as).exists() for job in stage)
        assert not list(study.folder.rglob("unfinished_*"))


def test_a_stopped_run_does_only_what_is_missing(studies, tmp_path):
    folders = Folders(studies.folders.data, tmp_path, studies.folders.calibration)
    shutil.copytree(studies.second.folder, tmp_path / "untouched")
    study = Untouched(folders, studies.second.study)
    lost = [study.stages()[0][1], study.stages()[1][5], study.stages()[1][-1]]
    for job in lost:
        (study.folder / job.stored_as).unlink()
    before = {p: p.stat().st_mtime_ns for p in study.folder.rglob("*.*")}
    predicting.run(study)
    again = {p: p.stat().st_mtime_ns for p in study.folder.rglob("*.*")}
    changed = {p.relative_to(study.folder).as_posix() for p in again if again[p] != before.get(p)}
    assert changed == {job.stored_as for job in lost} | {lost[0].stored_as.replace("json", "npz")}
    for job in lost[1:]:
        first, second = studies.second.answers(job), study.answers(job)
        assert set(first) == set(second)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])


def test_a_folder_of_answers_keeps_to_one_calibration_and_one_set_of_packages(studies, tmp_path):
    """Otherwise the answers that are there already would count as those of the new settings."""
    folders = Folders(studies.folders.data, tmp_path / "runs", tmp_path / "calibration")
    shutil.copytree(studies.folders.calibration, folders.calibration)
    folders.runs.mkdir()
    shutil.copy(studies.folders.runs / "made_with.json", folders.runs)
    for study in (Tampered(folders, studies.main.study), Untouched(folders, studies.second.study)):
        predicting.refuse_a_mixture(folders.runs, study.made_with())
        fewer = type(study)(folders, study.study | {"seeds": [0]})
        with pytest.raises(ValueError, match=f"made with another {study.name}. Name a new folder"):
            predicting.run(fewer)

    library = folders.calibration / "uji_library.json"
    library.write_text(library.read_text(encoding="utf-8") + " ", encoding="utf-8")
    for study in (Tampered(folders, studies.main.study), Untouched(folders, studies.second.study)):
        with pytest.raises(ValueError, match="made with another uji_library.json. Name a new"):
            predicting.run(study)
    with pytest.raises(ValueError, match="made with another numpy"):
        predicting.refuse_a_mixture(folders.runs, predicting.versions() | {"numpy": "1.0"})
    assert sorted(p.name for p in folders.runs.iterdir()) == ["made_with.json"]


def test_other_data_stop_the_run(studies, tmp_path, monkeypatch):
    study = Tampered(Folders(tmp_path, tmp_path / "runs"))
    scans = studies.main.scans("uji_library", "map")
    monkeypatch.setattr(predicting.surveys, "read", lambda *_: scans)
    with pytest.raises(
        ValueError, match="uji_library, map: 216 scans at 18 places, not .8640, 48."
    ):
        study.read()
    assert not (tmp_path / "runs").exists()


def test_the_phones_have_to_be_the_expected_ones(studies):
    study = Untouched(Folders())
    late = studies.second.scans("uji_library", "month-25")
    with pytest.raises(ValueError, match="month-25, A5: 42 scans at 14 places, not .3120, 212."):
        study.refuse_other_data("uji_library", "month-25", late)
    with pytest.raises(ValueError, match="month-25: scans of S3, not S3, A5"):
        study.refuse_other_data("uji_library", "month-25", late.pick(late.phone == "S3"))
    with pytest.raises(ValueError, match="month-02: scans of A5, S3, not S3"):
        study.refuse_other_data("uji_library", "month-02", late)
    with pytest.raises(ValueError, match="not .6752, 1351."):
        study.refuse_other_data("tuji_phones", "map", studies.second.scans("tuji_phones", "map"))


def test_seen_places_are_those_of_the_map(studies):
    """The shares of the second study are 0.37 for them and 0.63 for the others."""
    tested = studies.second.tested("uji_library", "month-25")
    on_map = set(map(tuple, studies.main.scans("uji_library", "map").xy))
    is_seen = np.array([tuple(xy) in on_map for xy in tested.scans.xy])
    assert 0 < is_seen.sum() < len(is_seen)
    np.testing.assert_array_equal(tested.kind, np.where(is_seen, "seen", "new"))


def test_the_stored_tampering_can_be_repeated(studies):
    main = studies.main
    tested = main.tested("uji_library", PLANNED)
    job = job_for(main, "uji_library", PLANNED, main.main, 1)
    stored = main.answers(job)
    hit = tamper(tested.dbm, main.main, 1, tested.known)
    np.testing.assert_array_equal(stored["rows"], np.flatnonzero(hit.able))
    touched = np.zeros_like(hit.touched)
    touched[stored["tampered_scan"], stored["tampered_ap"]] = True
    np.testing.assert_array_equal(touched, hit.touched)
    still = (hit.touched & ~np.isnan(hit.dbm)).sum(axis=1)[stored["rows"]]
    np.testing.assert_array_equal(stored["tampered"], still)


def test_the_stored_answers_are_those_of_the_methods(studies):
    main = studies.main
    tested, bench = main.case("uji_library", PLANNED)
    stored = main.answers(job_for(main, "uji_library", PLANNED))
    scan = tested.dbm[stored["rows"][3]]
    sums = SubsetSums(bench.gaussians.log_density(scan)[1])
    m = sums.estimate(bench.calibrated.enough)
    assert stored["subset.count"][3] == m
    np.testing.assert_array_equal(
        stored["subset.xy"][3], bench.gaussians.answer(sums.posterior(m))[1]
    )
    found = bench.check(scan)
    np.testing.assert_array_equal(
        np.flatnonzero(stored["check.rejected"][3]), found.aps[found.rejected]
    )
    assert bench.floors[stored["check.floor"][3]] == found.floor
    rejected = found.rejected.sum()
    expected = bench.gaussians.answer(sums.posterior(min(rejected, sums.aps - 1)))[1]
    np.testing.assert_array_equal(stored["subset_check_count.xy"][3], expected)
    assert set(STORED) <= {name.split(".")[0] for name in stored}


def test_told_and_masked_know_what_they_should(studies):
    main = studies.main
    job = job_for(main, "uminho", PLANNED, main.main)
    stored, tested = main.answers(job), main.tested("uminho", PLANNED)
    bench = main.case("uminho", PLANNED)[1]
    dbm = predicting.tampering(tested, main.main, 0).dbm
    logs = bench.gaussians.log_density(dbm[0])[1]
    told = bench.gaussians.answer(SubsetSums(logs).posterior(stored["tampered"][0]))[1]
    np.testing.assert_array_equal(stored["subset_told.xy"][0], told)
    masked = main.answers(job_for(main, "uminho", MASKED, main.main))
    assert {n.split(".")[0] for n in masked if n.endswith("xy")} == {"masks", "masks_even"}


def test_the_changed_models_differ_in_what_they_say(studies):
    main, survey = studies.main, "uji_buildings"
    planned = Calibrated.load(studies.folders.calibration / survey)
    for variant in predicting.changed_models(main.study, survey):
        tested, bench = main.case(survey, variant)
        found = bench.calibrated
        change = main.study["changed_models"][variant]
        assert found.least_sd == planned.least_sd * change.get("least_sd_times", 1)
        assert found.faintest == change.get("faintest", -110)
        answers = main.answers(job_for(main, survey, variant))
        assert (f"{LEARNED}.xy" in answers) == (variant == "without_strong")
    whole = main.map_of(survey, "without_strong").scans
    assert np.nanmax(whole.dbm) < -20 <= np.nanmax(main.scans(survey, "map").dbm)
    assert np.nanmax(tested.dbm) < -20


def test_the_early_surveys_are_located_on_the_same_map(studies):
    main = studies.main
    tested = main.tested("uminho", BEFORE)
    assert set(tested.scans.group) == {"2019-02-19"}
    assert set(tested.kind) == {"all"}
    stored = main.answers(job_for(main, "uminho", BEFORE))
    assert {n.split(".")[0] for n in stored if "." in n} == {"subset", "check", LEARNED}


def test_the_mock_test_is_judged_across_the_halves(studies):
    main = studies.main
    mock = main.answers(Job("uji_library", PLANNED, MOCK))
    whole, relation = main.map_of("uji_library", PLANNED), main.relation("uji_library")
    split = predicting.Mock(whole, relation)
    rows = np.flatnonzero(split.counts)
    assert len(mock["place"]) == len(rows) and set(mock["kind"]) == {"seen", "new"}
    calibrated = Calibrated.load(studies.folders.calibration / "uji_library")
    model = split.map.gaussians(calibrated.least_sd)
    for i in (0, len(rows) - 1):
        other = predicting.pooled([calibrated.halves[1 - split.half[rows[i]]]], relation)
        found = predicting.CHECKS["check"](model, split.test.dbm[rows[i]], other)
        np.testing.assert_array_equal(
            np.flatnonzero(mock["check.rejected"][i]), found.aps[found.rejected]
        )


def test_a_later_month_uses_the_map_and_settings_of_month_1(studies):
    tested, bench = studies.second.case("uji_library", "month-25")
    first = Calibrated.load(studies.folders.calibration / "uji_library")
    assert (bench.calibrated.least_sd, bench.calibrated.enough) == (first.least_sd, first.enough)
    assert set(tested.scans.phone) == {"S3", "A5"}
    np.testing.assert_array_equal(bench.map.scans.dbm, studies.main.scans("uji_library", "map").dbm)


def test_the_five_maps_share_their_squares_and_the_tampering(studies):
    second = studies.second
    square = predicting.squares(second.scans("tuji_phones", "map").xy, 1.2)
    phone = second.scans("tuji_phones", "map").phone
    touched = []
    for lacks in ("A12", "S20"):
        variant = predicting.map_without(lacks)
        whole = second.map_of("tuji_phones", variant)
        assert lacks not in whole.scans.phone
        np.testing.assert_array_equal(whole.square, square[phone != lacks])
        stored = second.answers(job_for(second, "tuji_phones", variant, second.main, 1))
        touched.append(list(zip(stored["tampered_scan"], stored["tampered_ap"])))
    assert touched[0] == touched[1]
    usable = second.limited_to("tuji_phones")
    assert (
        not usable[-1] and usable[:-1].all()
    )  # on the map without the A12 nobody heard the last AP
    assert not any(ap == len(usable) - 1 for _, ap in touched[0])
    maps = [
        Calibrated.load(second.folder / f"tuji_phones/without_{p}/fitted/calibrated")
        for p in ("A12", "S20")
    ]
    assert maps[0].enough != maps[1].enough


def test_the_time_of_every_method_is_measured(studies, monkeypatch):
    monkeypatch.setattr(predicting, "TIMED_SCANS", 3)
    seconds = time_methods(studies.main, "uminho")
    assert set(seconds) == {*ALL, "masks", "masks_even"}
    assert all(wall > 0 and cpu >= 0 for wall, cpu in seconds.values())


def test_the_settings_are_those_of_the_plan():
    main, second = settings("tampering"), settings("untouched")
    assert Setting(*main["main"]) == Setting("shift", 3, 20.0)
    margins = {k: v["margin_m"] for k, v in main["surveys"].items()}
    assert margins == {"uji_library": 0.9, "uminho": 1.8, "dlu_library": 0.6, "uji_buildings": 1.45}
    assert main["false_alarm_limit"] == 0.1 and main["seeds"] == second["seeds"] == [0, 1, 2, 3, 4]
    share = main["surveys"]["uji_library"]["relation"]["seen_share"]
    np.testing.assert_allclose(share, 48 * 24 / (48 * 24 + 164 * 12))
    assert second["months"]["later"] == list(range(2, 26))
