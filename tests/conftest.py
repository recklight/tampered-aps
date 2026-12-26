"""Both studies, run from start to end on made-up data with fewer seeds, settings and trees."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from made_up import House

from tampered_aps.calibration import MapScans, calibrate
from tampered_aps.radiomap import Scans
from tampered_aps.study import bootstrap, predicting, scoring, scoring_untouched, settings
from tampered_aps.study.predicting import Folders, Tampered, Untouched

PHONES = ("A12", "POCO", "S20", "S7", "tabS7")
SIZES = {
    k: v
    for form in ("clean", "dropped", "shifted")
    for k, v in ((f"knn_{form}", {"k": 3}), (f"trees_{form}", {"leaves": 5, "trees": 8}))
}


def glued(*parts: Scans) -> Scans:
    names = ("dbm", "xy", "floor", "storey", "phone", "group", "day")
    columns = [[getattr(p, n) for p in parts] for n in names]
    whole = {n: None if c[0] is None else np.concatenate(c) for n, c in zip(names, columns)}
    return Scans(aps=parts[0].aps, **whole)


def marked(scans: Scans, **words) -> Scans:
    columns = {k: np.full(len(scans), v) for k, v in words.items()}
    return Scans(scans.dbm, scans.xy, scans.floor, scans.storey, scans.aps, **columns)


def two_floors_for_months() -> dict[str, Scans]:
    """A map of 9 of 16 places per floor. The tests are at three of these and four others. In month
    25 all APs are 6 dB louder, and a second phone scans too."""
    made = House(side=4, step=3.0, floors=("3", "5"), seed=1)
    here = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10])
    test = np.array([0, 4, 8, 3, 7, 12, 15])
    here, test = (np.concatenate([p, p + 16]) for p in (here, test))
    out = {"map": marked(made.scans(12, here), phone="S3", day="2016-06-02")}
    out["map"].dbm[:, -1] = np.nan  # only the tests hear this one
    halves = [
        marked(made.scans(2, test), phone="S3", group=g, day="2016-06-28")
        for g in ("tst01", "tst02")
    ]
    out["test"] = glued(*halves)
    for month, louder, day in ((2, 0, "2016-07-20"), (3, 2, "2016-08-15"), (25, 6, "2018-07-12")):
        out[f"month-{month:02d}"] = marked(
            made.scans(3, test, louder=louder), phone="S3", group="tst01", day=day
        )
    a5 = marked(made.scans(3, test, louder=3), phone="A5", group="tst06", day="2018-07-13")
    out["month-25"] = glued(out["month-25"], a5)
    return out


def one_floor_in_surveys() -> dict[str, Scans]:
    made = House(side=4, step=3.0, floors=("0",), seed=2)
    parts = {"map": ["2019-06-11"], "test": ["2019-07-03", "2019-12-11"], "before": ["2019-02-19"]}
    return {
        k: glued(*(marked(made.scans(6 if k == "map" else 2), group=d) for d in v))
        for k, v in parts.items()
    }


def buildings() -> dict[str, Scans]:
    """Two phones that the map has and two that it does not, all at new places. One AP is very
    loud."""
    made = House(side=4, step=3.0, floors=("0-0", "1-1"), seed=3)
    made.level[:, 0] += 25
    new = np.array([3, 7, 11, 12, 13, 15])
    new = np.concatenate([new, new + 16])
    there = np.setdiff1d(np.arange(32), new)
    tests = [marked(made.scans(1, new), phone=p) for p in ("13", "14", "5", "7")]
    test = glued(*tests)
    group = np.array([f"building {f[0]}" for f in test.floor])
    test = Scans(test.dbm, test.xy, test.floor, test.storey, test.aps, test.phone, group)
    return {"map": marked(made.scans(12, there), phone="13"), "test": test}


def phones() -> dict[str, Scans]:
    """Places every 0.6 m, so that a square of 1.2 m has several. The S20 alone went to x = 0, and
    only the A12 hears the last AP."""
    made = House(side=8, step=0.6, floors=("0",), aps=16, seed=4)
    x, y = made.xy.T
    held_out = (np.round(x / 0.6) % 3 == 1) & (np.round(y / 0.6) % 3 == 1)
    out = {"map": [], "test": []}
    for i, phone in enumerate(PHONES):
        at = np.flatnonzero(~held_out & ((x > 0) | (phone == "S20")))
        scans = marked(made.scans(1, at, louder=i - 2, quietest=-45), phone=phone)
        if phone != "A12":
            scans.dbm[:, -1] = np.nan
        out["map"].append(scans)
        test = made.scans(1, np.flatnonzero(held_out), louder=i - 2, quietest=-45)
        out["test"].append(marked(test, phone=phone))
    return {part: glued(*scans) for part, scans in out.items()}


def small_settings() -> tuple[dict, dict]:
    main, second = settings("tampering"), settings("untouched")
    main |= {
        "seeds": [0, 1],
        "aps": [1, 3],
        "shift_db": [20.0],
        "other_kinds": ["silenced", "ghost"],
    }
    del main["surveys"]["dlu_library"]
    second["seeds"] = [0, 1]
    second["months"]["later"] = [2, 3, 25]
    second["phones_of_the_map"] |= {"sizes": {"13": 12, "14": 12}, "others": [2, 24]}
    return main, second


@pytest.fixture(scope="session")
def studies(tmp_path_factory):
    """The settings of the maps, the answers and the tables."""
    root = tmp_path_factory.mktemp("studies")
    folders = Folders(root / "data", root / "runs", root / "calibration")
    main, second = small_settings()
    main, second = Tampered(folders, main), Untouched(folders, second)
    data = {
        "uji_library": two_floors_for_months(),
        "uminho": one_floor_in_surveys(),
        "uji_buildings": buildings(),
        "tuji_phones": phones(),
    }
    for study in (main, second):
        for survey, part in study.parts():
            predicting.write_whole(study.folder / survey / f"{part}.npz", data[survey][part].save)
    for survey in main.study["surveys"]:
        found = calibrate(MapScans.of(data[survey]["map"]), main.relation(survey), 2.0)
        found.best = SIZES
        found.save(folders.calibration / survey)
    predicting.run(main, 2)
    predicting.run(second)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bootstrap, "DRAWS", 400)
        tables, missing = scoring.score(main)
        of_second, missing_too = scoring_untouched.score(second, main)
    assert not missing and not missing_too
    return SimpleNamespace(
        main=main, second=second, tables=tables, of_second=of_second, folders=folders
    )
