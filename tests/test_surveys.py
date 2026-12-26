"""The readers on made-up files in the layout of the real ones."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from tampered_aps import surveys
from tampered_aps.surveys import fetching, uji_library, uminho

RANDOM = np.random.default_rng(12)


def levels(rows, aps, unheard):
    dbm = RANDOM.integers(-95, -30, (rows, aps))
    dbm[RANDOM.random((rows, aps)) > 0.5] = unheard
    return dbm


def as_read(dbm, unheard):
    return np.where(dbm == unheard, np.nan, dbm)


def to_file(path, table, fmt="%g"):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, table, fmt=fmt, delimiter=",")


def test_uji_library(tmp_path):
    root, whole = tmp_path / "uji_library" / "db", {}
    for month, file, aps in (
        (1, "trn01", 6),
        (1, "tst01", 6),
        (1, "tst02", 7),
        (25, "tst05", 6),
        (25, "tst06", 6),
    ):
        dbm = whole[month, file] = levels(4, aps, 100)
        to_file(root / f"{month:02d}" / f"{file}rss.csv", dbm)
        to_file(
            root / f"{month:02d}" / f"{file}crd.csv",
            [[1.5, 2, 3], [1.5, 2, 5], [0, 0, 3], [9, 9, 5]],
        )
        days = [f"2016062{i}101112000" for i in range(4)]
        (root / f"{month:02d}" / f"{file}tms.csv").write_text("\n".join(days), encoding="ascii")
    scans = surveys.read("uji_library", tmp_path, "test")
    assert scans.group.tolist() == ["tst01"] * 4 + ["tst02"] * 4 and set(scans.phone) == {"S3"}
    np.testing.assert_array_equal(scans.dbm[4:], as_read(whole[1, "tst02"], 100))
    np.testing.assert_array_equal(scans.dbm[:4, :6], as_read(whole[1, "tst01"], 100))
    assert np.isnan(scans.dbm[:4, 6]).all()  # this file has one AP less
    assert scans.floor[:4].tolist() == ["3", "5", "3", "5"] and scans.storey[:4].tolist() == [
        0,
        1,
        0,
        1,
    ]
    assert scans.day[1] == "2016-06-21" and scans.xy[0].tolist() == [1.5, 2]
    assert len(surveys.read("uji_library", tmp_path)) == 4
    late = surveys.read("uji_library", tmp_path, "month-25")
    assert late.phone.tolist() == ["S3"] * 4 + ["A5"] * 4


@pytest.mark.parametrize(
    "month, file, phone", [(25, "trn01", "S3"), (25, "trn02", "A5"), (24, "tst07", "S3")]
)
def test_which_phone_scanned_in_the_library(month, file, phone):
    assert uji_library.phone_of(month, file) == phone


def test_uminho(tmp_path):
    root = tmp_path / "uminho" / "UM_DSI_DB_v1.1.0_full" / "data" / "site_surveys"
    for date in (*uminho.BEFORE, uminho.MAP, *uminho.TEST, "2020-01-15"):
        to_file(root / date / "coordinates.csv", [[0, 1, 2.5], [3, 1, 2.5]])
        (root / date / "rssis.csv").write_text("7:-50,12:-60\n\n", encoding="ascii")
    whole = surveys.read("uminho", tmp_path)
    assert whole.aps == ["12", "7"] and whole.dbm[0].tolist() == [-60, -50]
    assert np.isnan(whole.dbm[1]).all()  # a scan without an AP is a line without an entry
    assert set(surveys.read("uminho", tmp_path, "before").group) == {"2019-02-19", "2019-03-25"}
    assert np.unique(surveys.read("uminho", tmp_path, "test").group).tolist() == list(uminho.TEST)
    (root / uminho.MAP / "rssis.csv").write_text("7:-50\n", encoding="ascii")
    with pytest.raises(ValueError, match="1 scans at 2 positions"):
        surveys.read("uminho", tmp_path)


def test_dlu_library(tmp_path):
    for floor in (1, 2, 3):
        folder = tmp_path / "dlu_library" / "DATASET_DLULIB" / f"DLULIB_Floor_{floor}"
        folder.mkdir(parents=True)
        sheet = pd.DataFrame(levels(3, 2, -100), columns=["AP1", "AP2"])
        sheet = sheet.assign(X=1.2, Y=[0, 1, 2], FloorID=floor, Smartphones="phone")
        sheet.to_excel(folder / f"Training_DLULIB_Floor{floor}_All_20.xlsx", index=False)
    scans = surveys.read("dlu_library", tmp_path)
    assert scans.floor.tolist() == [*"111222333"] and scans.aps == ["AP1", "AP2"]
    assert not (scans.dbm == -100).any() and np.isnan(scans.dbm).any()


def test_uji_buildings(tmp_path):
    dbm = levels(3, 2, 100)
    table = pd.DataFrame(dbm, columns=["WAP001", "WAP002"])
    table = table.assign(
        LONGITUDE=-7600.5, LATITUDE=4864900.25, FLOOR=[0, 3, 4], BUILDINGID=[0, 1, 2]
    )
    folder = tmp_path / "uji_buildings" / "UJIndoorLoc"
    folder.mkdir(parents=True)
    table.assign(PHONEID=[13, 14, 6]).to_csv(folder / "validationData.csv", index=False)
    scans = surveys.read("uji_buildings", tmp_path, "test")
    np.testing.assert_array_equal(scans.dbm, as_read(dbm, 100))
    assert scans.floor.tolist() == ["0-0", "1-3", "2-4"] and scans.storey.tolist() == [0, 3, 4]
    assert scans.phone.tolist() == ["13", "14", "6"] and scans.group[2] == "building 2"


def test_tuji_phones_lose_the_scans_that_repeat_one_of_the_map(tmp_path):
    folder = tmp_path / "tuji_phones" / "DATASET"
    train = np.array([[-50, 100, -60], [-55, -70, 100]])
    test = np.array([[-50, 100, -60], [-50, 100, -60], [-51, 100, -60]])
    for name, dbm, phones in (("training", train, [0, 1]), ("testing", test, [0, 1, 0])):
        to_file(folder / f"RSS_{name}.csv", dbm)
        at = np.column_stack([np.arange(len(dbm)), np.zeros((len(dbm), 4)), phones])
        to_file(folder / f"Coordinates_{name}.csv", at)
    (folder / "Device_labels.csv").write_text("Label,Device\n0,A12\n1,S20\n", encoding="ascii")
    scans = surveys.read("tuji_phones", tmp_path, "test")
    assert scans.phone.tolist() == ["S20", "A12"]  # the same levels from another phone may stay
    assert scans.xy[:, 0].tolist() == [1, 2]
    assert surveys.read("tuji_phones", tmp_path).phone.tolist() == ["A12", "S20"]


@pytest.mark.parametrize("survey", surveys.TITLES)
def test_missing_data_and_unknown_parts(survey, tmp_path):
    with pytest.raises(FileNotFoundError, match=f"tampered-aps download {survey}"):
        surveys.read(survey, tmp_path)
    (tmp_path / survey).mkdir()
    with pytest.raises(ValueError, match="has no part 'later'"):
        surveys.read(survey, tmp_path, "later")


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "published.zip"
    with zipfile.ZipFile(path, "w") as packed:
        packed.writestr("db/01/a.csv", "1,2")
        packed.writestr("figures/large.png", "not needed")
    source = {
        "url": path.as_uri(),
        "sha256": fetching.digest_of(path),
        "folders": ["db/"],
        "megabytes": 1,
    }
    monkeypatch.setitem(fetching.ARCHIVES, "uji_library", source)
    return path


def test_archives_are_checked_and_unpacked(archive, tmp_path):
    fetching.get("uji_library", tmp_path / "data")
    there = tmp_path / "data" / "uji_library"
    assert [p.relative_to(there).as_posix() for p in there.rglob("*.*")] == ["db/01/a.csv"]
    archive.rename(tmp_path / "gone.zip")
    fetching.get("uji_library", tmp_path / "data")  # from the copy that was kept


def test_another_archive_is_refused(archive, tmp_path, monkeypatch):
    monkeypatch.setitem(fetching.ARCHIVES["uji_library"], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="that of my copy is 000"):
        fetching.get("uji_library", tmp_path / "data")
    assert not (tmp_path / "data" / "uji_library").exists()


def test_a_download_that_broke_off_is_fetched_again(archive, tmp_path):
    whole = archive.read_bytes()
    archive.write_bytes(whole[:-10])
    with pytest.raises(ValueError, match="unfinished: SHA-256 is .*Run it again"):
        fetching.get("uji_library", tmp_path / "data")
    archive.write_bytes(whole)
    fetching.get("uji_library", tmp_path / "data")
    assert (tmp_path / "data" / "uji_library" / "db" / "01" / "a.csv").exists()


def test_every_data_set_has_an_archive():
    assert set(fetching.ARCHIVES) == set(surveys.TITLES)
    for source in fetching.ARCHIVES.values():
        assert source["url"].startswith("https://") and len(source["sha256"]) == 64
    json.dumps(fetching.ARCHIVES)
