import runpy
from pathlib import Path

import pandas as pd
import pytest

from tampered_aps import __version__, cli
from tampered_aps.study import bootstrap, predicting

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples"


def test_the_example_files_can_be_made_again(tmp_path, capsys):
    program = tmp_path / "make_floor.py"
    program.write_text((EXAMPLES / "make_floor.py").read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(program))
    assert capsys.readouterr().out.count("25 dB added to") == 4
    for name in ("map.csv", "scans.csv"):
        made, mine = pd.read_csv(tmp_path / name), pd.read_csv(EXAMPLES / name)
        pd.testing.assert_frame_equal(made, mine)


def test_check_prints_and_writes_the_answers(tmp_path, capsys):
    out = tmp_path / "answers.csv"
    cli.main(["check", str(EXAMPLES / "map.csv"), str(EXAMPLES / "scans.csv"), "--table", str(out)])
    text = capsys.readouterr().out
    table = pd.read_csv(out)
    flagged = table["suspicious"].notna()
    assert f"{flagged.sum()} of 12 scans have suspicious APs." in text
    assert flagged[8:].sum() >= 3 and flagged[:8].sum() <= 1  # the last four were tampered with


def test_the_api_example_runs(capsys):
    runpy.run_path(str(EXAMPLES / "one_scan.py"))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ")[0] for line in lines[1:]] == [
        "Bayesian product",
        "M-IDM",
        "per-AP check",
    ]


def test_problems_end_with_one_line(tmp_path):
    with pytest.raises(SystemExit, match="^tampered-aps: .*download uminho"):
        cli.main(["calibrate", "uminho", "--data", str(tmp_path)])
    with pytest.raises(SystemExit, match="^tampered-aps: .*run tampering"):
        cli.main(["score", "tampering", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit, match="^tampered-aps: no data set TUJI1; there are uji_lib"):
        cli.main(["download", "TUJI1"])
    with pytest.raises(SystemExit, match="^tampered-aps: no data set tuji_phones; there are"):
        cli.main(["calibrate", "tuji_phones"])


def test_the_answers_are_printed_even_if_the_table_cannot_be_written(tmp_path, capsys):
    files = [str(EXAMPLES / name) for name in ("map.csv", "scans.csv")]
    with pytest.raises(SystemExit, match="^tampered-aps: "):
        cli.main(["check", *files, "--table", str(tmp_path / "nowhere" / "answers.csv")])
    assert "of 12 scans have suspicious APs." in capsys.readouterr().out


def test_the_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.strip() == __version__


def of(studies, tmp_path):
    folders = studies.folders
    options = [
        f"--data={folders.data}",
        f"--runs={folders.runs}",
        f"--calibration={folders.calibration}",
    ]
    return [*options, f"--out={tmp_path}"]


def use_small_studies(monkeypatch, studies):
    """The commands with the settings of the made-up studies."""

    class Main(predicting.Tampered):
        def __init__(self, folders, study=None):
            super().__init__(folders, study or studies.main.study)

    class Second(predicting.Untouched):
        def __init__(self, folders, study=None):
            super().__init__(folders, study or studies.second.study)

    monkeypatch.setattr(predicting, "Tampered", Main)
    monkeypatch.setattr(predicting, "Untouched", Second)
    monkeypatch.setattr(bootstrap, "DRAWS", 400)


def test_score_compares_with_the_tables_in_outcomes(studies, tmp_path, monkeypatch, capsys):
    use_small_studies(monkeypatch, studies)
    monkeypatch.setattr(cli, "OUTCOMES", tmp_path / "mine")
    for name, table in studies.tables.items():
        (tmp_path / "mine" / "tampering").mkdir(parents=True, exist_ok=True)
        if name == "comparisons":
            table = table.assign(verdict="uncertain", estimate=table["estimate"] + 1e-13)
        table.to_csv(tmp_path / "mine" / "tampering" / f"{name}.csv", index=False)
    cli.main(["score", "tampering", *of(studies, tmp_path / "yours")])
    lines = capsys.readouterr().out.splitlines()
    assert "3 tables in" in lines[3] and "0 files of answers are missing" in lines[3]
    assert "comparisons:" in lines[4] and lines[4].endswith("rows say something else")
    assert lines[5].startswith("  every_setting: as in outcomes, largest relative difference")

    cli.main(["score", "untouched", *of(studies, tmp_path / "yours")])
    there = sorted(p.name for p in (tmp_path / "yours" / "untouched").iterdir())
    assert there == [
        "days.csv",
        "maps_without_a_phone.csv",
        "months.png",
        "months_and_phones.csv",
        "what_took_part.csv",
    ]


def test_differences_between_tables():
    mine = pd.DataFrame({"name": ["a", "b"], "value": [1.0, None]})
    assert cli.unlike(mine, mine) == "as in outcomes, largest relative difference 0"
    assert cli.unlike(mine, mine.head(1)) == "other rows or columns than in outcomes"
    assert cli.unlike(mine, mine.assign(value=[1.0, 2.0])) == "1 of 2 rows say something else"
    assert cli.unlike(mine, mine.assign(value=[1.5, None])).endswith("difference 0.5")


def test_calibrate_writes_settings_that_a_run_can_use(studies, tmp_path, monkeypatch):
    use_small_studies(monkeypatch, studies)
    monkeypatch.setattr(cli.surveys, "read", lambda survey, data: studies.main.scans(survey, "map"))
    monkeypatch.setattr("tampered_aps.calibration.LEAVES", (5,))
    monkeypatch.setattr("tampered_aps.calibration.TREES", (8,))
    cli.main(["calibrate", "uminho", *of(studies, tmp_path)])
    found = predicting.Calibrated.load(tmp_path / "uminho")
    assert set(found.best) == {
        f"{k}_{t}" for k in ("knn", "trees") for t in ("clean", "dropped", "shifted")
    }
    assert set(found.facts["expected_half_widths"]) >= {"false alarms", "check minus subset"}
    assert found.facts["empty_scans_left_out"] == 0


def test_seconds_go_into_a_table(studies, tmp_path, monkeypatch):
    use_small_studies(monkeypatch, studies)
    monkeypatch.setattr(predicting, "time_methods", lambda study, survey: {"check": (0.5, 0.25)})
    cli.main(["seconds", *of(studies, tmp_path)])
    table = pd.read_csv(tmp_path / "tampering" / "seconds_per_scan.csv")
    assert table["seconds_per_scan"].eq(0.5).all() and len(table) == 3


def test_reproduce_goes_from_the_download_to_the_tables(monkeypatch, tmp_path):
    done, runs = [], tmp_path / "runs"

    def calibrate_map(study, survey, out):
        done.append(f"calibrate {survey}")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{survey}.json").touch()

    def run(args):
        assert args.calibration == runs / "calibration"
        done.append(f"run {args.study}")

    monkeypatch.setattr(cli.fetching, "get", lambda survey, data: done.append(survey))
    monkeypatch.setattr(cli, "calibrate_map", calibrate_map)
    monkeypatch.setattr(cli, "run", run)
    monkeypatch.setattr(cli, "score", lambda args: done.append(f"score {args.study}"))
    cli.main(["reproduce", f"--data={tmp_path}", f"--runs={runs}"])
    names, last = list(cli.surveys.TITLES), done[9:]
    assert done[:5] == names and done[5:9] == [f"calibrate {name}" for name in names[:4]]
    assert last == ["run tampering", "score tampering", "run untouched", "score untouched"]

    done.clear()
    cli.main(["reproduce", f"--data={tmp_path}", f"--runs={runs}"])
    assert done == names + last  # the settings are there already
