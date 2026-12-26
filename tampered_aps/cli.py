"""The command `tampered-aps`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import __version__, own_files, surveys
from .calibration import MapScans, calibrate, expected_half_widths
from .locators.trained import THREADS
from .study import predicting, scoring, scoring_untouched
from .surveys import fetching

OUTCOMES = Path("outcomes")


def _folders(args) -> predicting.Folders:
    return predicting.Folders(args.data, args.runs, args.calibration)


def chosen(names: list[str], known) -> list[str]:
    """The data sets named in a command, or all it can take."""
    if unknown := [name for name in names if name not in known]:
        raise ValueError(f"no data set {', '.join(unknown)}; there are {', '.join(known)}")
    return names or list(known)


def download(args) -> None:
    for survey in chosen(args.survey, fetching.ARCHIVES):
        fetching.get(survey, args.data)


def calibrate_maps(args) -> None:
    """Settings for the maps of the main study. Those of TUJI1 are found in the run of the second
    one."""
    study = predicting.Tampered(_folders(args))
    for survey in chosen(args.survey, study.study["surveys"]):
        calibrate_map(study, survey, args.out)


def calibrate_map(study: predicting.Tampered, survey: str, out: Path) -> None:
    scans, empty = surveys.read(survey, study.folders.data).without_empty()
    whole, relation = MapScans.of(scans), study.relation(survey)
    found = calibrate(whole, relation, choose_sizes=True)
    found.facts["empty_scans_left_out"] = empty
    found.facts["expected_half_widths"] = expected_half_widths(
        whole, relation, found, study.main, study.seeds
    )
    found.save(out / survey)
    print(f"{survey}: written to {out / survey}.json and .npz", flush=True)


def run(args) -> None:
    predicting.run(predicting.STUDIES[args.study](_folders(args)), args.processes)


def seconds(args) -> None:
    study = predicting.Tampered(_folders(args))
    rows = []
    for survey in study.study["surveys"]:
        for method, (wall, cpu) in predicting.time_methods(study, survey).items():
            rows.append((survey, method, wall, cpu))
    table = pd.DataFrame(
        rows, columns=["survey", "method", "seconds_per_scan", "cpu_seconds_per_scan"]
    )
    scoring.write_tables({"seconds_per_scan": table}, args.out / "tampering")


def score(args) -> None:
    main = predicting.Tampered(_folders(args))
    if args.study == "tampering":
        tables, missing = scoring.score(main)
    else:
        tables, missing = scoring_untouched.score(predicting.Untouched(_folders(args)), main)
    folder = args.out / args.study
    scoring.write_tables(tables, folder)
    if args.study == "untouched":
        scoring_untouched.draw_months(tables, folder / "months.png")
    print(f"{len(tables)} tables in {folder}; {len(missing)} files of answers are missing")
    for file in missing[:5]:
        print(f"  {file}")
    for name in tables:
        if (mine := OUTCOMES / args.study / f"{name}.csv").exists():
            print(f"  {name}: {unlike(pd.read_csv(mine), pd.read_csv(folder / f'{name}.csv'))}")


def unlike(mine: pd.DataFrame, yours: pd.DataFrame) -> str:
    """How a table differs from the one in this repository."""
    if list(mine.columns) != list(yours.columns) or len(mine) != len(yours):
        return "other rows or columns than in outcomes"
    numbers = mine.select_dtypes("number").columns
    words = [c for c in mine.columns if c not in numbers]
    other = int((mine[words].fillna("") != yours[words].fillna("")).any(axis=1).sum())
    a, b = mine[numbers].to_numpy(float), yours[numbers].to_numpy(float)
    size = np.maximum(np.abs(a), 1.0)
    gap = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b) / size)
    if other or np.isnan(gap).any():
        return (
            f"{other + int(np.isnan(gap).any(axis=1).sum())} of {len(mine)} rows say something else"
        )
    return f"as in outcomes, largest relative difference {gap.max(initial=0.0):.1g}"


def reproduce(args) -> None:
    """Everything from the public data to the tables. The settings of the maps are found anew and
    kept with the answers, so that a stopped run does not have to find them twice."""
    args.survey, args.calibration = [], args.runs / "calibration"
    download(args)
    predicting.refuse_a_mixture(args.runs, predicting.versions())
    study = predicting.Tampered(_folders(args))
    for survey in study.study["surveys"]:
        if not (args.calibration / f"{survey}.json").exists():
            calibrate_map(study, survey, args.calibration)
    for args.study in ("tampering", "untouched"):
        run(args)
        score(args)


def check(args) -> None:
    columns = own_files.Columns(args.x, args.y, args.floor, args.unheard)
    relation = own_files.AT_MAP_PLACES if args.at_map_places else own_files.AT_NEW_PLACES
    report = own_files.check(args.map, args.scans, columns, relation)
    print(report)
    if args.table:
        report.table.to_csv(args.table, index=False, lineterminator="\n")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="tampered-aps",
        description="Wi-Fi positioning when access points are forged, boosted or switched off.",
    )
    top.add_argument("--version", action="version", version=__version__)
    commands = top.add_subparsers(metavar="command", required=True)

    def command(
        name: str,
        function,
        text: str,
        *,
        study=False,
        folders=True,
        calibration=True,
        out: Path | None = None,
    ):
        added = commands.add_parser(name, help=text, description=text)
        added.set_defaults(function=function)
        if study:
            added.add_argument("study", choices=predicting.STUDIES)
        if folders:
            added.add_argument("--data", type=Path, default=Path("data"), help="unpacked data sets")
            added.add_argument("--runs", type=Path, default=Path("runs"), help="stored answers")
        if folders and calibration:
            added.add_argument(
                "--calibration",
                type=Path,
                default=OUTCOMES / "calibration",
                help="settings per map",
            )
        if out:
            added.add_argument("--out", type=Path, default=out, help=f"default: {out.as_posix()}")
        return added

    names = ", ".join(surveys.TITLES)
    p = command("download", download, "get the public data sets, about 740 MB")
    p.add_argument("survey", nargs="*", help=f"only some of {names}")
    p = command(
        "calibrate",
        calibrate_maps,
        "find the settings again on the map scans; `run` takes mine from outcomes/ unless told otherwise",
        out=Path("recalibrated"),
    )
    p.add_argument("survey", nargs="*", help="only some of the four data sets of the main study")
    many = {"type": int, "default": 1, "help": "processes with two threads each (default: 1)"}
    p = command(
        "run", run, "locate the test scans with every method; a stopped run goes on", study=True
    )
    p.add_argument("--processes", **many)
    command(
        "score",
        score,
        "make the tables and compare them with mine",
        study=True,
        out=Path("rescored"),
    )
    command("seconds", seconds, "time per scan of every method, after a run", out=Path("rescored"))
    p = command(
        "reproduce",
        reproduce,
        "download, calibrate, run and score everything",
        calibration=False,
        out=Path("rescored"),
    )
    p.add_argument("--processes", **many)

    p = command("check", check, "look for tampered APs in your own scans", folders=False)
    p.add_argument(
        "map", type=Path, help="CSV with the scans of the map, a row per scan and a column per AP"
    )
    p.add_argument("scans", type=Path, help="CSV with the scans to check, with the same AP names")
    p.add_argument("--x", default="x", help="column with x in metres (default: x)")
    p.add_argument("--y", default="y", help="column with y in metres (default: y)")
    p.add_argument("--floor", help="column with the floor, if there are several")
    p.add_argument(
        "--unheard", type=float, help="number that means not heard, if cells are not left empty"
    )
    p.add_argument(
        "--at-map-places",
        action="store_true",
        help="the scans are taken exactly where the map was measured; needs several scans per place",
    )
    p.add_argument("--table", type=Path, help="write the answer for every scan to this CSV")
    return top


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    threadpool_limits(THREADS)  # of the linear algebra, as in the processes of a run
    try:
        args.function(args)
    except (OSError, ValueError) as problem:
        sys.exit(f"tampered-aps: {problem}")


if __name__ == "__main__":
    main()
