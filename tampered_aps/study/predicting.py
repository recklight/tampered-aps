"""Run a study: read the data once, fit what is missing, locate every test scan, and store the
answers.

The work is cut into jobs, and each writes one file when it is done. A run that was stopped goes on
with the jobs that have no file yet, unless something changed that the answers depend on. No job
depends on the order, because every tampering has a seed of its own.
"""

from __future__ import annotations

import json
import multiprocessing
import pickle
import platform
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from .. import surveys
from ..calibration import (
    Calibrated,
    MapScans,
    Mock,
    Relation,
    calibrate,
    collect_references,
    load_halves,
    pooled,
    save_halves,
    squares,
    write_whole,
)
from ..locators.per_ap import rarely_heard
from ..locators.trained import THREADS, Nets, Trees, train
from ..radiomap import FAINTEST_DBM, FEWEST_APS, Scans, name_places
from ..surveys.fetching import digest_of
from ..tampering import Setting
from . import settings
from .bench import (
    ALL,
    CHECKS,
    LEARNED,
    MASKS,
    OWN_REFERENCES,
    STORED,
    VERDICT,
    Bench,
    ToLocate,
    tampering,
)

PLANNED = "as_planned"
MOCK = "mock_test"
MASKED = "masked"
BEFORE = "before_the_map"  # the two early surveys of Minho
DETECTORS = ("product", "subset", "check", "sfknn")
TIMED_SCANS = 200


class Job(NamedTuple):
    """`variant` says which map, model or scans are used. `what` is "answers" or the name of
    something to fit."""

    survey: str
    variant: str
    what: str
    setting: Setting | None = None
    seed: int = 0
    methods: tuple[str, ...] = ()

    @property
    def stored_as(self) -> str:
        folder = f"{self.survey}/{self.variant}"
        if self.what == "answers":
            seed = "" if self.setting is None else f"_seed{self.seed}"
            return f"{folder}/{self.setting or 'untampered'}{seed}.npz"
        end = {"calibrated": "json", MOCK: "npz"}
        end |= dict.fromkeys(STORED, "pickle") | dict.fromkeys(OWN_REFERENCES, "npz")
        return f"{folder}/fitted/{self.what}.{end[self.what]}"


def tamperings(study: dict) -> list[Setting]:
    shifts = [Setting("shift", m, db) for db in study["shift_db"] for m in study["aps"]]
    return shifts + [Setting(kind, m) for kind in study["other_kinds"] for m in study["aps"]]


def is_masked(setting: Setting | None, main: Setting) -> bool:
    """The masks are slow, so they only run on the main strength and on the main number of APs."""
    if setting is None or setting.aps == main.aps:
        return True
    return (setting.kind, setting.db) == (main.kind, main.db)


def changed_models(study: dict, survey: str) -> list[str]:
    return [k for k, v in study["changed_models"].items() if survey in v.get("surveys", [survey])]


def save_arrays(path: Path, arrays: dict) -> None:
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)


@dataclass(frozen=True)
class Folders:
    data: Path = Path("data")
    runs: Path = Path("runs")
    calibration: Path = Path("outcomes/calibration")


class Tampered:
    """The main study: four surveys, 36 settings, and the variants that are only described."""

    name = "tampering"

    def __init__(self, folders: Folders, study: dict | None = None):
        self.study, self.folders = study or settings(self.name), folders
        self.folder = folders.runs / self.name
        self.main, self.seeds = Setting(*self.study["main"]), self.study["seeds"]
        self._case = (None, None)

    def relation(self, survey: str) -> Relation:
        return Relation(**self.study["surveys"][survey]["relation"])

    def parts(self) -> list[tuple[str, str]]:
        """What has to be read from the data, as survey and part."""
        out = [(survey, part) for survey in self.study["surveys"] for part in ("map", "test")]
        return out + ([("uminho", "before")] if "uminho" in self.study["surveys"] else [])

    def made_with(self) -> dict:
        """What the answers depend on besides the data."""
        out = versions() | {self.name: self.study}
        for survey in dict(self.parts()):
            if survey != "tuji_phones":  # its maps are calibrated in the run
                stem = self.folders.calibration / survey
                Calibrated.load(stem)  # says what to do if there is none
                files = stem.with_suffix(".json"), stem.with_suffix(".npz")
                out |= {file.name: digest_of(file) for file in files}
        return out

    def refuse_other_data(self, survey: str, part: str, scans: Scans) -> None:
        """Stop if the files hold something else than they did for me."""
        if expected := self.study["surveys"][survey]["sizes"].get(part):
            refuse_other_sizes(f"{survey}, {part}", scans, expected)

    def read(self) -> None:
        for survey, part in self.parts():
            if not (path := self.folder / survey / f"{part}.npz").exists():
                scans = surveys.read(survey, self.folders.data, part)
                if part == "map":
                    scans, _ = scans.without_empty()
                self.refuse_other_data(survey, part, scans)
                write_whole(path, scans.save)

    def scans(self, survey: str, part: str) -> Scans:
        if not (path := self.folder / survey / f"{part}.npz").exists():
            raise FileNotFoundError(f"{path} is missing; `tampered-aps run {self.name}` makes it")
        return Scans.load(path)

    def _jobs(self, survey: str, variant: str, methods, chosen: Iterable) -> list[Job]:
        return [
            Job(survey, variant, "answers", setting, seed, tuple(methods))
            for setting in chosen
            for seed in (self.seeds if setting else [0])
        ]

    def stages(self) -> list[list[Job]]:
        """The jobs in groups, each of which needs the ones before. What the verdicts need comes
        first and the masks last."""
        every = [None, *tamperings(self.study)]
        both = [None, self.main]
        fits, verdicts, others, masks = [], [], [], []
        for survey in self.study["surveys"]:
            fits += [Job(survey, PLANNED, what) for what in (*STORED, *OWN_REFERENCES)]
            verdicts += self._jobs(survey, PLANNED, ALL, both)
            others += self._jobs(survey, PLANNED, ALL, [s for s in every if s not in both])
            others.append(Job(survey, PLANNED, MOCK))
            masked = [s for s in every if is_masked(s, self.main)]
            masks += self._jobs(survey, MASKED, MASKS, masked)
            for variant in changed_models(self.study, survey):
                fits.append(Job(survey, variant, "calibrated"))
                if other_scans := "heard_below_dbm" in self.study["changed_models"][variant]:
                    fits.append(Job(survey, variant, LEARNED))
                # the learned method does not see the other changes, its answers stay the same
                methods = VERDICT if other_scans else VERDICT[:2]
                others += self._jobs(survey, variant, methods, both)
            if survey == "uminho":
                others += self._jobs(survey, BEFORE, VERDICT, both)
        return [fits, verdicts, others, masks]

    def _differs_by(self, survey: str, variant: str) -> dict:
        return self.study.get("changed_models", {}).get(variant, {})

    def map_of(self, survey: str, variant: str) -> MapScans:
        scans = self.scans(survey, "map")
        below = self._differs_by(survey, variant).get("heard_below_dbm")
        if below is not None:
            scans.dbm[~(scans.dbm < below)] = np.nan
            scans, _ = scans.without_empty()
        return MapScans.of(scans)

    def tested(self, survey: str, variant: str, whole: MapScans | None = None) -> ToLocate:
        """The scans to locate. `whole` spares reading the map again."""
        whole = whole or self.map_of(survey, variant)
        below = self._differs_by(survey, variant).get("heard_below_dbm", np.inf)
        test = self.scans(survey, "before" if variant == BEFORE else "test")
        return ToLocate(whole.scans, test, self.relation(survey), below)

    def limited_to(self, survey: str) -> np.ndarray | None:
        """The APs that tampering may touch, or None for all that the map knows."""
        return None

    def bench(self, survey: str, variant: str, whole: MapScans) -> Bench:
        calibrated = Calibrated.load(self.folders.calibration / survey)
        fitted = self.folder / survey / PLANNED / "fitted"
        if change := self._differs_by(survey, variant):
            best = calibrated.best
            fitted = self.folder / survey / variant / "fitted"
            calibrated = Calibrated.load(fitted / "calibrated")
            calibrated.best = best
        own = (
            {} if change else {name: load_halves(fitted / f"{name}.npz") for name in OWN_REFERENCES}
        )
        return Bench(whole, self.relation(survey), calibrated, own, fitted)

    def case(self, survey: str, variant: str) -> tuple[ToLocate, Bench]:
        """The last one is kept, because the jobs of a case come one after the other."""
        if self._case[0] != (survey, variant):
            self._case = None, None
            whole = self.map_of(survey, variant)
            both = self.tested(survey, variant, whole), self.bench(survey, variant, whole)
            self._case = (survey, variant), both
        return self._case[1]

    def fit(self, job: Job) -> Callable[[Path], None]:
        """Computes what the job asks for and returns the function that saves it."""
        planned = Calibrated.load(self.folders.calibration / job.survey)
        whole, relation = self.map_of(job.survey, job.variant), self.relation(job.survey)
        if job.what in STORED:
            kind, training = job.what.split("_")
            model = Trees(**planned.best[job.what]) if kind == "trees" else Nets()
            scans = whole.scans
            train(model, scans.dbm, scans.floor, scans.xy, whole.known, training)
            return lambda path: path.write_bytes(pickle.dumps(model))
        if job.what == "calibrated":
            change = self._differs_by(job.survey, job.variant)
            least_sd = planned.least_sd * change.get("least_sd_times", 1.0)
            return calibrate(whole, relation, least_sd, change.get("faintest", FAINTEST_DBM)).save
        mock = Mock(whole, relation)
        model = mock.map.gaussians(planned.least_sd)
        if job.what in OWN_REFERENCES:
            halves = collect_references(mock, model, CHECKS[job.what])
            return lambda path: save_halves(path, halves)
        return lambda path: save_arrays(path, checked_mock_test(mock, model, planned))

    def do(self, job: Job) -> None:
        path = self.folder / job.stored_as
        if job.what != "answers":
            save = self.fit(job)
            if job.what == "calibrated":  # two files, the one that counts as done comes last
                save(path.with_suffix(""))
            else:
                write_whole(path, save)
            return
        tested, bench = self.case(job.survey, job.variant)
        hit = tampering(tested, job.setting, job.seed, self.limited_to(job.survey))
        found = bench.locate(hit.dbm, hit.tampered, job.methods)
        found |= {"rows": hit.rows, "heard": (~np.isnan(hit.dbm)).sum(axis=1)}
        found |= {"tampered": hit.tampered, **hit.notes}
        write_whole(path, lambda p: save_arrays(p, found))

    def answers(self, job: Job) -> dict | None:
        """The stored answers of a job, or None."""
        if not (path := self.folder / job.stored_as).exists():
            return None
        with np.load(path) as arrays:
            return dict(arrays)


class Untouched(Tampered):
    """The second study: nobody tampers, but months have passed or the phone is another one."""

    name = "untouched"

    def __init__(self, folders: Folders, study: dict | None = None):
        super().__init__(folders, study)
        self.months, self.phones = self.study["months"], self.study["phones"]
        self.for_sfknn = Setting(*self.study["for_sfknn"])

    def relation(self, survey: str) -> Relation:
        if survey == self.phones["survey"]:
            return Relation(**self.phones["relation"])
        return Relation(**settings(Tampered.name)["surveys"][survey]["relation"])

    def parts(self) -> list[tuple[str, str]]:
        library, phones = self.months["survey"], self.phones["survey"]
        later = [(library, month_part(m)) for m in self.months["later"]]
        return [(library, "map"), *later, (phones, "map"), (phones, "test")]

    def refuse_other_data(self, survey: str, part: str, scans: Scans) -> None:
        by_phone = {phone: scans.pick(scans.phone == phone) for phone in np.unique(scans.phone)}
        if (survey, part) == (self.phones["survey"], "map"):
            refuse_other_sizes(f"{survey}, {part}", scans, self.phones["map_size"])
            return
        if part.startswith("month"):
            who = ("S3", "A5") if part == month_part(25) else ("S3",)
            expected = dict.fromkeys(who, self.months["size_per_phone"])
        elif survey == self.phones["survey"] and part == "test":
            expected = self.phones["sizes"]
        else:
            return
        if set(by_phone) != set(expected):
            raise ValueError(
                f"{survey}, {part}: scans of {', '.join(by_phone)}, not {', '.join(expected)}"
            )
        for phone, scans_of in by_phone.items():
            refuse_other_sizes(f"{survey}, {part}, {phone}", scans_of, expected[phone])

    def stages(self) -> list[list[Job]]:
        library, phones = self.months["survey"], self.phones["survey"]
        variants = [(library, month_part(m)) for m in self.months["later"]]
        variants += [(phones, map_without(phone)) for phone in self.phones["sizes"]]
        answers = []
        for here in variants:
            answers += self._jobs(*here, DETECTORS, [None])
            answers += self._jobs(*here, VERDICT[:2], [self.main])
            answers += self._jobs(*here, ["sfknn"], [self.for_sfknn])
        fits = [Job(s, v, "calibrated") for s, v in variants if s == phones]
        return [fits, answers]

    def map_of(self, survey: str, variant: str) -> MapScans:
        """The maps of TUJI1 lack a phone. All five are cut into the same squares."""
        scans = self.scans(survey, "map")
        if survey != self.phones["survey"]:
            return MapScans.of(scans)
        square, kept = (
            squares(scans.xy, self.phones["square_m"]),
            map_without(scans.phone) != variant,
        )
        return MapScans.of(scans.pick(kept), square[kept])

    def tested(self, survey: str, variant: str, whole: MapScans | None = None) -> ToLocate:
        whole = whole or self.map_of(survey, variant)
        test = self.scans(survey, "test" if survey == self.phones["survey"] else variant)
        return ToLocate(whole.scans, test, self.relation(survey))

    def limited_to(self, survey: str) -> np.ndarray | None:
        """The APs that every one of the five TUJI1 maps heard, so that the tampering is the same
        on all."""
        if survey != self.phones["survey"]:
            return None
        scans = self.scans(survey, "map")
        maps = [scans.pick(scans.phone != p).heard.any(axis=0) for p in self.phones["sizes"]]
        return np.all(maps, axis=0)

    def calibrated(self, survey: str, variant: str) -> Calibrated:
        if survey == self.phones["survey"]:
            return Calibrated.load(self.folder / survey / variant / "fitted" / "calibrated")
        return Calibrated.load(self.folders.calibration / survey)

    def bench(self, survey: str, variant: str, whole: MapScans) -> Bench:
        return Bench(whole, self.relation(survey), self.calibrated(survey, variant))

    def fit(self, job: Job) -> Callable[[Path], None]:
        whole = self.map_of(job.survey, job.variant)
        return calibrate(whole, self.relation(job.survey)).save


STUDIES = {study.name: study for study in (Tampered, Untouched)}


def month_part(month: int) -> str:
    return f"month-{month:02d}"


def map_without(phone):
    """The name of the map without a phone, or of many."""
    return np.char.add("without_", phone) if isinstance(phone, np.ndarray) else f"without_{phone}"


def refuse_other_sizes(what: str, scans: Scans, expected: Iterable[int]) -> None:
    found = [len(scans), len(np.unique(name_places(scans.floor, scans.xy)))]
    if found != list(expected):
        raise ValueError(f"{what}: {found[0]} scans at {found[1]} places, not {tuple(expected)}")


def checked_mock_test(mock: Mock, model, calibrated: Calibrated) -> dict[str, np.ndarray]:
    """The check on the untampered mock test, each half by the reference values of the other."""
    references = [pooled([half], mock.relation) for half in calibrated.halves[::-1]]
    rows = np.flatnonzero(mock.counts)
    rejected, rare = np.zeros((2, len(rows), len(mock.map.known)), dtype=bool)
    for i, row in enumerate(rows):
        found = CHECKS["check"](model, mock.test.dbm[row], references[mock.half[row]])
        rejected[i, found.aps] = found.rejected
        rare[i, found.aps] = rarely_heard(model, found)
    return {
        "check.rejected": rejected,
        "check.rare": rare,
        "heard": mock.test.heard[rows].sum(axis=1),
        "place": mock.place[rows],
        "kind": mock.kind[rows],
        "in_width_check": mock.thinned()[rows],
    }


_study: Tampered | None = None  # of this process


def _open(kind: type[Tampered], folders: Folders, settings_of_it: dict) -> None:
    global _study
    threadpool_limits(THREADS)  # of the linear algebra; the trees have their own setting
    _study = kind(folders, settings_of_it)


def _do(job: Job) -> float:
    start = time.perf_counter()
    _study.do(job)
    return time.perf_counter() - start


def versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "scikit-learn", "lightgbm")
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def refuse_a_mixture(runs: Path, now: dict) -> None:
    """Every table of a folder has to come from the same settings and packages. What the first
    commands used is in `made_with.json`, and later ones have to agree."""
    path = runs / "made_with.json"
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if other := [name for name, value in now.items() if before.get(name, value) != value]:
        raise ValueError(
            f"the answers in {runs} were made with another {', '.join(other)}. Name a new folder "
            "with --runs"
        )
    text = json.dumps(before | now, indent=1) + "\n"
    write_whole(path, lambda unfinished: unfinished.write_text(text, encoding="utf-8"))


def run(study: Tampered, processes: int = 1) -> None:
    refuse_a_mixture(study.folders.runs, study.made_with())
    study.read()
    # A forked process inherits the threads of LightGBM as they are, and its own trees then wait
    # for them forever.
    start = multiprocessing.get_context("spawn")
    same = type(study), study.folders, study.study
    stages = study.stages()
    done, total = 0, sum(map(len, stages))
    for number, stage in enumerate(stages, start=1):
        waiting = [job for job in stage if not (study.folder / job.stored_as).exists()]
        done += len(stage) - len(waiting)
        print(f"stage {number} of {len(stages)}: {len(waiting)} jobs to do", flush=True)
        with ProcessPoolExecutor(processes, start, initializer=_open, initargs=same) as pool:
            running = {pool.submit(_do, job): job for job in waiting}
            try:
                for finished in as_completed(running):
                    seconds, done = finished.result(), done + 1
                    file = running[finished].stored_as
                    print(f"{done}/{total}  {file}  {seconds:.0f} s", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise


def time_methods(study: Tampered, survey: str) -> dict[str, tuple[float, float]]:
    """Per method, the wall time and the CPU time of a scan, on up to 200 untampered scans. Methods
    that take many scans at once are given all of them. Fitting and loading come before the clock
    starts."""
    tested, bench = study.case(survey, PLANNED)
    rows = np.flatnonzero(tested.heard >= FEWEST_APS)
    rows = rows[:: max(len(rows) // TIMED_SCANS, 1)][:TIMED_SCANS]
    dbm, none = tested.dbm[rows], np.zeros(len(rows), dtype=int)
    out = {}
    for name in (*ALL, *MASKS):
        bench.locate(dbm[:1], none, [name])
        start = time.perf_counter(), time.process_time()
        bench.locate(dbm, none, [name])
        end = time.perf_counter(), time.process_time()
        out[name] = tuple((b - a) / len(rows) for a, b in zip(start, end))
    return out
