"""Find everything a locator needs besides the map, on scans of the map alone.

A mock test is split off that stands to the rest of the map as the real test stands to the whole
map. On it I choose the smallest SD of the Gaussians, the k of the nearest neighbours and the size
of the trees, and collect the reference values of the per-AP check. The threshold of the subset
method comes from five folds of all map scans.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from .holdout import deal, mock_test, split_in_two, thin
from .locators.gaussian import PlaceModel, SubsetSums, best_fit, product
from .locators.neighbours import Neighbours
from .locators.per_ap import PerApCheck, References
from .locators.trained import TRAININGS, Trees, train
from .radiomap import (
    FAINTEST_DBM,
    FEWEST_APS,
    Scans,
    distance_with_floors,
    forget_unknown,
    number_places,
    scaled,
)
from .study import bootstrap
from .tampering import Setting, tamper

LEAST_SDS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
KS = (1, 3, 5, 7, 9)
LEAVES = (15, 31, 63)
TREES = (200, 500)
MOST = 0.90  # of the untampered scans have to reach the threshold


@dataclass(frozen=True)
class Relation:
    """How the scans to be located relate to the map."""

    seen_share: float  # share of them that are at places of the map
    whole_places: bool  # what a mock test of this kind has to hold out, see `holdout.mock_test`
    half_the_scans: bool
    scans_per_place: dict[str, int] = field(default_factory=dict)  # in the real test
    test_places: dict[str, int] = field(default_factory=dict)

    @property
    def shares(self) -> dict[str, float]:
        both = {"seen": self.seen_share, "new": 1 - self.seen_share}
        return {kind: share for kind, share in both.items() if share > 0}


@dataclass(frozen=True)
class MapScans:
    """The scans of a map with the number of their place, and of their square if places are
    merged."""

    scans: Scans
    place: np.ndarray
    square: np.ndarray | None = None

    @classmethod
    def of(cls, scans: Scans, square: np.ndarray | None = None) -> MapScans:
        return cls(scans, number_places(scans.floor, scans.xy), square)

    def pick(self, rows: np.ndarray) -> MapScans:
        square = None if self.square is None else self.square[rows]
        return MapScans(self.scans.pick(rows), self.place[rows], square)

    @cached_property
    def known(self) -> np.ndarray:
        return self.scans.heard.any(axis=0)

    def gaussians(self, least_sd: float, faintest: float = FAINTEST_DBM) -> PlaceModel:
        place, xy = self.place, self.scans.xy
        if self.square is not None:  # it sits at the mean of its places, each counted once
            place = self.square
            _, once = np.unique(self.place, return_index=True)
            size = np.bincount(place[once], minlength=place.max() + 1)
            sums = [np.bincount(place[once], along[once], len(size)) for along in xy.T]
            xy = (np.stack(sums, axis=1) / np.maximum(size, 1)[:, None])[place]
        return PlaceModel.of(self.scans.dbm, place, xy, self.scans.floor, least_sd, faintest)


def squares(xy: np.ndarray, side: float) -> np.ndarray:
    """The number of the square each position falls in, counted from the smallest x and y. Without
    the rounding 3.6 m would not be the third multiple of 1.2 m."""
    step = np.floor(np.round((xy - xy.min(axis=0)) / side, 6))
    return np.unique(step, axis=0, return_inverse=True)[1].ravel()


class Mock:
    """The mock map and the mock test."""

    def __init__(self, whole: MapScans, relation: Relation):
        split = mock_test(whole.place, relation.whole_places, relation.half_the_scans)
        self.map = whole.pick(split.map_rows)
        test = whole.pick(split.test_rows)
        self.test = replace(test.scans, dbm=forget_unknown(test.scans.dbm, self.map.known))
        self.place, self.kind, self.relation = test.place, split.kind, relation
        self.half = split_in_two(self.place, self.kind)
        self.counts = self.test.heard.sum(axis=1) >= FEWEST_APS

    def thinned(self) -> np.ndarray:
        """Which scans stay when every place has only as many as in the real test."""
        return self.counts & thin(self.place, self.kind, self.relation.scans_per_place)

    def off_by(self, found: tuple[np.ndarray, np.ndarray], rows: np.ndarray) -> np.ndarray:
        floor, xy = found
        test, storey = self.test, self.map.scans.storeys(floor)
        return distance_with_floors(test.xy[rows], test.storey[rows], xy, storey)


def write_whole(path: Path, save: Callable[[Path], object]) -> None:
    """Under another name first, so that a file that is there is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"unfinished_{path.name}")
    save(unfinished)
    unfinished.replace(path)


Halves = list[dict[str, np.ndarray]]  # reference values by half of the mock test and kind of place


def save_halves(path: Path, halves: Halves) -> None:
    named = {f"{k}_{h}": np.sort(v) for h in (0, 1) for k, v in halves[h].items()}
    with path.open("wb") as file:
        np.savez_compressed(file, **named)


def load_halves(path: Path) -> Halves:
    with np.load(path) as named:
        return [{n[:-2]: named[n] for n in named.files if n.endswith(str(h))} for h in (0, 1)]


def pooled(halves: Halves, relation: Relation) -> References:
    merged = {kind: np.concatenate([half[kind] for half in halves]) for kind in relation.shares}
    return References(merged, relation.shares)


@dataclass
class Calibrated:
    least_sd: float
    enough: float  # the subset method takes a scan that fits this well as untampered
    halves: Halves  # scans of one half are judged by the values of the other, the test by both
    faintest: float = FAINTEST_DBM
    best: dict[str, dict] = field(default_factory=dict)  # method and training: its setting
    facts: dict = field(default_factory=dict)  # what came up on the way and is only reported

    def save(self, stem: Path) -> None:
        """The reference values as `stem.npz`, then the rest as `stem.json`."""
        write_whole(stem.with_suffix(".npz"), lambda path: save_halves(path, self.halves))
        numbers = {k: v for k, v in vars(self).items() if k != "halves"}
        text = json.dumps(numbers, indent=1) + "\n"
        write_whole(stem.with_suffix(".json"), lambda path: path.write_text(text, encoding="utf-8"))

    @classmethod
    def load(cls, stem: Path) -> Calibrated:
        if not (numbers := stem.with_suffix(".json")).exists():
            raise FileNotFoundError(f"{numbers} is missing; `tampered-aps calibrate` makes it")
        halves = load_halves(stem.with_suffix(".npz"))
        return cls(halves=halves, **json.loads(numbers.read_text(encoding="utf-8")))


def smallest_sd(mock: Mock) -> tuple[float, dict[float, float]]:
    """The one with the smallest mean error of the Bayesian product, and the error of each."""
    rows = np.flatnonzero(mock.counts)
    errors = {}
    for sd in LEAST_SDS:
        model = mock.map.gaussians(sd)
        found = [model.answer(product(model.log_density(s)[1])) for s in mock.test.dbm[rows]]
        floor, xy = map(np.array, zip(*found))
        errors[sd] = float(mock.off_by((floor, xy), rows).mean())
    return max(sd for sd in errors if errors[sd] == min(errors.values())), errors


def best_sizes(mock: Mock) -> tuple[dict[str, dict], dict[str, dict]]:
    """For nearest neighbours and trees, by training: the setting with the smallest mean error, and
    the error of each."""
    rows, known = np.flatnonzero(mock.counts), mock.map.known
    levels, scans = scaled(mock.test.dbm[rows], known), mock.map.scans
    best, errors = {}, {}

    def try_out(name: str, setting: dict, found) -> None:
        error = float(mock.off_by(found, rows).mean())
        tried = errors.setdefault(name, {})
        if error < min(tried.values(), default=np.inf):
            best[name] = setting
        tried[" ".join(f"{k}={v}" for k, v in setting.items())] = error

    for training in TRAININGS:
        given = scans.dbm, scans.floor, scans.xy, known, training
        for k in KS:
            try_out(f"knn_{training}", {"k": k}, train(Neighbours(k), *given).predict(levels))
        for leaves in LEAVES:
            grown = train(Trees(leaves, max(TREES)), *given)
            for trees in TREES:
                setting = {"leaves": leaves, "trees": trees}
                try_out(f"trees_{training}", setting, grown.predict(levels, trees=trees))
    return best, errors


def held_out_fits(
    whole: MapScans, whole_places: bool, least_sd: float, faintest: float = FAINTEST_DBM
) -> np.ndarray:
    """How well the map scans fit a map without their fold: log10 of the best Bayesian product, for
    those that hear enough APs of that map."""
    fold, fits = deal(whole.place, whole_places), []
    for f in np.unique(fold):
        rest, away = whole.pick(fold != f), whole.scans.dbm[fold == f]
        model = rest.gaussians(least_sd, faintest)
        away = forget_unknown(away, rest.known)
        for scan in away[(~np.isnan(away)).sum(axis=1) >= FEWEST_APS]:
            fits.append(best_fit(model.log_density(scan)[1]))
    return np.array(fits)


def reached_by_most(fits: dict[str, np.ndarray], shares: dict[str, float]) -> float:
    """The largest fit that a share of at least `MOST` reaches, seen and new places mixed by
    `shares`."""
    candidates = np.unique(np.concatenate(list(fits.values())))
    reach = np.zeros(len(candidates))
    for kind, share in shares.items():
        ranked = np.sort(fits[kind])
        reach += share * (len(ranked) - np.searchsorted(ranked, candidates)) / len(ranked)
    return float(candidates[reach >= MOST - 1e-12].max())


def subset_threshold(
    whole: MapScans, relation: Relation, least_sd: float, faintest=FAINTEST_DBM
) -> float:
    fits = {
        kind: held_out_fits(whole, kind == "new", least_sd, faintest) for kind in relation.shares
    }
    return reached_by_most(fits, relation.shares)


def threshold_from_own_scans(whole: MapScans, model: PlaceModel) -> float:
    """The way of the thesis: every scan is compared with a map that it is part of."""
    scans = whole.scans.dbm[whole.scans.heard.sum(axis=1) >= FEWEST_APS]
    fits = np.array([best_fit(model.log_density(scan)[1]) for scan in scans])
    return reached_by_most({"seen": fits}, {"seen": 1.0})


def collect_references(mock: Mock, model: PlaceModel, check: PerApCheck | None = None) -> Halves:
    """What the first round of the check says about the APs of untampered scans, by half and
    kind."""
    check, out = check or PerApCheck(), []
    for half in (0, 1):
        by_kind = {}
        for kind in mock.relation.shares:
            rows = np.flatnonzero(mock.counts & (mock.half == half) & (mock.kind == kind))
            off = [check.first_round(model, mock.test.dbm[row])[-1] for row in rows]
            by_kind[kind] = np.concatenate(off) if off else np.empty(0)
        out.append(by_kind)
    return out


def rarely_heard_facts(whole: MapScans, least_sd: float) -> dict:
    """How much of the model is made up because a place heard an AP less than twice."""
    readings = whole.gaussians(least_sd).readings
    rare, all_of = (readings < 2).mean(axis=0), readings.sum(axis=0)
    heard = all_of > 0
    return {
        "rarely_heard_cells": float(rare[heard].mean()),
        "rarely_heard_cells_by_readings": float(rare @ all_of / all_of.sum()),
    }


def calibrate(
    whole: MapScans,
    relation: Relation,
    least_sd: float | None = None,
    faintest: float = FAINTEST_DBM,
    choose_sizes: bool = False,
) -> Calibrated:
    """Without a `least_sd` it is chosen here. `choose_sizes` does the same for nearest neighbours
    and trees, which takes most of the time."""
    mock, facts, best = Mock(whole, relation), {}, {}
    facts["mock_scans"] = int(mock.counts.sum())
    facts["mock_places"] = len(np.unique(mock.place))
    if least_sd is None:
        least_sd, errors = smallest_sd(mock)
        facts["error_by_least_sd"] = {str(sd): e for sd, e in errors.items()}
    if choose_sizes:
        best, facts["error_by_size"] = best_sizes(mock)
    halves = collect_references(mock, mock.map.gaussians(least_sd, faintest))
    facts["reference_values"] = {k: sum(len(h[k]) for h in halves) for k in relation.shares}
    facts |= rarely_heard_facts(whole, least_sd)
    enough = subset_threshold(whole, relation, least_sd, faintest)
    return Calibrated(least_sd, enough, halves, faintest, best, facts)


def expected_half_widths(
    whole: MapScans, relation: Relation, calibrated: Calibrated, main: Setting, seeds: list[int]
) -> dict:
    """Would the real test give intervals that are narrow enough? The main comparison on the mock
    test, of which only the half-widths come back. They are scaled to the number of places in the
    real test."""
    mock = Mock(whole, relation)
    model = mock.map.gaussians(calibrated.least_sd)
    enough = subset_threshold(mock.map, relation, calibrated.least_sd)
    references = [pooled([half], relation) for half in calibrated.halves[::-1]]
    scans = mock.map.scans
    trees = Trees(**calibrated.best["trees_dropped"])
    trees = train(trees, scans.dbm, scans.floor, scans.xy, mock.map.known, "dropped")
    rows, check = np.flatnonzero(mock.thinned()), PerApCheck()

    def by_subsets(scan, _):
        sums = SubsetSums(model.log_density(scan)[1])
        return model.answer(sums.posterior(sums.estimate(enough)))

    def by_check(scan, half):
        found = check(model, scan, references[half])
        return found.floor, found.xy

    errors = np.zeros((3, len(rows)))
    for seed in seeds:
        dbm = tamper(mock.test.dbm[rows], main, seed, mock.map.known).dbm
        for i, locate in enumerate((by_subsets, by_check)):
            floor, xy = map(np.array, zip(*map(locate, dbm, mock.half[rows])))
            errors[i] += mock.off_by((floor, xy), rows) / len(seeds)
        errors[2] += mock.off_by(trees.predict(scaled(dbm, mock.map.known)), rows) / len(seeds)
    false_alarm = [
        check(model, mock.test.dbm[row], references[mock.half[row]]).rejected.any() for row in rows
    ]
    subset, checked, learned = errors
    values = np.stack([subset - learned, checked - subset, np.array(false_alarm, float)], axis=1)
    places = bootstrap.PlaceDraws(mock.place[rows], mock.kind[rows], relation.shares)
    half_width = places.expected_half_width(values, relation.test_places)
    names = ("subset minus learned", "check minus subset", "false alarms")
    return {"threshold_on_the_mock_map": enough, **dict(zip(names, half_width.tolist()))}
