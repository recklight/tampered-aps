"""One map with everything that was fitted on it, and all methods side by side."""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..calibration import Calibrated, Halves, MapScans, Relation, pooled, threshold_from_own_scans
from ..locators.gaussian import SubsetSums, middle_of_map
from ..locators.hiding import locate_with_hidden, suspicion
from ..locators.neighbours import Neighbours, Sfknn
from ..locators.per_ap import Found, PerApCheck, References, rarely_heard
from ..locators.trained import TRAININGS, train
from ..radiomap import Scans, forget_unknown, name_places, scaled
from ..tampering import Setting, tamper

LEARNED = "trees_dropped"  # the learned method of the verdicts
VERDICT = ("subset", "check", LEARNED)

# The methods that M-IDM and its relatives make, by where their M comes from. Given: from the APs
# heard and those of them that are tampered with. Estimated: which threshold, and whether by ratio.
GIVEN = {
    "product": lambda aps, tampered: 0,
    "idm": lambda aps, tampered: aps - 1,
    "subset_told": lambda aps, tampered: tampered,
}
ESTIMATED = {
    "subset": ("held out", False),
    "subset_ratio": ("held out", True),
    "subset_own_scans": ("own scans", False),
}
FROM_CHECK = "subset_check_count"
CHECKS = {
    "check": PerApCheck(),
    "check_best_place": PerApCheck(best_place_only=True),
    "check_one_sd": PerApCheck(one_sd=True),
    "check_fixed_p": PerApCheck(fixed_p=True),
    "check_one_round": PerApCheck(rounds=1),
    "check_all_changed": PerApCheck(best_place_only=True, one_sd=True, fixed_p=True, rounds=1),
}
OWN_REFERENCES = ("check_best_place", "check_one_sd", "check_all_changed")
NEIGHBOURS = (*(f"knn_{training}" for training in TRAININGS), "knn_median")
STORED = tuple(f"{kind}_{training}" for kind in ("trees", "nets") for training in TRAININGS)
MASKS = {"masks": False, "masks_even": True}
ALL = ("middle", *GIVEN, *ESTIMATED, FROM_CHECK, *CHECKS, "sfknn", *NEIGHBOURS, *STORED)
FEWEST_FOR_ANY = 3  # one tampered AP and the two that have to be left


class ToLocate:
    """The test scans as the methods get them, without the APs that the map does not know."""

    def __init__(self, whole: Scans, test: Scans, relation: Relation, below: float = np.inf):
        """`whole` are the map scans. In both, a reading counts as heard only if it is lower than
        `below`."""
        dbm, elsewhere = test.on_columns(whole.aps)
        dbm = np.where(dbm < below, dbm, np.nan)
        self.known = (whole.dbm < below).any(axis=0)
        self.dbm = forget_unknown(dbm, self.known)
        self.unknown = np.hstack([~np.isnan(dbm) & ~self.known, elsewhere])
        self.heard = (~np.isnan(self.dbm)).sum(axis=1)
        self.scans, self.place = test, name_places(test.floor, test.xy)
        self.floors = np.unique(whole.floor)  # what the floor numbers of the answers mean
        self.storeys = whole.storeys(self.floors)
        self.kind = np.full(len(test), "all")
        if len(relation.shares) > 1:
            seen = np.isin(self.place, name_places(whole.floor, whole.xy))
            self.kind = np.where(seen, "seen", "new")


class Tampering(NamedTuple):
    dbm: np.ndarray  # only of the scans that take part
    rows: np.ndarray  # which ones these are
    tampered: np.ndarray  # how many tampered APs each still hears
    notes: dict[str, np.ndarray]


def tampering(tested: ToLocate, setting: Setting | None, seed: int, among=None) -> Tampering:
    """`among` limits it to some of the APs, and enough of these have to be heard."""
    usable = tested.known if among is None else among
    limited = forget_unknown(tested.dbm, usable)
    if setting is None:
        rows = np.flatnonzero((~np.isnan(limited)).sum(axis=1) >= FEWEST_FOR_ANY)
        return Tampering(tested.dbm[rows], rows, np.zeros(len(rows), dtype=int), {})
    hit = tamper(limited, setting, seed, usable)
    dbm = np.where(usable, hit.dbm, tested.dbm)
    rows, (scan, ap) = np.flatnonzero(hit.able), np.nonzero(hit.touched)
    notes = {"tampered_scan": scan, "tampered_ap": ap, "capped": hit.capped, "faded": hit.faded}
    still = (hit.touched & ~np.isnan(dbm)).sum(axis=1)
    return Tampering(dbm[rows], rows, still[rows], notes)


class Bench:
    """`own_references` has the values for the checks that need their own, `stored` is the folder
    with the fitted trees and networks. Either can be left out if no method asks for it."""

    def __init__(
        self,
        whole: MapScans,
        relation: Relation,
        calibrated: Calibrated,
        own_references: dict[str, Halves] | None = None,
        stored: Path | None = None,
    ):
        self.map, self.relation, self.calibrated = whole, relation, calibrated
        self.own_references, self.stored = own_references or {}, stored
        self.floors = np.unique(whole.scans.floor)
        self._learned: dict[str, object] = {}

    @cached_property
    def gaussians(self):
        return self.map.gaussians(self.calibrated.least_sd, self.calibrated.faintest)

    @cached_property
    def _from_own_scans(self) -> float:
        return threshold_from_own_scans(self.map, self.gaussians)

    @cached_property
    def references(self) -> dict[str, References]:
        shared = pooled(self.calibrated.halves, self.relation)
        own = {name: pooled(halves, self.relation) for name, halves in self.own_references.items()}
        return {name: shared for name in CHECKS if name not in OWN_REFERENCES} | own

    def check(self, scan: np.ndarray, name: str = "check") -> Found:
        return CHECKS[name](self.gaussians, scan, self.references[name])

    def _how_many(self, name: str, sums: SubsetSums, tampered: int, rejected: int | None) -> int:
        """M for the methods of the subset family."""
        if name in GIVEN:
            return GIVEN[name](sums.aps, tampered)
        if name == FROM_CHECK:  # no AP is dropped, and one has to be left
            return min(rejected, sums.aps - 1)
        threshold, by_ratio = ESTIMATED[name]
        enough = self.calibrated.enough if threshold == "held out" else self._from_own_scans
        return sums.estimate(enough, by_ratio)

    def _model(self, name: str):
        """Nearest neighbours are made when asked for, trees and networks are read. Besides the
        learned method of the verdicts only one of them stays in memory: the copies of the map
        scans take a lot of it."""
        if name not in self._learned:
            self._learned = {k: v for k, v in self._learned.items() if k == LEARNED}
            if name in STORED:
                with (self.stored / f"{name}.pickle").open("rb") as file:
                    self._learned[name] = pickle.load(file)
            else:
                training = "clean" if name == "knn_median" else name.removeprefix("knn_")
                k = self.calibrated.best[f"knn_{training}"]["k"]
                scans = self.map.scans
                given = scans.dbm, scans.floor, scans.xy, self.map.known, training
                self._learned[name] = train(Neighbours(k, name == "knn_median"), *given)
        return self._learned[name]

    def learned(self, name: str, dbm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._model(name).predict(scaled(dbm, self.map.known))

    @cached_property
    def _sfknn(self) -> Sfknn:
        scans = self.map.scans
        return Sfknn().fit(scans.dbm, scans.floor, scans.xy)

    def locate(self, dbm: np.ndarray, tampered: np.ndarray, methods: Iterable[str]) -> dict:
        """Every method on every scan. The arrays are named `method.floor` (its number in `floors`,
        -1 for no answer), `method.xy` and, if the method estimates how many APs are tampered with,
        `method.count`. The check adds which APs it rejected and which were rarely heard on the
        map. `tampered` is the true number, for "subset_told" only."""
        methods = list(methods)
        out = {}
        for name in methods:
            out[f"{name}.floor"] = np.full(len(dbm), -1, dtype=np.int8)
            out[f"{name}.xy"] = np.full((len(dbm), 2), np.nan)
            if name in ESTIMATED or name in CHECKS or name == FROM_CHECK:
                out[f"{name}.count"] = np.zeros(len(dbm), dtype=np.int16)
        if "check" in methods:
            out["check.rejected"], out["check.rare"] = np.zeros((2, *dbm.shape), dtype=bool)

        def answer(name, rows, floor, xy, count=None):
            out[f"{name}.floor"][rows], out[f"{name}.xy"][rows] = (
                np.searchsorted(self.floors, floor),
                xy,
            )
            if f"{name}.count" in out:
                out[f"{name}.count"][rows] = count

        checks = [name for name in methods if name in CHECKS]
        family = [name for name in methods if name in (*GIVEN, *ESTIMATED, FROM_CHECK)]
        masks = [name for name in methods if name in MASKS]
        suspicions = []
        for i, scan in enumerate(dbm if checks or family or masks else ()):
            rejected = None
            for name in checks:
                found = self.check(scan, name)
                answer(name, i, found.floor, found.xy, found.rejected.sum())
                if name == "check":
                    rejected = int(found.rejected.sum())
                    out["check.rejected"][i, found.aps] = found.rejected
                    out["check.rare"][i, found.aps] = rarely_heard(self.gaussians, found)
            if family or masks:
                logs = self.gaussians.log_density(scan)[1]
                sums = SubsetSums(logs)
                if FROM_CHECK in family and rejected is None:
                    rejected = int(self.check(scan).rejected.sum())
            for name in family:
                m = self._how_many(name, sums, tampered[i], rejected)
                answer(name, i, *self.gaussians.answer(sums.posterior(m)), m)
            if masks:
                suspicions.append(suspicion(logs))

        everyone = np.arange(len(dbm))
        for name in methods:
            if name in NEIGHBOURS or name in STORED:
                answer(name, everyone, *self.learned(name, dbm))
            elif name in MASKS:
                by = lambda copies: self.learned(LEARNED, copies)
                answer(name, everyone, *locate_with_hidden(dbm, suspicions, by, even=MASKS[name]))
            elif name == "middle":
                scans = self.map.scans
                answer(name, everyone, *middle_of_map(self.map.place, scans.xy, scans.floor))
            elif name == "sfknn":
                rejected, floor, xy = self._sfknn.predict(dbm)
                answer(name, everyone, floor, xy)
                out["sfknn.floor"][rejected] = -1
        return out
