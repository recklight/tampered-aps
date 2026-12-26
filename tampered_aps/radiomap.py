"""Scans in one shape, whatever data set or file they come from.

An AP that a scan did not hear is NaN. Methods that need a number there get `FAINTEST_DBM`, which
lies below every reading of the four maps I use (the lowest is -104).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

FAINTEST_DBM = -110.0
FEWEST_APS = 5  # a scan with fewer takes no part in calibration, verdicts and false alarms
METRES_PER_FLOOR = 3.0  # Machaj et al. 2024, equation 2


@dataclass(frozen=True)
class Scans:
    """One row per scan. `floor` holds names, `storey` counts floors within a building, so that
    neighbouring floors are one apart whatever their names."""

    dbm: np.ndarray
    xy: np.ndarray
    floor: np.ndarray
    storey: np.ndarray
    aps: list[str]
    phone: np.ndarray | None = None
    # the part of the test a scan belongs to: file, survey or building
    group: np.ndarray | None = None
    day: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.dbm)

    @property
    def heard(self) -> np.ndarray:
        return ~np.isnan(self.dbm)

    def pick(self, rows: np.ndarray) -> Scans:
        kept = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "aps"}
        return Scans(aps=self.aps, **{k: None if v is None else v[rows] for k, v in kept.items()})

    def save(self, path: Path) -> None:
        columns = {f.name: getattr(self, f.name) for f in fields(self)}
        with path.open("wb") as file:
            np.savez_compressed(file, **{k: v for k, v in columns.items() if v is not None})

    @classmethod
    def load(cls, path: Path) -> Scans:
        with np.load(path) as columns:
            found = dict(columns)
        return cls(**{**found, "aps": found["aps"].tolist()})

    def without_empty(self) -> tuple[Scans, int]:
        """The scans that heard something, and how many did not."""
        some = self.heard.any(axis=1)
        return self.pick(some), int((~some).sum())

    def storeys(self, floor: np.ndarray) -> np.ndarray:
        """The storey for each of some floor names, all of which have to occur here."""
        names, first = np.unique(self.floor, return_index=True)
        return self.storey[first][np.searchsorted(names, floor)]

    def on_columns(self, aps: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The levels with `aps` as columns, and which of the other APs each scan heard."""
        column = {ap: i for i, ap in enumerate(self.aps)}
        out = np.full((len(self), len(aps)), np.nan)
        shared = [(i, column[ap]) for i, ap in enumerate(aps) if ap in column]
        if shared:
            to, here = map(list, zip(*shared))
            out[:, to] = self.dbm[:, here]
        wanted = set(aps)
        return out, self.heard[:, [ap not in wanted for ap in self.aps]]


def forget_unknown(dbm: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The scans without the APs the map never heard. Every method starts from these."""
    return np.where(known, dbm, np.nan)


def number_places(floor: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """A number per row for the place it was taken at, in the order of floor, x and y. Rows within
    a millimetre's rounding of each other share a place."""
    code = np.unique(np.asarray(floor).astype(str), return_inverse=True)[1]
    key = np.column_stack([code, np.round(np.asarray(xy, dtype=np.float64), 3) + 0.0])
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def rows_by_place(place: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    order = np.argsort(place, kind="stable")
    numbers, starts = np.unique(place[order], return_index=True)
    yield from zip(numbers.tolist(), np.split(order, starts[1:]))


def name_places(floor: np.ndarray, xy: np.ndarray) -> np.ndarray:
    rounded = np.round(np.asarray(xy, dtype=np.float64), 3)
    return np.array([f"{f}|{x:.3f}|{y:.3f}" for f, (x, y) in zip(floor, rounded)], dtype=str)


def scaled(dbm: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Input of the learned methods: the APs of the map from 0 (not heard) to about 1."""
    out = np.empty((len(dbm), int(known.sum())))  # row by row in memory, distances are faster so
    for start in range(0, len(dbm), 10_000):
        part = dbm[start : start + 10_000, known]
        filled = np.where(np.isnan(part), FAINTEST_DBM, part)
        out[start : start + 10_000] = (filled - FAINTEST_DBM) / 80.0
    return out


def distance_with_floors(xy, storey, found_xy, found_storey) -> np.ndarray:
    """Error per scan: horizontal distance and 3 m for every floor. A wrong building costs nothing
    extra, it is far away already."""
    away = np.asarray(xy, dtype=np.float64) - np.asarray(found_xy, dtype=np.float64)
    floors = np.abs(np.asarray(storey, dtype=np.float64) - np.asarray(found_storey))
    return np.hypot(away[..., 0], away[..., 1]) + METRES_PER_FLOOR * floors
