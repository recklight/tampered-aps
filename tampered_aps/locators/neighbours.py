"""k nearest neighbours, once with Euclidean and once with median distance, and SFKNN on top of
it."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.spatial.distance import cdist

from ..radiomap import scaled

CELLS_AT_ONCE = 4_000_000  # of the distance matrix


def _median_distances(scans: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    """The median of the absolute differences over the APs that the scan hears. Over all APs of the
    map it would be 0 for any two scans, because both miss most of them."""
    return np.array([np.median(np.abs(mapped[:, s > 0] - s[s > 0]), axis=1) for s in scans])


class Neighbours:
    """Works on `radiomap.scaled` levels. The floor is that of most of the k nearest scans; the
    position is a mean of the k nearest on that floor, by default weighted with 1 / distance."""

    def __init__(self, k: int, median: bool = False, weighted: bool = True):
        self.k, self.median, self.weighted = k, median, weighted

    def fit(self, levels: np.ndarray, floor: np.ndarray, xy: np.ndarray) -> Neighbours:
        self.levels, self.xy = levels, np.asarray(xy, dtype=np.float64)
        self.floors, self.code = np.unique(floor, return_inverse=True)
        return self

    def _distances(self, levels: np.ndarray) -> Iterator[np.ndarray]:
        step = max(CELLS_AT_ONCE // len(self.levels), 1)
        measure = _median_distances if self.median else cdist
        for start in range(0, len(levels), step):
            yield measure(levels[start : start + step], self.levels)

    def _closest(self, away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map scans and distances of the k nearest, the nearest first."""
        k = min(self.k, away.shape[1])
        near = np.argpartition(away, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(away, near, axis=1), axis=1, kind="stable")
        near = np.take_along_axis(near, order, axis=1)
        return near, np.take_along_axis(away, near, axis=1)

    def _most_common(self, near: np.ndarray) -> np.ndarray:
        """The floor of most neighbours. If several have the same number, the one whose neighbour
        is the nearest."""
        votes = np.zeros((len(near), len(self.floors)), dtype=int)
        np.add.at(votes, (np.arange(len(near))[:, None], self.code[near]), 1)
        leads = np.take_along_axis(votes, self.code[near], axis=1) == votes.max(axis=1)[:, None]
        return self.code[near[np.arange(len(near)), leads.argmax(axis=1)]]

    def predict(self, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        floors, places = [np.empty(0, dtype=int)], [np.empty((0, 2))]
        for away in self._distances(levels):
            floor = self._most_common(self._closest(away)[0])
            away[self.code != floor[:, None]] = np.inf
            near, away = self._closest(away)
            weight = np.ones_like(away)
            if self.weighted:
                same = away == 0  # scans equal to this one share all the weight
                with np.errstate(divide="ignore"):
                    weight = np.where(same.any(axis=1, keepdims=True), same, 1 / away)
            weight = np.where(np.isfinite(away), weight, 0.0)  # fewer than k scans on this floor
            total = weight.sum(axis=1, keepdims=True)
            floors.append(floor)
            places.append((weight[:, :, None] * self.xy[near]).sum(axis=1) / total)
        return self.floors[np.concatenate(floors)], np.concatenate(places)


class Sfknn:
    """Algorithm 3 of Machaj et al. (2024). An AP sits at the mean of the map scans that heard it,
    weighted by received power, and reaches as far as the farthest of them. Two APs in one scan
    that are farther apart than both reach together cannot both be real, and the scan is not
    located.

    The paper does not say how a level becomes a weight or how the reach is measured. Both are my
    reading."""

    def __init__(self, k: int = 4):
        self.k = k

    def fit(self, dbm: np.ndarray, floor: np.ndarray, xy: np.ndarray) -> Sfknn:
        heard = ~np.isnan(dbm)
        self.known = heard.any(axis=0)
        power = np.where(heard, 10.0 ** (np.nan_to_num(dbm) / 10.0), 0.0)
        with np.errstate(invalid="ignore"):  # an AP that the map never heard is nowhere
            ap_xy = (power.T @ xy) / power.sum(axis=0)[:, None]
        reach = np.where(heard, _apart(xy, ap_xy), -np.inf).max(axis=0)
        self.impossible = _apart(ap_xy, ap_xy) > reach[:, None] + reach
        self.nearest = Neighbours(self.k, weighted=False).fit(scaled(dbm, self.known), floor, xy)
        return self

    def predict(self, dbm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Which scans are rejected, then floors and positions. A rejected scan has no position
        (NaN)."""
        heard = (~np.isnan(dbm)).astype(float)
        rejected = ((heard @ self.impossible) * heard).any(axis=1)
        floor, xy = self.nearest.predict(scaled(dbm, self.known))
        xy[rejected] = np.nan
        return rejected, floor, xy


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hypot(a[:, :1] - b[:, 0], a[:, 1:] - b[:, 1])
