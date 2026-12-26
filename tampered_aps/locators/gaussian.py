"""The probabilistic locators: Bayesian product, IDM, and M-IDM with MULD or MULR.

They share one model, a Gaussian for every AP at every place, and use only the APs that a scan
hears. M-IDM assumes that some M of these N are tampered with and does not know which. It adds up
the products of the densities over all subsets of N - M APs. That sum is an elementary symmetric
polynomial, for which a recursion needs N steps instead of a walk through all subsets. M = 0 is the
Bayesian product, M = N - 1 is IDM.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..radiomap import FAINTEST_DBM

HALF_LOG_TWO_PI = np.log(2 * np.pi) / 2


@dataclass(frozen=True)
class PlaceModel:
    """Rows are places, columns the APs of the map."""

    mean: np.ndarray
    sd: np.ndarray  # never below `least_sd`
    variance: np.ndarray  # as measured (n - 1), NaN with fewer than two readings
    readings: np.ndarray
    xy: np.ndarray
    floor: np.ndarray
    least_sd: float

    @classmethod
    def of(cls, dbm, place, xy, floor, least_sd: float, faintest: float = FAINTEST_DBM):
        """One place per number in `place`. Where an AP was heard less than twice it gets the mean
        `faintest` and the smallest SD: a scan that hears it well does not fit there."""
        order = np.argsort(place, kind="stable")
        _, starts, scans = np.unique(
            np.asarray(place)[order], return_index=True, return_counts=True
        )
        levels = np.asarray(dbm, dtype=np.float64)[order]

        def add_up(values: np.ndarray) -> np.ndarray:
            """The sums per place. `reduceat` adds in an order of its own, and the last digit of my
            results depends on it."""
            return np.add.reduceat(np.nan_to_num(values), starts, axis=0)

        readings = np.add.reduceat(~np.isnan(levels), starts, axis=0, dtype=int)
        mean = add_up(levels) / np.maximum(readings, 1)
        off = levels - np.repeat(mean, scans, axis=0)
        variance = add_up(off * off) / np.maximum(readings - 1, 1)
        rare = readings < 2
        variance[rare] = np.nan
        first = order[starts]
        return cls(
            np.where(rare, faintest, mean),
            np.sqrt(np.fmax(variance, least_sd**2)),
            variance,
            readings,
            np.asarray(xy, dtype=np.float64)[first],
            np.asarray(floor)[first],
            least_sd,
        )

    @cached_property
    def common_sd(self) -> float:
        """One SD for the whole map: the root of the mean variance."""
        return max(float(np.sqrt(np.nanmean(self.variance))), self.least_sd)

    @cached_property
    def _floors(self) -> tuple[np.ndarray, np.ndarray]:
        return np.unique(self.floor, return_inverse=True)

    def log_density(self, scan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The columns of the APs that the scan hears, and places x these APs."""
        aps = np.flatnonzero(~np.isnan(scan))
        spread, off = self.sd[:, aps] ** 2, scan[aps] - self.mean[:, aps]
        return aps, -0.5 * (off * off) / spread - 0.5 * np.log(spread) - HALF_LOG_TWO_PI

    def answer(self, weight: np.ndarray) -> tuple[object, np.ndarray]:
        """The floor with most of the weight, then the weighted mean of its places. A mean over all
        places could end up between two floors."""
        names, code = self._floors
        floor = int(np.bincount(code, weights=weight).argmax())
        on = code == floor
        return names[floor], weight[on] @ self.xy[on] / weight[on].sum()


def normalised(log_weight: np.ndarray) -> np.ndarray:
    """Weights that add up to 1 over the last axis, which holds the places."""
    weight = np.exp(log_weight - log_weight.max(axis=-1, keepdims=True))
    return weight / weight.sum(axis=-1, keepdims=True)


def product(logs: np.ndarray) -> np.ndarray:
    return normalised(logs.sum(axis=1))


def log_subset_sums(logs: np.ndarray, largest: int) -> np.ndarray:
    """Row k holds, per place, the log of the sum over all subsets of k APs, k from 0 to `largest`.

    The next AP is either not in a subset of k, or in it together with k - 1 of the earlier ones.
    All terms are positive, so nothing cancels, and in logs nothing underflows.
    """
    sums = np.full((largest + 1, len(logs)), -np.inf)
    sums[0] = 0.0
    for seen, column in enumerate(logs.T, start=1):
        k = min(seen, largest)
        sums[1 : k + 1] = np.logaddexp(sums[1 : k + 1], sums[:k] + column)
    return sums


def best_fit(logs: np.ndarray) -> float:
    """log10 of the largest Bayesian product, to compare with that of untampered scans."""
    return float(logs.sum(axis=1).max() / np.log(10))


class SubsetSums:
    """M-IDM on one scan, for all M at once. `logs` are its log densities, places x APs."""

    def __init__(self, logs: np.ndarray):
        self.logs, self.aps = logs, logs.shape[1]

    @cached_property
    def sums(self) -> np.ndarray:
        return log_subset_sums(self.logs, self.aps)

    def posterior(self, m: int) -> np.ndarray:
        return normalised(self.sums[self.aps - m]) if m else product(self.logs)

    @cached_property
    def peaks(self) -> np.ndarray:
        """The largest posterior of any place, for M = 0 to N - 1. The thesis calls it W(M)."""
        return normalised(self.sums[:0:-1]).max(axis=1)

    def estimate(self, enough: float, by_ratio: bool = False) -> int:
        """M = 0 if the scan fits as well as untampered ones do. Otherwise the M where W falls
        most, by difference (MULD) or by ratio (MULR)."""
        if self.aps < 2 or best_fit(self.logs) >= enough:
            return 0
        before, after = self.peaks[:-1], self.peaks[1:]
        with np.errstate(divide="ignore"):
            fall = before / after if by_ratio else before - after
        return int(fall.argmax()) + 1


def middle_of_map(place, xy, floor) -> tuple[object, np.ndarray]:
    """The answer that needs no scan: the mean place on the floor with the most map scans."""
    names, scans = np.unique(floor, return_counts=True)
    best = names[scans.argmax()]
    on = np.flatnonzero(floor == best)
    _, first = np.unique(place[on], return_index=True)
    return best, np.asarray(xy)[on[first]].mean(axis=0)
