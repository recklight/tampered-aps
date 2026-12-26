"""Intervals that say how much a result would change with other test places.

All scans of a place are drawn together. In the UJI library the places of the map ("seen") and the
others ("new") are drawn apart, so that their numbers stay as they are.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy import stats

DRAWS = 100_000
SEED = 20261205
BLOCK = 2_000  # part of the result: the kinds take turns with the generator after every block


class Interval(NamedTuple):
    estimate: float
    lower: float
    upper: float


@lru_cache(maxsize=1)
def _drawn(sizes: tuple[int, ...], draws: int) -> np.ndarray:
    """How often each place comes up in each draw. A result needs the same numbers many times over,
    so the last ones are kept."""
    random = np.random.default_rng(SEED)
    out = np.empty((draws, sum(sizes)), dtype=np.uint8)
    ends = np.cumsum(sizes)
    for start in range(0, draws, BLOCK):
        rows = out[start : start + BLOCK]
        for n, end in zip(sizes, ends):
            rows[:, end - n : end] = random.multinomial(n, np.full(n, 1 / n), size=len(rows))
    return out


class PlaceDraws:
    """The places of some scans. `kind` divides them, `shares` says what each kind weighs in a
    mean; without it that is the share of the scans."""

    def __init__(self, place: np.ndarray, kind: np.ndarray, shares: dict | None = None):
        self.draws = DRAWS
        self.kinds, scans = np.unique(kind, return_counts=True)
        if shares is None:
            self.shares = scans / len(kind)
        else:  # if a kind has no scan, the others stand in for it
            there = np.array([shares[k] for k in self.kinds])
            self.shares = there / there.sum()
        code = np.zeros(len(place), dtype=int)
        self.sizes = []
        for k in self.kinds:
            names, number = np.unique(place[kind == k], return_inverse=True)
            code[kind == k] = sum(self.sizes) + number.ravel()
            self.sizes.append(len(names))
        self.code = code
        self.scans = np.bincount(code).astype(float)
        ends = np.cumsum(self.sizes)
        self._parts = [slice(e - n, e) for n, e in zip(self.sizes, ends)]

    @property
    def can_vary(self) -> bool:
        """An interval needs two places of every kind."""
        return len(self.sizes) > 0 and min(self.sizes) > 1

    def totals(self, values: np.ndarray) -> np.ndarray:
        """Per place, the sums of the columns of `values` (one row per scan)."""
        return np.stack([np.bincount(self.code, column) for column in values.T], axis=1)

    def in_turns(self) -> Iterator[np.ndarray]:
        """The draws, one row each, with the number of times a place was drawn in the columns."""
        drawn = _drawn(tuple(self.sizes), self.draws)
        for start in range(0, len(drawn), BLOCK):
            yield drawn[start : start + BLOCK].astype(float)

    def _mean_of_each_kind(self, totals: np.ndarray) -> list[np.ndarray]:
        return [totals[p].sum(axis=0) / self.scans[p].sum() for p in self._parts]

    def _drawn_deviations(self, totals: np.ndarray, factors: np.ndarray) -> np.ndarray:
        """Per draw, how far the mean is from that of the scans themselves. `factors` stretches the
        deviation of a kind."""
        means, out = self._mean_of_each_kind(totals), []
        for drawn in self.in_turns():
            moved = 0.0
            for part, mean, weight in zip(self._parts, means, self.shares * factors):
                of_kind = drawn[:, part]
                moved += weight * (
                    (of_kind @ totals[part]) / (of_kind @ self.scans[part])[:, None] - mean
                )
            out.append(moved)
        return np.concatenate(out)

    def _standard_error(self, totals: np.ndarray, factors: np.ndarray) -> np.ndarray:
        variance = 0.0
        for part, mean, weight in zip(
            self._parts, self._mean_of_each_kind(totals), self.shares * factors
        ):
            scans = self.scans[part]
            residual = (totals[part] - mean * scans[:, None]) / scans.mean()
            variance = variance + weight**2 * residual.var(axis=0, ddof=1) / len(scans)
        return np.sqrt(variance)

    def mean(self, values: np.ndarray, level: float = 0.95) -> list[Interval]:
        """The mean of every column with its percentile interval, or without one if there are too
        few places."""
        totals = self.totals(values)
        estimate = self.shares @ np.array(self._mean_of_each_kind(totals))
        if not self.can_vary:
            return [Interval(e, np.nan, np.nan) for e in estimate.tolist()]
        moved = self._drawn_deviations(totals, np.ones(len(self.sizes)))
        ends = np.quantile(estimate + moved, _tails(level), axis=0)
        return [Interval(*map(float, x)) for x in zip(estimate, *ends)]

    def mean_t(self, values: np.ndarray, level: float) -> list[Interval]:
        """The same with a t interval, where a place counts as one observation."""
        totals = self.totals(values)
        estimate = self.shares @ np.array(self._mean_of_each_kind(totals))
        freedom = sum(self.sizes) - len(self.sizes)
        half = stats.t.ppf(_tails(level)[1], freedom) * self._standard_error(
            totals, np.ones(len(self.sizes))
        )
        return [Interval(*map(float, x)) for x in zip(estimate, estimate - half, estimate + half)]

    def ratio(self, above: np.ndarray, below: np.ndarray) -> list[Interval]:
        """Sum over sum, column by column."""
        above, below = self.totals(above), self.totals(below)
        with np.errstate(invalid="ignore", divide="ignore"):
            estimate = above.sum(axis=0) / below.sum(axis=0)
            if not self.can_vary:
                return [Interval(e, np.nan, np.nan) for e in estimate.tolist()]
            drawn = np.concatenate([(d @ above) / (d @ below) for d in self.in_turns()])
        return [
            Interval(*map(float, x)) for x in zip(estimate, *np.quantile(drawn, _tails(), axis=0))
        ]

    def quantiles(self, values: np.ndarray, at: tuple[float, ...]) -> list[list[Interval]]:
        """Per column, the smallest value that a share `at` of the scans does not exceed.

        In a draw that is the first rank at which enough scans have been counted. Counting up to
        every one of 6,500 ranks takes too long, so I first look at about 80 of them and then
        between two of these."""
        estimate = np.quantile(values, at, axis=0, method="inverted_cdf").T.tolist()
        if not self.can_vary:
            return [[Interval(e, np.nan, np.nan) for e in column] for column in estimate]
        n = len(values)
        stride = max(int(np.sqrt(n)), 1)
        stops = np.append(np.arange(stride, n, stride), n)  # numbers of scans, the last is all
        out = []
        for column, whole in zip(values.T, estimate):
            order = np.argsort(column)
            counts = np.zeros((len(self.scans), n + 1), dtype=np.float32)
            counts[self.code[order], np.arange(1, n + 1)] = 1
            counts = counts.cumsum(axis=1)  # of the first r scans, how many are at each place
            drawn = np.concatenate([_ranks(d, counts, stops, at) for d in self.in_turns()])
            ends = np.quantile(column[order][drawn], _tails(), axis=0)
            out.append([Interval(e, float(a), float(b)) for e, a, b in zip(whole, *ends)])
        return out

    def expected_half_width(
        self, values: np.ndarray, places: dict[str, int], level=None
    ) -> np.ndarray:
        """The half-width that the wider interval of a test with `places` places would have. A mean
        over n places varies with 1 / sqrt(n)."""
        level = level or FAMILY_LEVEL
        real = np.array([places[k] for k in self.kinds])
        factors, totals = np.sqrt(np.array(self.sizes) / real), self.totals(values)
        low, high = np.quantile(self._drawn_deviations(totals, factors), _tails(level), axis=0)
        t = stats.t.ppf(_tails(level)[1], real.sum() - len(real))
        return np.maximum((high - low) / 2, t * self._standard_error(totals, factors))


FAMILY_LEVEL = 1 - 0.05 / 12  # twelve verdicts together at 95 %


def _tails(level: float = 0.95) -> tuple[float, float]:
    return (1 - level) / 2, 1 - (1 - level) / 2


def _ranks(drawn: np.ndarray, counts: np.ndarray, stops: np.ndarray, at) -> np.ndarray:
    """Per draw and quantile, the rank (from 0) of the scan where the count first reaches it."""
    drawn = drawn.astype(np.float32)
    coarse = drawn @ counts[:, stops]
    out = np.empty((len(drawn), len(at)), dtype=int)
    for i, share in enumerate(at):
        needed = share * coarse[:, -1].astype(float)[:, None]
        stop = (coarse >= needed).argmax(axis=1)
        for s in np.unique(stop):
            rows, first = np.flatnonzero(stop == s), stops[s - 1] + 1 if s else 1
            fine = drawn[rows] @ counts[:, first : stops[s] + 1]
            out[rows, i] = first - 1 + (fine >= needed[rows]).argmax(axis=1)
    return out


def decisive(a: Interval, b: Interval) -> Interval:
    """The wider one, and the first if they are as wide as each other."""
    return b if b.upper - b.lower > a.upper - a.lower else a
