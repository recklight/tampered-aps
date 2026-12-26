"""Test every AP of a scan against the map, and locate with the ones that fit.

The place is not known, so an AP is compared with all of them, weighted by how likely each is. For
that first guess I assume that nearly half of the APs are tampered with. How far an AP is off is
judged by reference values: the same number for untampered scans that the map has not seen. They
already contain that an AP pulls the guess towards itself, that readings are integers, and that
some APs were rarely heard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .gaussian import PlaceModel, log_subset_sums, normalised, product

Q = 0.05


class References:
    """`values` has one collection per kind of held-out scan ("seen", "new"), and `shares` says how
    much each counts."""

    def __init__(self, values: dict[str, np.ndarray], shares: dict[str, float]):
        self.shares = {kind: share for kind, share in shares.items() if share > 0}
        if empty := [kind for kind in self.shares if not len(values.get(kind, ()))]:
            raise ValueError(f"no reference values for {' and '.join(empty)} places")
        self.values = {kind: np.sort(values[kind]) for kind in self.shares}

    def p(self, off: np.ndarray) -> np.ndarray:
        out = np.zeros(len(off))
        for kind, share in self.shares.items():
            values = self.values[kind]
            as_far = len(values) - np.searchsorted(values, off)
            out += share * ((as_far + 1) / (len(values) + 1))
        return out


def benjamini_hochberg(p: np.ndarray, q: float = Q) -> np.ndarray:
    """All p up to the largest one that is at most q times its rank over their number."""
    ranked = np.sort(p)
    passes = ranked[ranked <= q * np.arange(1, len(p) + 1) / len(p)]
    return p <= passes[-1] if len(passes) else np.zeros(len(p), dtype=bool)


class Found(NamedTuple):
    floor: object
    xy: np.ndarray
    aps: np.ndarray  # columns of the APs that the scan hears
    rejected: np.ndarray  # for each of them
    off: np.ndarray  # how far each was off in the first round
    guess: np.ndarray  # the weights of the places in the first round


@dataclass(frozen=True)
class PerApCheck:
    """With its default settings this is the check; every other setting changes one part of it."""

    best_place_only: bool = False
    one_sd: bool = False
    fixed_p: bool = False  # p < Q for every AP instead of Benjamini-Hochberg
    rounds: int = 2

    def how_far(self, model: PlaceModel, scan, aps, guess) -> np.ndarray:
        """Per AP, the difference from the mean in standard deviations."""
        sd = model.common_sd if self.one_sd else model.sd[:, aps]
        off = np.abs((scan[aps] - model.mean[:, aps]) / sd)
        return off[guess.argmax()] if self.best_place_only else guess @ off

    def first_round(self, model: PlaceModel, scan):
        aps, logs = model.log_density(scan)
        kept = len(aps) - (len(aps) - 1) // 2
        guess = normalised(log_subset_sums(logs, kept)[kept])
        return aps, logs, guess, self.how_far(model, scan, aps, guess)

    def _unlikely(self, off: np.ndarray, references: References) -> np.ndarray:
        p = references.p(off)
        return p < Q if self.fixed_p else benjamini_hochberg(p)

    def __call__(self, model: PlaceModel, scan: np.ndarray, references: References) -> Found:
        aps, logs, guess, off = self.first_round(model, scan)
        rejected = self._unlikely(off, references)
        if self.rounds == 2 and rejected.any() and not rejected.all():
            left = np.flatnonzero(~rejected)
            again = self.how_far(model, scan, aps[left], product(logs[:, left]))
            rejected[left] = self._unlikely(again, references)
        # with every AP rejected all places weigh the same
        return Found(*model.answer(product(logs[:, ~rejected])), aps, rejected, off, guess)


def rarely_heard(model: PlaceModel, found: Found) -> np.ndarray:
    """Per AP of the scan: at least half of the first guess is on places that heard it less than
    twice, so it is mostly compared with a made-up mean."""
    return found.guess @ (model.readings[:, found.aps] < 2) >= 0.5
