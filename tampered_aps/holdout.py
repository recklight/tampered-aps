"""Splitting the scans of a map to find settings on it, without looking at a test scan.

A place is given by its number (`radiomap.number_places`). "seen" scans are at a place that the map
has too, "new" ones are not. Every function has a random generator of its own, so none depends on
what ran before it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .radiomap import rows_by_place


class MockTest(NamedTuple):
    map_rows: np.ndarray
    test_rows: np.ndarray
    kind: np.ndarray  # "seen" or "new", for every test row


def mock_test(
    place: np.ndarray, whole_places: bool, half_the_scans: bool, seed: int = 0
) -> MockTest:
    """A third of the places with all their scans, or half of the scans at every place, or both:
    first the places, then half of the scans at the others."""
    random = np.random.default_rng(seed)
    numbers = random.permutation(np.unique(place))
    away = numbers[: len(numbers) // 3 if whole_places else 0]
    is_new = np.isin(place, away)
    in_test = is_new.copy()
    if half_the_scans:
        for number, rows in rows_by_place(place):
            if number not in away:
                in_test[random.permutation(rows)[: len(rows) // 2]] = True
    test = np.flatnonzero(in_test)
    return MockTest(np.flatnonzero(~in_test), test, np.where(is_new[test], "new", "seen"))


def deal(place: np.ndarray, whole_places: bool, hands: int = 5, seed: int = 0) -> np.ndarray:
    """The fold of every row. Dealing whole places leaves them out of the map of their fold,
    dealing the scans of every place leaves the place in."""
    random = np.random.default_rng(seed)
    fold = np.empty(len(place), dtype=int)
    if whole_places:
        numbers, code = np.unique(place, return_inverse=True)
        order = np.argsort(random.permutation(len(numbers)))
        fold[:] = order[code.ravel()] % hands
    else:
        for _, rows in rows_by_place(place):
            fold[random.permutation(rows)] = np.arange(len(rows)) % hands
    return fold


def split_in_two(place: np.ndarray, kind: np.ndarray, seed: int = 0) -> np.ndarray:
    """0 or 1 for every row, by place and separately for seen and new ones. The per-AP check judges
    one half by the reference values of the other."""
    side = np.ones(len(place), dtype=int)
    for k in np.unique(kind):
        numbers = np.random.default_rng(seed).permutation(np.unique(place[kind == k]))
        side[(kind == k) & np.isin(place, numbers[: len(numbers) // 2])] = 0
    return side


def thin(place: np.ndarray, kind: np.ndarray, most: dict[str, int], seed: int = 0) -> np.ndarray:
    """Which rows stay when a place keeps `most[kind]` of its scans. A kind that is not listed
    keeps all."""
    random = np.random.default_rng(seed)
    stays = np.zeros(len(place), dtype=bool)
    for _, rows in rows_by_place(place):
        n = most.get(str(kind[rows[0]]), len(rows))
        stays[rows if len(rows) <= n else random.choice(rows, n, replace=False)] = True
    return stays
