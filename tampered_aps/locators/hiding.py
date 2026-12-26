"""Hide the suspicious APs from a method that cannot judge them itself.

M-IDM gives every AP a probability of being tampered with. Twenty copies of the scan lose each AP
with its probability, the method locates all of them, and the answers are pooled. In the even
version all APs of a scan go with the same probability, their mean. It shows whether it helps to
know which ones to hide.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .gaussian import SubsetSums, log_subset_sums, normalised

COPIES = 20


def suspicion(logs: np.ndarray) -> np.ndarray:
    """The probability of every AP, from its log densities (places x APs).

    An AP is left alone in those subsets that contain it. For one M and one place their part of the
    sum is the AP's density times the sum over the subsets of N - M - 1 of the others. That is
    averaged over the places with the posterior, and over M with W(M).
    """
    of_all = SubsetSums(logs)
    n = of_all.aps
    kept = np.arange(n, 0, -1)  # N - M for M = 0 to N - 1
    posterior = normalised(of_all.sums[kept])
    m_weight = of_all.peaks / of_all.peaks.sum()
    out = np.empty(n)
    for ap in range(n):
        others = log_subset_sums(np.delete(logs, ap, axis=1), n - 1)
        alone = np.exp(logs[:, ap] + others[kept - 1] - of_all.sums[kept])
        out[ap] = m_weight @ (posterior * (1 - alone.clip(0, 1))).sum(axis=1)
    return out


def _agree(floor: np.ndarray, xy: np.ndarray, whole_floor, whole_xy) -> tuple[object, np.ndarray]:
    names, copies = np.unique(floor, return_counts=True)
    most = names[copies == copies.max()]
    winner = most[0] if len(most) == 1 else whole_floor
    agree = floor == winner
    return winner, xy[agree].mean(axis=0) if agree.any() else whole_xy


def locate_with_hidden(
    scans: np.ndarray,
    suspicions: list[np.ndarray],
    locate: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    even: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """`suspicions[i]` belongs to the APs that scan i hears, `locate` takes scans and gives floors
    and positions. Both versions use the same random numbers."""
    random = np.random.default_rng(0)
    copies = np.repeat(scans, COPIES, axis=0)
    for i, (scan, chance) in enumerate(zip(scans, suspicions)):
        aps = np.flatnonzero(~np.isnan(scan))
        gone = random.random((COPIES, len(aps))) < (chance.mean() if even else chance)
        copy, ap = np.nonzero(gone)
        copies[i * COPIES + copy, aps[ap]] = np.nan
    floor, xy = locate(copies)
    pooled = [
        _agree(*copy_answers, *whole)
        for *copy_answers, whole in zip(
            floor.reshape(-1, COPIES), xy.reshape(-1, COPIES, 2), zip(*locate(scans))
        )
    ]
    return np.array([f for f, _ in pooled]), np.array([p for _, p in pooled]).reshape(-1, 2)
