"""A made-up house to test on: places on a grid, and APs whose level falls with the distance."""

from __future__ import annotations

import numpy as np

from tampered_aps.calibration import MapScans, Relation
from tampered_aps.radiomap import Scans

NEW_PLACES = Relation(seen_share=0.0, whole_places=True, half_the_scans=False)
SEEN_PLACES = Relation(seen_share=1.0, whole_places=False, half_the_scans=True)


class House:
    def __init__(self, side=5, step=4.0, aps=14, floors=("1",), seed=0):
        self.random = np.random.default_rng(seed)
        axis = np.arange(side) * step
        grid = np.array([(x, y) for x in axis for y in axis])
        self.xy = np.tile(grid, (len(floors), 1))
        self.floor = np.repeat(floors, len(grid))
        self.storey = np.repeat(np.arange(len(floors)), len(grid))
        self.names = [f"ap{i:02d}" for i in range(aps)]
        at = self.random.uniform(-step, side * step, (aps, 2))
        away = np.hypot(self.xy[:, None, 0] - at[:, 0], self.xy[:, None, 1] - at[:, 1])
        ap_storey = np.arange(aps) % len(floors)
        through = 14.0 * np.abs(self.storey[:, None] - ap_storey)
        fading = self.random.normal(0, 3, away.shape)
        self.level = -34 - 26 * np.log10(np.maximum(away, 1)) - through + fading

    def scans(self, each: int, places=None, quietest=-66.0, louder=0.0, **more) -> Scans:
        """`each` scans at every place, or only at some."""
        places = np.arange(len(self.xy)) if places is None else np.asarray(places)
        at = np.repeat(places, each)
        dbm = np.round(
            self.level[at] + louder + self.random.normal(0, 2, (len(at), len(self.names)))
        )
        dbm[dbm < quietest] = np.nan
        return Scans(dbm, self.xy[at], self.floor[at], self.storey[at], self.names, **more)


def a_map(each=8, **house) -> tuple[House, MapScans]:
    made = House(**house)
    return made, MapScans.of(made.scans(each))
