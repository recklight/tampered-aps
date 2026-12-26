"""Boosted trees and small neural networks, and the three ways to train them.

The floor is a classification. The position is a regression of its own for every floor, trained on
the scans of that floor. Training on copies of the scans is a way to prepare a model for APs that
go missing or change.
"""

from __future__ import annotations

import numpy as np

from ..radiomap import scaled
from ..tampering import FAINTEST_HEARD_DBM, LOUDEST_DBM

THREADS = 2  # the trees come out the same only for the same number of threads
TREES = {
    "learning_rate": 0.05,
    "colsample_bytree": 0.8,
    "random_state": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
NET = {"hidden_layer_sizes": (256, 128), "activation": "relu", "early_stopping": True}
NET_SEEDS = (0, 1, 2)
TRAININGS = ("clean", "dropped", "shifted")

COPIES = 5
DROPPED = 0.2  # chance of every heard AP to be missing in a copy
SHIFTED_APS = (1, 2, 3, 4, 5)
SHIFTS_DB = (-20.0, -10.0, 10.0, 20.0)
FIRST_SHIFT_SEED = 5  # the test uses 0 to 4


def _with_missing(dbm: np.ndarray, random: np.random.Generator) -> np.ndarray:
    return np.where(random.random(dbm.shape) < DROPPED, np.nan, dbm)


def _with_shifts(dbm: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """Like the kind "shift" in `tampering`, except that number and size are drawn for every
    scan."""
    aps = random.choice(SHIFTED_APS, len(dbm))[:, None]
    db = random.choice(SHIFTS_DB, len(dbm))[:, None]
    heard = ~np.isnan(dbm)
    ticket = np.where(heard, random.random(dbm.shape), np.inf)
    place_in_line = ticket.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
    hit = heard & (place_in_line < aps) & (heard.sum(axis=1, keepdims=True) >= aps + 2)
    moved = np.minimum(dbm + db, LOUDEST_DBM)
    return np.where(hit, np.where(moved < FAINTEST_HEARD_DBM, np.nan, moved), dbm)


def with_copies(dbm: np.ndarray, floor: np.ndarray, xy: np.ndarray, training: str):
    """The map scans and what the training adds to them: levels, floors and positions."""
    if training == "clean":
        copies = []
    elif training == "dropped":
        random = np.random.default_rng(0)  # one generator for all copies
        copies = [_with_missing(dbm, random) for _ in range(COPIES)]
    elif training == "shifted":
        seeds = range(FIRST_SHIFT_SEED, FIRST_SHIFT_SEED + COPIES)
        copies = [_with_shifts(dbm, np.random.default_rng(seed)) for seed in seeds]
    else:
        raise ValueError(f"no training {training!r}; there are {', '.join(TRAININGS)}")
    times = 1 + len(copies)
    return np.concatenate([dbm, *copies]), np.tile(floor, times), np.tile(xy, (times, 1))


class _PerFloor:
    """What trees and networks have in common. They work on `radiomap.scaled` levels."""

    def fit(self, levels: np.ndarray, floor: np.ndarray, xy: np.ndarray):
        self.floors, code = np.unique(floor, return_inverse=True)
        self.which_floor = self._classifier(levels, code) if len(self.floors) > 1 else None
        self.where = [
            self._regressor(levels[code == i], xy[code == i]) for i in range(len(self.floors))
        ]
        return self

    def predict(self, levels: np.ndarray, **limit) -> tuple[np.ndarray, np.ndarray]:
        code = np.zeros(len(levels), dtype=int)
        if self.which_floor is not None:
            code[:] = self._classify(levels, **limit)
        xy = np.empty((len(levels), 2))
        for i in np.unique(code):
            on = code == i
            xy[on] = self._locate(self.where[i], levels[on], **limit)
        return self.floors[code], xy


class Trees(_PerFloor):
    def __init__(self, leaves: int, trees: int):
        self.size = {"num_leaves": leaves, "n_estimators": trees}

    def _new(self, kind):
        import lightgbm

        return getattr(lightgbm, kind)(**TREES, **self.size, n_jobs=THREADS)

    def _classifier(self, levels, code):
        return self._new("LGBMClassifier").fit(levels, code)

    def _regressor(self, levels, xy):
        return [self._new("LGBMRegressor").fit(levels, along) for along in xy.T]

    def _classify(self, levels, trees: int | None = None):
        return self.which_floor.predict(levels, num_iteration=trees)

    def _locate(self, where, levels, trees: int | None = None):
        """With `trees`, the first ones only. That is how one fit answers for several sizes."""
        return np.stack([axis.predict(levels, num_iteration=trees) for axis in where], axis=1)


class Nets(_PerFloor):
    """The mean of three networks that differ in their seed."""

    def _all(self, kind, levels, wanted):
        from sklearn import neural_network

        make = getattr(neural_network, kind)
        return [make(**NET, random_state=seed).fit(levels, wanted) for seed in NET_SEEDS]

    def _classifier(self, levels, code):
        return self._all("MLPClassifier", levels, code)

    def _regressor(self, levels, xy):
        """Trained on standardized positions, because those of UJIIndoorLoc are in the millions of
        metres."""
        middle, spread = xy.mean(axis=0), xy.std(axis=0) + 1e-9
        return self._all("MLPRegressor", levels, (xy - middle) / spread), middle, spread

    def _classify(self, levels):
        return np.mean([net.predict_proba(levels) for net in self.which_floor], axis=0).argmax(
            axis=1
        )

    def _locate(self, where, levels):
        nets, middle, spread = where
        return np.mean([net.predict(levels) for net in nets], axis=0) * spread + middle


def train(model, dbm, floor, xy, known: np.ndarray, training: str):
    """`model` fitted on the map scans prepared for `training`."""
    dbm, floor, xy = with_copies(dbm, floor, xy, training)
    return model.fit(scaled(dbm, known), floor, xy)
