"""TUJI1 (Klus et al. 2024): five phones at the same points of one floor.

Nine test scans of the tabS7 repeat a training scan of that phone reading by reading, at another
point. On a map with this phone they would meet themselves, so `read` leaves them out of the test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import Scans
from . import no_such_part

FILES = {"map": "training", "test": "testing"}


def _whole(folder: Path, part: str) -> tuple[np.ndarray, np.ndarray]:
    dbm = np.loadtxt(folder / f"RSS_{FILES[part]}.csv", delimiter=",", ndmin=2)
    dbm[dbm == 100] = np.nan
    return dbm, np.loadtxt(folder / f"Coordinates_{FILES[part]}.csv", delimiter=",", ndmin=2)


def read(folder: Path, part: str) -> Scans:
    if part not in FILES:
        raise no_such_part("tuji_phones", part)
    folder = folder / "DATASET"
    labels = pd.read_csv(folder / "Device_labels.csv")
    name = dict(zip(labels["Label"], labels["Device"]))
    dbm, at = _whole(folder, part)  # x, y, three columns of zeros, number of the phone
    if at[:, 2:5].any():
        raise ValueError(f"TUJI1, {part}: height, building or floor is not 0")
    if part == "test":
        old, old_at = _whole(folder, "map")
        known = {(p, row.tobytes()) for p, row in zip(old_at[:, 5], old)}
        fresh = [(p, row.tobytes()) not in known for p, row in zip(at[:, 5], dbm)]
        dbm, at = dbm[fresh], at[fresh]
    n = len(at)
    aps = [f"AP{i:03d}" for i in range(1, dbm.shape[1] + 1)]
    phone = np.array([name[int(p)] for p in at[:, 5]])
    return Scans(dbm, at[:, :2], np.full(n, "0"), np.zeros(n, dtype=int), aps, phone)
