"""UJIIndoorLoc (Torres-Sospedra et al. 2014): three buildings with four or five floors.

The test part of the authors is not public. As is common, "test" is their validation file here. The
positions are Web Mercator metres, which are 1.305 times too long at that latitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import Scans
from . import no_such_part

FILES = {"map": "trainingData.csv", "test": "validationData.csv"}


def read(folder: Path, part: str) -> Scans:
    if part not in FILES:
        raise no_such_part("uji_buildings", part)
    table = pd.read_csv(folder / "UJIndoorLoc" / FILES[part])
    aps = [c for c in table if c.startswith("WAP")]
    dbm = table[aps].to_numpy(np.float64, copy=True)
    dbm[dbm == 100] = np.nan
    building, storey = table["BUILDINGID"].to_numpy(int), table["FLOOR"].to_numpy(int)
    return Scans(
        dbm,
        table[["LONGITUDE", "LATITUDE"]].to_numpy(float),
        np.array([f"{b}-{s}" for b, s in zip(building, storey)]),
        storey,
        aps,
        phone=table["PHONEID"].to_numpy(str),
        group=np.array([f"building {b}" for b in building]),
    )
