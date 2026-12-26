"""Site surveys of the University of Minho (Silva et al. 2022), one floor.

Every survey is a folder named by its date. `rssis.csv` lists, line by line, only the APs that were
heard, as `AP:level`. The data come without a split. The map is the first survey that covers all 49
places; "test" are the six of the half year after it, "before" the two from before it. There are
three more, from 2020, that I leave alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..radiomap import Scans
from . import no_such_part

MAP = "2019-06-11"
BEFORE = ("2019-02-19", "2019-03-25")
TEST = ("2019-07-03", "2019-07-29", "2019-09-11", "2019-10-09", "2019-11-13", "2019-12-11")


def read(folder: Path, part: str) -> Scans:
    root = folder / "UM_DSI_DB_v1.1.0_full" / "data" / "site_surveys"
    surveys = {"map": [MAP], "test": TEST, "before": BEFORE}
    if part not in surveys:
        raise no_such_part("uminho", part)
    dates = surveys[part]
    heard, places, date_of = [], [], []
    for date in dates:
        lines = (root / date / "rssis.csv").read_text(encoding="ascii").splitlines()
        at = np.loadtxt(root / date / "coordinates.csv", delimiter=",", ndmin=2)
        if len(lines) != len(at):
            raise ValueError(f"{date}: {len(lines)} scans at {len(at)} positions")
        heard += [dict(entry.split(":") for entry in line.split(",") if entry) for line in lines]
        places.append(at)
        date_of += [date] * len(lines)
    aps = sorted(set().union(*heard))
    column = {ap: i for i, ap in enumerate(aps)}
    dbm = np.full((len(heard), len(aps)), np.nan)
    for row, entries in enumerate(heard):
        dbm[row, [column[ap] for ap in entries]] = [float(level) for level in entries.values()]
    places = np.vstack(places)
    if len(set(places[:, 2])) > 1:
        raise ValueError(f"{part}: more than one height, but there should be one floor")
    n = len(places)
    floor, storey, phone = np.full(n, "0"), np.zeros(n, dtype=int), np.full(n, "")
    return Scans(dbm, places[:, :2], floor, storey, aps, phone, np.array(date_of))
