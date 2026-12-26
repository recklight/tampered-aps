"""DLULIB (Nguyen-Huu et al. 2026): three floors of a library, 17 APs, as Excel workbooks.

What -100 means is not written down. In the map part nothing lies below -99 and -100 fills 41 % of
the cells, so I take it as not heard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import Scans
from . import no_such_part

BOOKS = {"map": "Training_DLULIB_Floor{}_All_20.xlsx", "test": "Testing_DLULIB_Floor{}.xlsx"}


def read(folder: Path, part: str) -> Scans:
    if part not in BOOKS:
        raise no_such_part("dlu_library", part)
    sheets = []
    for floor in (1, 2, 3):
        path = folder / "DATASET_DLULIB" / f"DLULIB_Floor_{floor}" / BOOKS[part].format(floor)
        sheet = pd.read_excel(path)
        if set(sheet["FloorID"]) != {floor}:
            raise ValueError(f"{path.name}: not only floor {floor}")
        sheets.append(sheet)
    aps = [c for c in sheets[0] if str(c).upper().startswith("AP")]
    table = pd.concat(sheets, ignore_index=True)
    dbm = table[aps].to_numpy(np.float64, copy=True)
    dbm[dbm == -100] = np.nan
    storey = table["FloorID"].to_numpy(int)
    phone = table["Smartphones"].to_numpy(str)
    return Scans(dbm, table[["X", "Y"]].to_numpy(float), storey.astype(str), storey, aps, phone)
