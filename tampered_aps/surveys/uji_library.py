"""UJI library, version 2.2 (Mendoza-Silva et al. 2018): 25 months on two floors.

Months are folders `db/01` to `db/25`. The files of one go by `trn01`, `trn02`, ... and `tst01`,
..., and each comes in three pieces: `rss` (one column per AP, 100 where it was not heard), `crd`
(x, y, floor) and `tms` (time). The parts are "map" and "test" (month 1) and "month-02" to
"month-25" (the test files of that month).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..radiomap import Scans
from . import no_such_part

STOREYS = {"3": 0, "5": 1}  # neighbours in spite of their numbers


def phone_of(month: int, file: str) -> str:
    """According to the Readme the second phone, a Galaxy A5, was used in month 25 only."""
    second = month == 25 and (file == "trn02" or "tst06" <= file <= "tst99")
    return "A5" if second else "S3"


def read(folder: Path, part: str) -> Scans:
    if part in ("map", "test"):
        month = 1
    elif part.startswith("month-") and part[6:].isdigit():
        month = int(part[6:])
    else:
        raise no_such_part("uji_library", part)
    at = folder / "db" / f"{month:02d}"
    files = [p.name[:5] for p in sorted(at.glob("trn*rss.csv" if part == "map" else "tst*rss.csv"))]
    if not files:
        raise FileNotFoundError(f"no files for {part} in {at}")

    def pieces(end: str) -> list[np.ndarray]:
        return [np.loadtxt(at / f"{file}{end}.csv", delimiter=",", ndmin=2) for file in files]

    levels, places = pieces("rss"), np.vstack(pieces("crd"))
    days = np.concatenate([np.loadtxt(at / f"{f}tms.csv", dtype=str, ndmin=1) for f in files])
    lengths = [len(x) for x in levels]
    if sum(lengths) != len(places) or len(places) != len(days):
        raise ValueError(f"{at}: the pieces of {part} differ in length")
    columns = max(x.shape[1] for x in levels)
    dbm = np.vstack(
        [np.pad(x, ((0, 0), (0, columns - x.shape[1])), constant_values=100) for x in levels]
    )
    dbm[dbm == 100] = np.nan
    floor = places[:, 2].astype(int).astype(str)
    return Scans(
        dbm,
        places[:, :2],
        floor,
        np.array([STOREYS[f] for f in floor]),
        [f"AP{i:03d}" for i in range(1, columns + 1)],
        phone=np.repeat([phone_of(month, f) for f in files], lengths),
        group=np.repeat(files, lengths),
        day=np.array([f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days]),
    )
