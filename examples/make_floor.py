"""Writes map.csv and scans.csv next to this file: a floor of 20 m x 20 m with 14 access points,
all made up.

The map has 12 scans at each of 36 places. Of the 12 scans to check, the last four had two APs
raised by 25 dB; what was done to which is printed.

    python examples/make_floor.py
    tampered-aps check examples/map.csv examples/scans.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from tampered_aps.tampering import Setting, tamper

APS = 14
random = np.random.default_rng(3)
grid = np.array([(x, y) for x in range(0, 24, 4) for y in range(0, 24, 4)], dtype=float)
ap_xy = random.uniform(-2, 22, (APS, 2))
power = random.uniform(-38, -30, APS)
fading = random.normal(0, 3, (len(grid), APS))  # walls and furniture, a value per place and AP


def distance(a, b):
    return np.hypot(a[:, None, 0] - b[:, 0], a[:, None, 1] - b[:, 1])


def scan(xy):
    level = power - 28 * np.log10(np.maximum(distance(xy, ap_xy), 1))
    level += fading[distance(xy, grid).argmin(axis=1)] + random.normal(0, 2.5, level.shape)
    return np.where(level < -72, np.nan, np.round(level))


names = [f"ap{i:02d}" for i in range(1, APS + 1)]
places = np.repeat(grid, 12, axis=0)
mapped = pd.DataFrame(scan(places), columns=names, dtype="Int64")
mapped.insert(0, "x", places[:, 0])
mapped.insert(1, "y", places[:, 1])

levels = scan(random.uniform(1, 19, (12, 2)))
hit = tamper(levels[8:], Setting("shift", 2, 25.0), seed=0, known=np.ones(APS, dtype=bool))
levels[8:] = hit.dbm
for row, touched in enumerate(hit.touched, start=9):
    print(f"scan {row}: 25 dB added to {' and '.join(np.array(names)[touched])}")

here = Path(__file__).parent
mapped.to_csv(here / "map.csv", index=False, lineterminator="\n")
pd.DataFrame(levels, columns=names, dtype="Int64").to_csv(
    here / "scans.csv", index=False, lineterminator="\n"
)
