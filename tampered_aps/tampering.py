"""Five ways to tamper with the APs of a scan, all of them simulated.

`shift` moves a reading, `random` replaces it, `copied` gives the AP the reading of another one of
the same scan plus up to 10 dB and takes that other one away, `silenced` takes the AP away, and
`ghost` lets APs of the map turn up that the scan did not hear.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

LOUDEST_DBM = -10.0  # a tampered reading does not go above
FAINTEST_HEARD_DBM = -100.0  # below, the AP counts as not heard
MADE_UP_DBM = (-70.0, -30.0)  # Machaj et al. 2024, their first scenario
LOUDER_THAN_COPIED_DB = (0.0, 10.0)
KINDS = ("shift", "random", "copied", "silenced", "ghost")


class Setting(NamedTuple):
    kind: str
    aps: int  # how many are tampered with
    db: float | None = None  # only for a shift

    def __str__(self) -> str:
        size = "" if self.db is None else f"{self.db:+.0f}dB"
        return f"{self.kind}{size}_{self.aps}ap"


class Tampered(NamedTuple):
    dbm: np.ndarray  # a scan that cannot take part comes back as it was
    touched: np.ndarray  # scans x APs: the reading was tampered with
    able: np.ndarray  # scans that take part
    capped: int  # readings that ended lower because of LOUDEST_DBM
    faded: int  # readings that fell below FAINTEST_HEARD_DBM


def can_take(dbm: np.ndarray, setting: Setting, known: np.ndarray) -> np.ndarray:
    """At least two APs have to be left alone, so that something remains to locate with."""
    heard = ~np.isnan(dbm)
    needed = setting.aps * (2 if setting.kind == "copied" else 1) + 2
    able = heard.sum(axis=1) >= needed
    if setting.kind == "ghost":
        able &= (known & ~heard).sum(axis=1) >= setting.aps
    return able


def tamper(dbm: np.ndarray, setting: Setting, seed: int, known: np.ndarray) -> Tampered:
    """`known` marks the APs of the map; the scans hold no others.

    Every cell gets a random number first and the lowest numbers of a scan are hit. One seed
    therefore hits the same APs whatever is done to them, and with fewer APs it hits some of those.
    """
    kind, m, db = setting
    if kind not in KINDS or (kind == "shift") != (db is not None):
        raise ValueError(f"no such tampering: {tuple(setting)}")
    n = len(dbm)
    random = np.random.default_rng(seed)
    ticket = random.random(dbm.shape)
    heard = ~np.isnan(dbm)
    candidates = (known & ~heard) if kind == "ghost" else heard
    ranked = np.argsort(np.where(candidates, ticket, np.inf), axis=1, kind="stable")

    able = can_take(dbm, setting, known)
    row = np.flatnonzero(able)
    hit = ranked[row, :m]
    at = row[:, None], hit
    before, out = dbm[at], dbm.copy()
    if kind == "shift":
        after = before + db
    elif kind == "silenced":
        after = np.full(hit.shape, np.nan)
    elif kind == "copied":
        source = row[:, None], ranked[row, m : 2 * m]
        after = dbm[source] + random.uniform(*LOUDER_THAN_COPIED_DB, size=(n, m))[row]
        out[source] = np.nan
    else:
        after = random.uniform(*MADE_UP_DBM, size=(n, m))[row]

    # UJIIndoorLoc has readings of 0 dBm, which come back lower from a shift upwards
    capped = int(((after > LOUDEST_DBM) & (before > LOUDEST_DBM)).sum())
    after = np.minimum(after, LOUDEST_DBM)
    faded = after < FAINTEST_HEARD_DBM
    out[at] = np.where(faded, np.nan, after)
    touched = np.zeros(dbm.shape, dtype=bool)
    touched[at] = True
    return Tampered(out, touched, able, capped, int(faded.sum()))
