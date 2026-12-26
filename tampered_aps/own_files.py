"""The per-AP check on your own map and scans, from two CSV files with one row per scan.

Every AP has a column with its level in dBm, empty where it was not heard. The map also needs the
position in metres, and several scans at each. All settings are found on the map: a third of its
places is held out, like the places that the scans will come from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import MapScans, Mock, Relation, collect_references, pooled, smallest_sd
from .locators.per_ap import PerApCheck, Q
from .radiomap import FEWEST_APS, Scans, forget_unknown

LOWEST_DBM = -120.0
AT_NEW_PLACES = Relation(seen_share=0.0, whole_places=True, half_the_scans=False)
AT_MAP_PLACES = Relation(seen_share=1.0, whole_places=False, half_the_scans=True)


@dataclass(frozen=True)
class Columns:
    """The columns that are not APs, and the number that stands for an AP that was not heard."""

    x: str = "x"
    y: str = "y"
    floor: str | None = None
    unheard: float | None = None


def read(path: Path, columns: Columns, is_map: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The levels, and the position with the floor. Only a map has to have the latter."""
    # with equal names pandas would number them, and compare one AP with another
    header = pd.read_csv(path, header=None, nrows=1, dtype=str).iloc[0].dropna()
    if twice := sorted(set(header[header.duplicated()])):
        raise ValueError(f"{path}: more than one column is called {', '.join(twice)}")
    table = pd.read_csv(path)
    # with more cells than names, pandas takes the first column for names of the rows
    shifted = not isinstance(table.index, pd.RangeIndex)
    if shifted:
        raise ValueError(f"{path}: the rows have more cells than the header")
    named = [c for c in (columns.x, columns.y, columns.floor) if c]
    if is_map and (absent := [c for c in named if c not in table]):
        raise ValueError(f"{path} has no column {' or '.join(absent)}")
    where = table[[c for c in named if c in table]]
    if is_map and where.isna().any(axis=None):
        raise ValueError(
            f"{path}: row {int(where.isna().any(axis=1).idxmax()) + 1} has no full position"
        )
    levels = table.drop(columns=where.columns)
    for name, column in levels.items():
        if not pd.api.types.is_numeric_dtype(column):
            raise ValueError(f"{path}: column {name} is neither an AP nor named as something else")
    if columns.unheard is not None:
        levels = levels.where(levels != columns.unheard)
    levels = levels.astype(float)
    strange = np.argwhere(((levels >= 0) | (levels < LOWEST_DBM)).to_numpy())
    if len(strange):
        row, column = strange[0]
        name = levels.columns[column]
        raise ValueError(
            f"{path}: {name} is {levels.iloc[row, column]:g} in row {row + 1}, which no phone "
            f"reports in dBm ({len(strange)} such cells). If {name} is not an AP, name it with "
            "--x, --y or --floor or take it out. If the number means that the AP was not heard, "
            "pass it as --unheard"
        )
    return levels, where


def as_scans(levels: pd.DataFrame, where: pd.DataFrame, columns: Columns) -> Scans:
    if columns.floor:
        floor = where[columns.floor].astype(str).to_numpy(str)
        # floors in the order of their numbers, or of their names if they have none
        storey = where[columns.floor].rank(method="dense").to_numpy(int)
    else:
        floor, storey = np.full(len(where), ""), np.zeros(len(where), dtype=int)
    xy = where[[columns.x, columns.y]].to_numpy(float)
    return Scans(levels.to_numpy(), xy, floor, storey, list(levels.columns))


@dataclass
class CheckedScans:
    table: pd.DataFrame  # one row per scan
    held_out: int  # scans of the map that were checked on the rest of it
    false_alarms: int  # how many of them were flagged
    ignored: list[str]  # APs of the scans that the map does not have
    doubts: list[str] = field(default_factory=list)  # what looks odd in the files

    def __str__(self) -> str:
        judged = self.table["aps"] >= FEWEST_APS
        lost = int((judged & self.table["x"].isna()).sum())
        flagged = self.table[self.table["suspicious"] != ""]
        share = self.false_alarms / self.held_out
        lines = [f"{len(flagged)} of {int(judged.sum())} scans have suspicious APs."]
        lines.append(
            f"On the map itself, {self.false_alarms} of {self.held_out} held-out scans were"
        )
        lines[-1] += f" flagged ({share:.1%}), though nobody tampered with them."
        lines.append(
            "That is one map against itself. Expect more with another phone or months later."
        )
        if lost:
            lines.append(
                f"{lost} scans fit nowhere: every AP is suspicious, so they have no position."
            )
        if not judged.all():
            few = int((~judged).sum())
            lines.append(
                f"{few} scans hear fewer than {FEWEST_APS} APs of the map and were left out."
            )
        if self.ignored:
            lines.append(
                f"{len(self.ignored)} APs of the scans are not on the map and were ignored."
            )
        lines += self.doubts
        if len(flagged):
            lines += ["", flagged.head(20).to_string(index=False)]
        if len(flagged) > 20:
            lines.append(f"... and {len(flagged) - 20} more")
        return "\n".join(lines)


def check(
    map_file: Path, scans_file: Path, columns: Columns, relation: Relation = AT_NEW_PLACES
) -> CheckedScans:
    mapped, _ = as_scans(*read(map_file, columns, is_map=True), columns).without_empty()
    levels, _ = read(scans_file, columns, is_map=False)
    if len(mapped) and np.ptp(mapped.xy, axis=0).max() < 1:
        raise ValueError(f"{map_file}: x and y span less than a metre. Are they degrees?")
    whole = MapScans.of(mapped)
    doubts = what_looks_odd(map_file, whole, scans_file, levels)
    # both halves of the held-out places need one, and for new places only a third is held out
    fewest = 6 if relation.whole_places else 3
    if len(np.unique(whole.place)) < fewest:
        raise ValueError(f"{map_file}: the map needs at least {fewest} places")

    mock = Mock(whole, relation)
    if not all((mock.counts & (mock.half == half)).any() for half in (0, 1)):
        raise ValueError(
            f"{map_file}: too few held-out scans hear {FEWEST_APS} APs of the rest of the map"
        )
    least_sd, _ = smallest_sd(mock)
    halves = collect_references(mock, mock.map.gaussians(least_sd))
    references = pooled(halves, relation)

    out = np.full((len(levels), len(mapped.aps)), np.nan)
    shared = [i for i, ap in enumerate(mapped.aps) if ap in levels]
    if not shared:
        raise ValueError(f"{scans_file} and {map_file} have no AP in common")
    out[:, shared] = levels[[mapped.aps[i] for i in shared]].to_numpy()
    out = forget_unknown(out, whole.known)
    heard = (~np.isnan(out)).sum(axis=1)
    # The smallest p there is has to pass Benjamini-Hochberg in the scan with the most APs. For the
    # share of false alarms that goes for each half, or the share would be 0 whatever the map.
    smallest = max(pooled([half], relation).p(np.array([np.inf]))[0] for half in halves)
    if smallest > Q / max(heard.max(initial=1), 1):
        raise ValueError(
            f"{map_file} gives too few held-out readings ({round(1 / smallest) - 1} in the smaller "
            f"half) to find a single forged AP among {heard.max()}; about "
            f"{int(heard.max() / Q)} are needed in each"
        )

    test, model = PerApCheck(), whole.gaussians(least_sd)
    rows = []
    for number, (scan, aps) in enumerate(zip(out, heard), start=1):
        row = {"scan": number, "x": np.nan, "y": np.nan, "floor": "", "aps": aps, "suspicious": ""}
        if aps >= FEWEST_APS:
            found = test(model, scan, references)
            names = [mapped.aps[i] for i in found.aps[found.rejected]]
            row["suspicious"] = " ".join(names)
            if not found.rejected.all():  # nothing is left to locate with otherwise
                row |= {"x": found.xy[0], "y": found.xy[1], "floor": found.floor}
        rows.append(row)
    table = pd.DataFrame(rows).round({"x": 2, "y": 2})
    if not columns.floor:
        table = table.drop(columns="floor")
    return CheckedScans(
        table,
        int(mock.counts.sum()),
        check_held_out(mock, least_sd, halves),
        [ap for ap in levels if ap not in mapped.aps],
        doubts,
    )


def what_looks_odd(map_file: Path, whole: MapScans, scans_file: Path, levels) -> list[str]:
    """Refuses a map without a spread at any place. What may be right is only said."""
    scans = np.unique(whole.place, return_counts=True)[1]
    if single := int((scans == 1).sum()):
        said = f"{map_file} has a single scan at {single} of {len(scans)} places."
        if single == len(scans):
            raise ValueError(
                f"{said} The check needs several at each, with exactly the same x and y"
            )
    out = [f"{said} They count as if nothing had been heard there."] if single else []
    for file, heard in ((map_file, whole.scans.heard), (scans_file, levels.notna().to_numpy())):
        if heard.all():
            out.append(
                f"Every AP is heard in every scan of {file}. If it writes a number for an AP that "
                "was not heard, pass that as --unheard."
            )
    return out


def check_held_out(mock: Mock, least_sd: float, halves) -> int:
    """How many untampered scans are flagged when each half is judged by the other."""
    test, model, flagged = PerApCheck(), mock.map.gaussians(least_sd), 0
    for half in (0, 1):
        references = pooled([halves[1 - half]], mock.relation)
        for row in np.flatnonzero(mock.counts & (mock.half == half)):
            flagged += test(model, mock.test.dbm[row], references).rejected.any()
    return int(flagged)
