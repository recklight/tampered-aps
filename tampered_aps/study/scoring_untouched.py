"""Tables and the figure of the second study: how often the detectors flag scans that nobody
tampered with.

Three things are measured for a detector: the share of the scans it flags untampered, the share it
flags under tampering (false alarms included), and what acting on it costs without tampering, as
the error minus that of the plain Bayesian product.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import FEWEST_APS
from ..tampering import Setting
from .bootstrap import Interval, PlaceDraws
from .predicting import PLANNED, Tampered, Untouched, map_without, month_part
from .scoring import AnswerReader, Counts, Evaluated, complete, count_unknown_aps, over_seeds

DETECTORS = ("check", "subset", "sfknn")
FLAGGED, UNDER, COST = "flagged", "flagged under tampering", "cost (m)"
UNDER_GHOSTS = "flagged with 3 ghosts"
COLUMNS = ["table", "scans_of", "group", "method", "quantity", "estimate", "lower", "upper"]
COLUMNS += ["count", "of", "places", "note"]
QUARTERS = ("fewest APs", "second quarter", "third quarter", "most APs")
NOTHING = Interval(np.nan, np.nan, np.nan)


class RowsOfDetectors(list):
    def enter(self, head, method, quantity, found, place=(), count="", of="", note="") -> None:
        self.append((*head, method, quantity, *found, count, of, len(np.unique(place)), note))


class Detections:
    """The test scans of a month or of a TUJI1 map, and per scan what each detector did to them."""

    def __init__(
        self, results: AnswerReader, survey: str, variant: str, ghosts: Setting, among=None
    ):
        """`among` are the APs of which a scan has to hear enough, if not all of the map."""
        study = results.study
        tested = self.tested = study.tested(survey, variant)
        self.place, self.kind, self.phone = tested.place, tested.kind, tested.scans.phone
        self.heard, self.seeds = tested.heard, len(study.seeds)
        calm, shifted, haunted = (
            results.evaluated(tested, survey, variant, s) for s in (None, study.main, ghosts)
        )
        usable = tested.heard if among is None else (~np.isnan(tested.dbm[:, among])).sum(axis=1)
        self.counts = usable >= FEWEST_APS
        self.complete = set(DETECTORS) <= set(calm.error)
        self.complete &= {"check", "subset"} <= set(shifted.error) and "sfknn" in haunted.error
        if not self.complete:
            return
        self.values = self._values(calm, shifted, haunted)
        self.flagged_aps = {"check": calm.rejected, "subset": calm.count["subset"][0]}

    @staticmethod
    def _values(calm: Evaluated, shifted: Evaluated, haunted: Evaluated) -> dict:
        out = {(name, FLAGGED): calm.suspects(name)[0] for name in DETECTORS}
        for name in ("check", "subset"):
            out[name, UNDER] = over_seeds(shifted.suspects(name))
            out[name, COST] = (calm.error[name] - calm.error["product"])[0]
        out["sfknn", UNDER_GHOSTS] = over_seeds(haunted.suspects("sfknn"))
        return out

    def size(self, quantity: str, values: np.ndarray) -> tuple:
        """How many scans are behind a share, and of how many. Under tampering every seed
        counts."""
        if quantity == COST:
            return "", len(values)
        times = 1 if quantity == FLAGGED else self.seeds
        return round(values.sum() * times), len(values) * times


def add_means(
    lines: RowsOfDetectors, head: tuple, batch: Detections, on: np.ndarray, only: str | None = None
) -> None:
    chosen = {key: v[on] for key, v in batch.values.items() if only in (None, key[1])}
    for keys, values, there in complete(chosen):
        place = batch.place[on][there]
        for i, found in enumerate(PlaceDraws(place, batch.kind[on][there]).mean(values)):
            lines.enter(head, *keys[i], found, place, *batch.size(keys[i][1], values[:, i]))


def score_group(
    lines: RowsOfDetectors, head: tuple, batch: Detections, on: np.ndarray, fewest_places: int
) -> None:
    """The three quantities for the scans in `on`, and what stands next to them."""
    on = on & batch.counts
    if not on.any():
        return
    add_flagged_aps(lines, head, batch, on)
    add_means(lines, head, batch, on)
    for name in ("check", "subset"):
        wrong = on & (batch.values[name, FLAGGED] == 1)
        place, found, note = batch.place[wrong], NOTHING, f"fewer than {fewest_places} places"
        if len(np.unique(place)) >= fewest_places:
            cost = batch.values[name, COST][wrong][:, None]
            found, note = PlaceDraws(place, batch.kind[wrong]).mean(cost)[0], ""
        size = int(wrong.sum()), int(on.sum())
        lines.enter(head, name, f"{COST} of the flagged scans", found, place, *size, note)


def add_flagged_aps(lines: RowsOfDetectors, head: tuple, batch: Detections, on: np.ndarray) -> None:
    """How many APs the scans hear, and the share of them that a detector takes as tampered
    with."""
    heard, place = batch.heard[on], batch.place[on]
    for name, q in (("lower quartile", 0.25), ("median", 0.5), ("upper quartile", 0.75)):
        found = Interval(float(np.quantile(heard, q)), np.nan, np.nan)
        lines.enter(head, "scans", f"APs heard, {name}", found, place, "", len(heard))
    flagged = np.stack([aps[on] for aps in batch.flagged_aps.values()], axis=1)
    shares = PlaceDraws(place, batch.kind[on]).ratio(flagged, np.stack([heard] * 2, axis=1))
    for name, found, count in zip(batch.flagged_aps, shares, flagged.sum(axis=0)):
        lines.enter(head, name, "APs flagged", found, place, int(count), int(heard.sum()))


class Months:
    """Month 1 comes from the main study, the others from this one. `quarters` are the quartiles of
    the APs heard in month 1, `mix` is how its scans fall into the four groups."""

    def __init__(self, batches: dict[int, Detections], relation):
        self.batches, self.shares = batches, relation.shares
        first = batches[1]
        self.quarters = np.quantile(first.heard[first.counts], (0.25, 0.5, 0.75))
        quarter = self.which_quarter(first.heard[first.counts])
        self.mix = np.bincount(quarter, minlength=4) / len(quarter)

    def which_quarter(self, heard: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.quarters, heard)

    def month_by_month(self, lines: RowsOfDetectors, fewest_places: int) -> None:
        for month, batch in self.batches.items():
            quarter = self.which_quarter(batch.heard)
            for phone in np.unique(batch.phone)[::-1]:
                on, name = batch.phone == phone, f"{phone}, month {month}"
                score_group(lines, ("months", name, "all"), batch, on, fewest_places)
                for q, group in enumerate(QUARTERS):
                    part = on & batch.counts & (quarter == q)
                    if part.any():
                        add_means(lines, ("months", name, group), batch, part, FLAGGED)

    def between_months(self, lines: RowsOfDetectors, planned: int) -> None:
        """Two years, another phone, and the months next to each other to compare the phone with.
        There should be `planned` of the last kind."""
        s3 = {month: (batch, batch.phone == "S3") for month, batch in self.batches.items()}
        steps = {name: [] for name in DETECTORS}
        for (month, before), (later, after) in pairwise(s3.items()):
            if later == month + 1:
                for name in DETECTORS:
                    step = self._later_minus_earlier(before, after, (name, FLAGGED))[0].estimate
                    if np.isfinite(step):  # not if a month has no answers
                        steps[name].append(step)
        for name, found in steps.items():
            if found:
                head = ("differences", "S3, a month minus the one before", "all")
                for which, value in (
                    ("smallest", min(found)),
                    ("median", float(np.median(found))),
                    ("largest", max(found)),
                ):
                    one = Interval(value, np.nan, np.nan)
                    lines.enter(
                        head, name, f"{FLAGGED}, {which}", one, note=f"{len(found)} differences"
                    )
        if 25 not in s3:
            return
        a5 = self.batches[25], self.batches[25].phone == "A5"
        for name, before, after in (
            ("S3, month 25 minus month 1", s3[1], s3[25]),
            ("month 25, A5 minus S3", s3[25], a5),
        ):
            head = ("differences", name, "all")
            for key in self.batches[25].values:
                found, places = self._later_minus_earlier(before, after, key)
                same_round = after is a5 and key[1] == FLAGGED
                note = next_to(found.estimate, steps[key[0]], planned) if same_round else ""
                lines.enter(head, *key, found, places, note=note)
            for method in DETECTORS:
                found, places, note = self._at_the_mix_of_month_1(before, after, method)
                lines.enter(
                    head, method, f"{FLAGGED}, APs heard as in month 1", found, places, note=note
                )

    @staticmethod
    def _mean_per_place(batch: Detections, on: np.ndarray, key) -> pd.DataFrame:
        """The mean of a quantity at every place, with the kind of the place."""
        on = on & batch.counts & np.isfinite(batch.values[key])
        scans = {"place": batch.place[on], "kind": batch.kind[on], "value": batch.values[key][on]}
        return pd.DataFrame(scans).groupby("place").agg({"kind": "first", "value": "mean"})

    def _later_minus_earlier(self, before, after, key) -> tuple[Interval, np.ndarray]:
        """After minus before, at the places that have scans in both. The kinds weigh what they do
        in the real test of month 1."""
        first, last = (self._mean_per_place(*side, key) for side in (before, after))
        place = first.index.intersection(last.index)
        if place.empty:
            return NOTHING, np.empty(0)
        first, last = first.loc[place], last.loc[place]
        places = PlaceDraws(place.to_numpy(str), first["kind"].to_numpy(str), self.shares)
        change = (last["value"] - first["value"]).to_numpy()
        return places.mean(change[:, None])[0], place

    def _at_the_mix_of_month_1(
        self, before, after, method: str
    ) -> tuple[Interval, np.ndarray, str]:
        """The difference in flagged scans if both sides heard as many APs per scan as month 1 did.

        Every side is taken apart into the four groups, which are then put together by `mix`.
        Within a kind all places weigh the same, as in `_later_minus_earlier`. A group that one side has no
        scans in is left out of both, in every draw anew."""
        key = method, FLAGGED
        common = np.intersect1d(
            *(self._mean_per_place(*side, key).index for side in (before, after))
        )
        if not len(common):
            return NOTHING, common, ""
        sides = []
        for batch, on in (before, after):
            on = on & batch.counts & np.isin(batch.place, common)
            places = PlaceDraws(batch.place[on], batch.kind[on])
            one = np.concatenate(
                [np.full(n, self.shares[k] / n) for k, n in zip(places.kinds, places.sizes)]
            )
            weight, quarter = (one / places.scans)[places.code], self.which_quarter(batch.heard[on])
            in_group = weight[:, None] * (quarter[:, None] == np.arange(4))
            flagged = in_group * batch.values[key][on][:, None]
            sides.append((places.totals(flagged), places.totals(in_group)))

        def mixed(drawn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            (flagged_a, scans_a), (flagged_b, scans_b) = (
                [drawn @ t for t in side] for side in sides
            )
            there = (scans_a > 0) & (scans_b > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                gap = np.where(there, flagged_b / scans_b - flagged_a / scans_a, 0.0)
                mix = np.where(there, self.mix, 0.0)
                return (mix * gap).sum(axis=1) / mix.sum(axis=1), there

        estimate, there = mixed(np.ones((1, len(common))))
        drawn = [mixed(block) for block in places.in_turns()]  # both sides number the places alike
        low, high = np.quantile(np.concatenate([value for value, _ in drawn]), (0.025, 0.975))
        changed = np.concatenate([(kept != there).any(axis=1) for _, kept in drawn]).mean()
        absent = [name for name, ok in zip(QUARTERS, there[0]) if not ok]
        note = f"in {changed:.3%} of the draws another group is empty"
        if absent:
            note = f"one side has no scans in {' and '.join(absent)}; {note}"
        return Interval(float(estimate[0]), float(low), float(high)), common, note


def next_to(value: float, steps: list[float], planned: int) -> str:
    """Is a difference between the phones larger than those from one round of the same phone to the
    next?"""
    if not np.isfinite(value):
        return ""
    if len(steps) < planned:
        return f"only {len(steps)} of the {planned} differences between months to compare with"
    if min(steps) <= value <= max(steps):
        return "within the range of the months: the phone, or just another round"
    return "outside the range of the months"


def due_to_each_phone(table: np.ndarray) -> np.ndarray:
    """What is left on the diagonal for each phone, from tables of phones that scan (second last
    axis) by phones that the map lacks (last axis).

    If a cell is the sum of an effect of its row, one of its column and, on the diagonal, the share
    of the phone itself, this is that share. The mean over the phones is the mean of the diagonal
    minus that of the other cells in any case."""
    n = table.shape[-1]
    on = np.eye(n, dtype=bool)
    others = np.where(on, 0.0, table)
    rows, columns = others.sum(axis=-1) / (n - 1), others.sum(axis=-2) / (n - 1)
    overall = others.sum(axis=(-1, -2))[..., None] / (n * (n - 1))
    diagonal = table[..., on]
    return diagonal - overall - (n - 1) / (n - 2) * (rows + columns - 2 * overall)


def phones_left_out(lines: RowsOfDetectors, maps: dict[str, Detections]) -> None:
    """The scans of every phone on every map, and the share due to the phone. `maps` is by the
    phone that is missing. All cells of the table get the same places in a draw."""
    phones, name = list(maps), "phones left out"
    any_map = maps[phones[0]]
    for lacks, batch in maps.items():
        if not np.array_equal(batch.counts, any_map.counts):
            raise ValueError("the TUJI1 maps do not count the same scans")
        for phone in phones:
            if (on := (batch.phone == phone) & batch.counts).any():
                add_flagged_aps(lines, (name, f"{phone}, map without {lacks}", "all"), batch, on)
    for key in any_map.values:
        cells = np.stack([batch.values[key] for batch in maps.values()], axis=1)
        on = any_map.counts & np.isfinite(cells).all(axis=1)
        if not on.any():
            continue
        cells, place = cells[on], any_map.place[on]
        scanned_by = any_map.phone[on][:, None] == np.array(phones)
        places = PlaceDraws(place, any_map.kind[on])
        sums = places.totals((scanned_by[:, :, None] * cells[:, None, :]).reshape(len(cells), -1))
        scans = places.totals(scanned_by.astype(float))

        def cell_means(drawn: np.ndarray, sums=sums, scans=scans) -> np.ndarray:
            return (drawn @ sums).reshape(len(drawn), len(phones), -1) / (drawn @ scans)[:, :, None]

        whole = cell_means(np.ones((1, len(sums))))[0]
        drawn = np.concatenate([cell_means(block) for block in places.in_turns()])
        low, high = np.quantile(drawn, (0.025, 0.975), axis=0)
        for i, phone in enumerate(phones):
            for j, lacks in enumerate(phones):
                own = scanned_by[:, i]
                found = Interval(whole[i, j], low[i, j], high[i, j])
                head = name, f"{phone}, map without {lacks}", "all"
                lines.enter(head, *key, found, place[own], *any_map.size(key[1], cells[own, j]))
        share, drawn_share = due_to_each_phone(whole), due_to_each_phone(drawn)
        low, high = np.quantile(drawn_share, (0.025, 0.975), axis=0)
        for i, phone in enumerate(phones):
            found = Interval(share[i], low[i], high[i])
            lines.enter((name, f"share due to {phone}", "all"), *key, found, place)
        ends = np.quantile(drawn_share.mean(axis=1), (0.025, 0.975))
        found = Interval(share.mean(), *ends)
        lines.enter((name, "share due to the phone, mean", "all"), *key, found, place)
        for which, value in (("smallest", share.min()), ("largest", share.max())):
            head = name, f"share due to the phone, {which}", "all"
            lines.enter(head, *key, Interval(value, np.nan, np.nan), place)


def phones_of_the_map(
    lines: RowsOfDetectors, batch: Detections, expected: dict, fewest_places: int
) -> None:
    """The main study's scans of UJIIndoorLoc, by whether the map has the phone."""
    known = np.isin(batch.phone, list(expected["sizes"]))
    sizes = {phone: int((batch.phone == phone).sum()) for phone in expected["sizes"]}
    others = [len(np.unique(batch.phone[~known])), int((~known).sum())]
    if sizes != expected["sizes"] or others != expected["others"]:
        raise ValueError(
            f"UJIIndoorLoc: {sizes} scans by the phones of the map and {others} others"
        )
    for name, on in (("phones the map has", known), ("phones the map does not have", ~known)):
        score_group(lines, ("phones of the map", name, "all"), batch, on, fewest_places)


def days_after_the_map(study: Untouched, months: dict[int, Detections]) -> pd.DataFrame:
    """First and last day of every month's scans by phone, and how long after the last day of the
    map the mean scan was taken."""
    last = study.scans(study.months["survey"], "map").day.astype("datetime64[D]").max()
    out = []
    for month, batch in months.items():
        for phone in np.unique(batch.phone):
            day = batch.tested.scans.day[batch.phone == phone].astype("datetime64[D]")
            after = float((day - last).astype(int).mean())
            out.append((f"{phone}, month {month}", str(day.min()), str(day.max()), after))
    return pd.DataFrame(out, columns=["scans_of", "first_day", "last_day", "days_after_the_map"])


def score(study: Untouched, main: Tampered) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """The tables by name, and the files that are missing. Month 1 and UJIIndoorLoc come from the
    runs of the main study."""
    results, of_main = AnswerReader(study), AnswerReader(main)
    library, phones = study.months["survey"], study.phones["survey"]
    others, ghosts = study.study["phones_of_the_map"], study.for_sfknn
    months = {1: Detections(of_main, library, PLANNED, ghosts)}
    for month in study.months["later"]:
        months[month] = Detections(results, library, month_part(month), ghosts)
    among = study.limited_to(phones)
    maps = {
        p: Detections(results, phones, map_without(p), ghosts, among) for p in study.phones["sizes"]
    }
    buildings = Detections(of_main, others["survey"], PLANNED, ghosts)

    lines, counts, fewest = RowsOfDetectors(), Counts(), study.study["fewest_places"]
    ready = {month: batch for month, batch in months.items() if batch.complete}
    if 1 in ready:
        by_month = Months(ready, study.relation(library))
        by_month.month_by_month(lines, fewest)
        by_month.between_months(lines, sum(b - a == 1 for a, b in pairwise(months)))
        print("months scored", flush=True)
    if all(batch.complete for batch in maps.values()):
        phones_left_out(lines, maps)
        print("phones scored", flush=True)
    if buildings.complete:
        phones_of_the_map(lines, buildings, others, fewest)
    named = {(library, month_part(m)): b for m, b in months.items()}
    named |= {(phones, map_without(p)): b for p, b in maps.items()}
    named[others["survey"], PLANNED] = buildings
    for (survey, variant), batch in named.items():
        for phone in np.unique(batch.phone):
            head, on = (survey, variant, str(phone)), batch.phone == phone
            count_unknown_aps(counts, *head, batch.tested, on, batch.counts)
    tables = {
        "months_and_phones": pd.DataFrame(lines, columns=COLUMNS),
        "days": days_after_the_map(study, months),
        "maps_without_a_phone": about_the_maps(study),
        "what_took_part": counts.as_table(),
    }
    missing = [job for job in results.missing + of_main.missing if "masked" not in job]
    return tables, sorted(set(missing))


def about_the_maps(study: Untouched) -> pd.DataFrame:
    """What the calibration found on the five TUJI1 maps, and how many scans share a Gaussian."""
    out, survey = [], study.phones["survey"]
    for phone in study.phones["sizes"]:
        whole = study.map_of(survey, map_without(phone))
        found = study.calibrated(survey, map_without(phone))
        scans = np.unique(whole.square, return_counts=True)[1]
        numbers = {
            "map scans": len(whole.square),
            "squares": len(scans),
            "mock test scans": found.facts["mock_scans"],
            "mock test places": found.facts["mock_places"],
            "smallest SD (dB)": found.least_sd,
            "threshold of subset": found.enough,
            "reference values": sum(found.facts["reference_values"].values()),
            "rarely heard cells": found.facts["rarely_heard_cells"],
            "rarely heard cells, by readings": found.facts["rarely_heard_cells_by_readings"],
        }
        quartiles = ("fewest", "lower quartile", "median", "upper quartile", "most")
        for name, value in zip(quartiles, np.quantile(scans, np.linspace(0, 1, 5))):
            numbers[f"scans per square, {name}"] = value
        out += [(phone, quantity, value) for quantity, value in numbers.items()]
    return pd.DataFrame(out, columns=["map_without", "quantity", "value"])


def draw_months(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """The share of flagged scans against the days since the map, a panel per detector."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    table = tables["months_and_phones"]
    table = table[(table["table"] == "months") & (table["group"] == "all")]
    table = table.merge(tables["days"], on="scans_of").sort_values("days_after_the_map")
    titles = {
        "check": "Per-AP check",
        "subset": "Subset method (M-IDM with MULD)",
        "sfknn": "SFKNN",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, (method, title) in zip(axes, titles.items()):
        tampered = UNDER_GHOSTS if method == "sfknn" else UNDER
        label = "3 APs that were not heard" if method == "sfknn" else "+20 dB on 3 APs"
        for quantity, colour, name in (
            (FLAGGED, "#257de0", "untampered"),
            (tampered, "#f47230", label),
        ):
            lines = table[(table["method"] == method) & (table["quantity"] == quantity)]
            s3 = lines[lines["scans_of"].str.startswith("S3")]
            a5 = lines[lines["scans_of"].str.startswith("A5")]
            days = s3["days_after_the_map"]
            ax.fill_between(days, s3["lower"], s3["upper"], color=colour, alpha=0.18, linewidth=0)
            ax.plot(days, s3["estimate"], color=colour, linewidth=2, label=name)
            off = np.maximum([a5["estimate"] - a5["lower"], a5["upper"] - a5["estimate"]], 0)
            ax.errorbar(
                a5["days_after_the_map"],
                a5["estimate"],
                yerr=off,
                fmt="o",
                markersize=8,
                markerfacecolor="white",
                color=colour,
                clip_on=False,
                label=f"{name}, other phone",
            )
        ax.set_title(title, loc="left", fontsize=11)
        ax.set(xlabel="days since the map", ylim=(0, 1))
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors="#666666")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("share of the scans that are flagged")
    fig.savefig(path, dpi=200)
    plt.close(fig)
