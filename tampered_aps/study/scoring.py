"""Tables of the main study, from the stored answers. Nothing is located here.

A scan's error is its mean over the five seeds, and everything else starts from there. In a setting
only the scans that can take it are scored, for all methods. Without tampering, and in the three
quantities with a verdict, those are the scans that hear at least 5 APs of the map.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import FEWEST_APS, distance_with_floors
from .bench import LEARNED, ToLocate
from .bootstrap import FAMILY_LEVEL, Interval, PlaceDraws, decisive
from .predicting import BEFORE, MASKED, MOCK, PLANNED, Job, Tampered, changed_models, tamperings

DIFFERENCES = {
    "subset minus learned": ("subset", LEARNED),
    "check minus subset": ("check", "subset"),
    "subset_check_count minus subset": ("subset_check_count", "subset"),
}
FALSE_ALARMS = "false alarms"
# the check looks at the APs a scan hears, and these are gone
NOTHING_TO_TEST = "silenced APs leave no reading to test"


def over_seeds(values: np.ndarray) -> np.ndarray:
    """The mean down the columns of the entries that exist. A scan that SFKNN rejects has no
    error."""
    exists = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        return np.where(exists, values, 0.0).sum(axis=0) / exists.sum(axis=0)


class Evaluated:
    """The answers in one setting, compared with the truth. All arrays are seeds x test scans and
    NaN where a scan did not take part or got no answer. A method counts only if it has answers for
    all seeds."""

    def __init__(self, tested: ToLocate, by_seed: list[dict[str, np.ndarray]]):
        self.tested, shape = tested, (len(by_seed), len(tested.place))
        self.error, self.right_floor, self.count = {}, {}, {}
        self.took_part = np.zeros(shape[1], dtype=bool)
        self.tampered = np.full(shape, np.nan)
        self.capped = self.faded = 0
        for seed, found in enumerate(by_seed):
            if found:
                self.took_part[found["rows"]] = True
                self.tampered[seed, found["rows"]] = found["tampered"]
                self.capped += int(found.get("capped", 0))
                self.faded += int(found.get("faded", 0))
        self.complete = all(by_seed)  # no seed without answers
        everywhere = set.intersection(*(set(found) for found in by_seed))
        for name in sorted(k.removesuffix(".floor") for k in everywhere if k.endswith(".floor")):
            self._errors_of(name, by_seed, shape)
        self.has_check = "check.rejected" in everywhere
        if self.has_check:
            self._look_at_the_check(by_seed)

    def _errors_of(self, name: str, by_seed, shape) -> None:
        test = self.tested.scans
        error, right, count = np.full((3, *shape), np.nan)
        for seed, found in enumerate(by_seed):
            code, xy = found[f"{name}.floor"], found[f"{name}.xy"]
            answered = code >= 0
            rows, code, xy = found["rows"][answered], code[answered], xy[answered]
            storey = self.tested.storeys[code]
            error[seed, rows] = distance_with_floors(test.xy[rows], test.storey[rows], xy, storey)
            right[seed, rows] = self.tested.floors[code] == test.floor[rows]
            if f"{name}.count" in found:
                count[seed, found["rows"]] = found[f"{name}.count"]
        self.error[name], self.right_floor[name] = error, right
        if f"{name}.count" in by_seed[0]:
            self.count[name] = count

    def _look_at_the_check(self, by_seed) -> None:
        """Numbers of APs per scan, added up over the seeds."""
        scans = len(self.tested.place)
        self.rejected, self.hit, self.caught, self.rare_rejected, self.none_left = np.zeros(
            (5, scans)
        )
        self.hears_rare = np.zeros(scans, dtype=bool)
        for found in by_seed:
            rows, rejected, rare = found["rows"], found["check.rejected"], found["check.rare"]
            tampered = np.zeros((scans, rejected.shape[1]), dtype=bool)
            if "tampered_scan" in found:
                tampered[found["tampered_scan"], found["tampered_ap"]] = True
            tampered = tampered[rows]
            self.rejected[rows] += rejected.sum(axis=1)
            self.hit[rows] += tampered.sum(axis=1)
            self.caught[rows] += (rejected & tampered).sum(axis=1)
            self.rare_rejected[rows] += (rejected & rare).sum(axis=1)
            self.hears_rare[rows] |= rare.any(axis=1)
            self.none_left[rows] += rejected.sum(axis=1) == found["heard"]

    def suspects(self, name: str) -> np.ndarray:
        """1 where the method takes a scan as tampered with, 0 where it does not."""
        says = np.isnan(self.error[name]) if name == "sfknn" else self.count[name] > 0
        return np.where(self.took_part, says, np.nan)


class AnswerReader:
    """Reads the answers of a study, setting by setting."""

    def __init__(self, study: Tampered):
        self.study, self.jobs = study, defaultdict(list)
        self.missing: list[str] = []
        for stage in study.stages():
            for job in stage:
                if job.what == "answers":
                    variant = PLANNED if job.variant == MASKED else job.variant
                    self.jobs[job.survey, variant, job.setting].append(job)

    def evaluated(self, tested: ToLocate, survey: str, variant: str, setting) -> Evaluated:
        by_seed: dict[int, dict] = {}
        for job in self.jobs[survey, variant, setting]:
            merged = by_seed.setdefault(job.seed, {})
            if (found := self.study.answers(job)) is None:
                self.missing.append(job.stored_as)
            else:
                merged |= found
        return Evaluated(tested, list(by_seed.values()))


class RowsOfMethods(list):
    """One quantity per row, with the columns in `COLUMNS`. `head` are the first ones, which say
    what is scored."""

    def enter(
        self, head: tuple, method: str, quantity: str, found: Interval, place, note=""
    ) -> None:
        places = len(np.unique(place)) if len(place) else 0
        self.append((*head, method, quantity, *found, len(place), places, note))

    def add_means(self, head: tuple, columns: dict, place, kind, shares=None) -> None:
        """`columns` has the values per scan by method and quantity."""
        for keys, values, there in complete(columns):
            places = PlaceDraws(place[there], kind[there], shares)
            for key, found in zip(keys, places.mean(values)):
                self.enter(head, *key, found, place[there])

    def as_table(self) -> pd.DataFrame:
        return pd.DataFrame(self, columns=COLUMNS)


COLUMNS = ["survey", "variant", "scans_of", "setting", "method", "quantity"]
COLUMNS += ["estimate", "lower", "upper", "scans", "places", "note"]


def complete(columns: dict) -> Iterator[tuple[list, np.ndarray, np.ndarray]]:
    """Columns that have values for the same scans, together: their names, the values, and which
    scans these are. One set of drawn places does for all of them."""
    alike = defaultdict(list)
    for key, values in columns.items():
        alike[np.isfinite(values).tobytes()].append(key)
    for keys in alike.values():
        there = np.isfinite(columns[keys[0]])
        if there.any():
            yield keys, np.stack([columns[key][there] for key in keys], axis=1), there


def scan_values(found: Evaluated, untampered: Evaluated, rows, methods: Iterable[str]) -> dict:
    """The quantities that are means over scans, by method and name."""
    out = {}
    for name in methods:
        error = out[name, "error (m)"] = over_seeds(found.error[name])[rows]
        out[name, "right floor"] = over_seeds(found.right_floor[name])[rows]
        if found is not untampered and name in untampered.error:
            out[name, "rise (m)"] = error - untampered.error[name][0, rows]
        if name == "sfknn" or name in found.count:
            out[name, "flagged"] = over_seeds(found.suspects(name))[rows]
        if name in found.count:
            off = found.count[name] - found.tampered
            out[name, "count minus true"] = over_seeds(off)[rows]
            out[name, "count right"] = over_seeds(np.where(np.isnan(off), np.nan, off == 0))[rows]
    for title, (one, other) in DIFFERENCES.items():
        if one in methods and other in methods:
            out[title, "error (m)"] = out[one, "error (m)"] - out[other, "error (m)"]
    return out


def score_setting(
    table: RowsOfMethods, head: tuple, found: Evaluated, untampered: Evaluated, rows
) -> None:
    """All methods in one setting."""
    place, kind = found.tested.place[rows], found.tested.kind[rows]
    table.add_means(head, scan_values(found, untampered, rows, list(found.error)), place, kind)
    errors = {name: over_seeds(error)[rows] for name, error in found.error.items()}
    for names, values, there in complete(errors):
        at = PlaceDraws(place[there], kind[there]).quantiles(values, (0.5, 0.9))
        for name, (median, ninety) in zip(names, at):
            table.enter(head, name, "median error (m)", median, place[there])
            table.enter(head, name, "90 % quantile of the error (m)", ninety, place[there])
    if len(found.tampered) > 1:
        each = {name: over_seeds(error[:, rows].T) for name, error in found.error.items()}
        for title, (one, other) in DIFFERENCES.items():
            if one in each and other in each:
                each[title] = each[one] - each[other]
        for name, means in each.items():
            spread = Interval(float(means.std(ddof=1)), np.nan, np.nan)
            table.enter(head, name, "SD over the seeds (m)", spread, place)
    if found.has_check and found.hit.any():
        caught, rejected, hit = found.caught[rows], found.rejected[rows], found.hit[rows]
        above = np.stack([caught, caught, 2 * caught], axis=1)
        below = np.stack([rejected, hit, rejected + hit], axis=1)
        note = "" if np.nansum(found.tampered[:, rows]) else NOTHING_TO_TEST
        for name, share in zip(
            ("precision", "recall", "F1"), PlaceDraws(place, kind).ratio(above, below)
        ):
            table.enter(head, "check", f"{name} per AP", share, place, note)


def where_false_alarms_are(
    table: RowsOfMethods,
    survey_and_variant: tuple,
    quarters,
    heard,
    flagged,
    checked: dict,
    place,
    kind,
    shares=None,
) -> None:
    """The false alarms by the number of APs heard and by whether one of them was rarely heard on
    the map."""
    quarter = np.searchsorted(quarters, heard)
    groups = {}
    for q in range(4):
        if (on := quarter == q).any():
            groups[f"{heard[on].min()} to {heard[on].max()} APs (quarter {q + 1})"] = on
    groups["with a rarely heard AP"] = checked["hears_rare"]
    groups["without a rarely heard AP"] = ~checked["hears_rare"]
    for group, on in groups.items():
        if on.any():
            head = (*survey_and_variant, group, "untampered")
            table.add_means(head, {("check", "flagged"): flagged[on]}, place[on], kind[on], shares)
    weight = np.ones(len(kind))
    for k, share in (shares or {}).items():
        weight[kind == k] = share / np.mean(kind == k)
    above, below = (checked[k][:, None] * weight[:, None] for k in ("rare_rejected", "rejected"))
    found = PlaceDraws(place, kind).ratio(above, below)[0]
    head = (*survey_and_variant, "all", "untampered")
    table.enter(head, "check", "rarely heard among the rejected APs", found, place)


def verdict_on_difference(found: Interval, margin: float) -> str:
    if max(-found.lower, found.upper) < margin:
        return "practically the same"
    if found.upper < 0 and found.estimate <= -margin:
        return "first more accurate"
    if found.lower > 0 and found.estimate >= margin:
        return "second more accurate"
    return "uncertain"


def verdict_on_false_alarms(found: Interval, limit: float) -> str:
    if found.upper <= limit:
        return "under control"
    return "not under control" if found.lower > limit else "uncertain"


def three_quantities(
    untampered: Evaluated,
    main: Evaluated,
    margin: float,
    limit: float,
    planned: tuple | None = None,
) -> list[dict] | None:
    """The three quantities with a verdict. `planned` has the answers as planned, for models that
    leave the learned method as it is. None if a method has no answers."""
    learned = planned or (untampered, main)
    if not all("check" in e.error and "subset" in e.error for e in (untampered, main)):
        return None
    if not all(LEARNED in e.error for e in learned):
        return None
    tested = main.tested
    rows = np.flatnonzero(tested.heard >= FEWEST_APS)

    def gaps(found: Evaluated, trees: Evaluated) -> list[np.ndarray]:
        subset, check = (over_seeds(found.error[m])[rows] for m in ("subset", "check"))
        return [subset - over_seeds(trees.error[LEARNED])[rows], check - subset]

    values = np.stack([*gaps(main, learned[1]), untampered.suspects("check")[0, rows]], axis=1)
    places = PlaceDraws(tested.place[rows], tested.kind[rows])
    by_draws, by_t = places.mean(values, FAMILY_LEVEL), places.mean_t(values, FAMILY_LEVEL)
    calm = places.mean(np.stack(gaps(untampered, learned[0]), axis=1))
    out = []
    for i, quantity in enumerate((*list(DIFFERENCES)[:2], FALSE_ALARMS)):
        decides = decisive(by_draws[i], by_t[i])
        is_share = quantity == FALSE_ALARMS
        judge = verdict_on_false_alarms if is_share else verdict_on_difference
        row = {"quantity": quantity, "estimate": decides.estimate}
        for name, found in (("bootstrap", by_draws[i]), ("t", by_t[i])):
            row |= {f"{name}_lower": found.lower, f"{name}_upper": found.upper}
        row["decides"] = "t" if decides is by_t[i] else "bootstrap"
        row["margin"] = limit if is_share else margin
        row["verdict"] = judge(decides, row["margin"])
        without = Interval(np.nan, np.nan, np.nan) if is_share else calm[i]
        row |= {f"untampered_{k}": v for k, v in without._asdict().items()}
        out.append(row | {"scans": len(rows), "places": sum(places.sizes)})
    return out


class Counts(list):
    """What was left out and what the limits of a tampered reading did."""

    def enter(self, survey: str, variant: str, group: str, setting, **quantities) -> None:
        for name, value in quantities.items():
            self.append((survey, variant, group, setting, name.replace("_", " "), value))

    def as_table(self) -> pd.DataFrame:
        columns = ["survey", "variant", "scans_of", "setting", "quantity", "value"]
        return pd.DataFrame(self, columns=columns)


def count_unknown_aps(
    counts: Counts, survey: str, variant: str, group: str, tested: ToLocate, on, enough
) -> None:
    lost, heard = tested.unknown[on], tested.heard[on]
    counts.enter(
        survey,
        variant,
        group,
        "before tampering",
        scans=int(on.sum()),
        scans_with_fewer_than_5_APs=int((~enough[on]).sum()),
        APs_unknown_to_the_map=int(lost.any(axis=0).sum()),
        readings_of_unknown_APs=int(lost.sum()),
        share_of_all_readings=float(lost.sum() / max(lost.sum() + heard.sum(), 1)),
    )


def score_survey(
    results: AnswerReader, survey: str, table: RowsOfMethods, counts: Counts
) -> list[dict]:
    study = results.study
    margin, limit = study.study["surveys"][survey]["margin_m"], study.study["false_alarm_limit"]
    tested = study.tested(survey, PLANNED)
    enough = tested.heard >= FEWEST_APS
    untampered = results.evaluated(tested, survey, PLANNED, None)
    main = results.evaluated(tested, survey, PLANNED, study.main)
    quarters = np.quantile(tested.heard[enough], (0.25, 0.5, 0.75))

    for setting in [None, *tamperings(study.study)]:
        ready = {None: untampered, study.main: main}
        found = ready.get(setting) or results.evaluated(tested, survey, PLANNED, setting)
        if not found.complete:
            continue
        rows = np.flatnonzero(found.took_part if setting else enough)
        name = str(setting or "untampered")
        if len(rows):
            score_setting(table, (survey, PLANNED, "all", name), found, untampered, rows)
        counts.enter(
            survey,
            PLANNED,
            "all",
            name,
            scans=len(rows),
            scans_left_out=len(enough) - len(rows),
            places=len(np.unique(tested.place[rows])),
            readings_lowered_by_the_cap=found.capped,
            **{"tampered readings below -100 dBm": found.faded},
        )
        if found.has_check and len(rows):
            none_left = float(found.none_left[rows].sum() / len(found.tampered))
            counts.enter(survey, PLANNED, "all", name, scans_with_every_AP_rejected=none_left)

    core = [m for m in ("subset", "check", LEARNED) if m in untampered.error and m in main.error]
    parts = [(PLANNED, tested, untampered, main)]
    if survey == "uminho":
        early = study.tested(survey, BEFORE)
        both = (results.evaluated(early, survey, BEFORE, s) for s in (None, study.main))
        parts.append((BEFORE, early, *both))
    for variant, scans, calm, hit in parts:
        group = scans.scans.group
        names = [] if group is None else np.unique(group).tolist()
        for name in ["all", *names]:
            on = np.ones(len(scans.place), dtype=bool) if name == "all" else group == name
            hears_enough = scans.heard >= FEWEST_APS
            count_unknown_aps(counts, survey, variant, name, scans, on, hears_enough)
            rows = np.flatnonzero(on & hears_enough)
            if (variant, name) == (PLANNED, "all") or not len(rows):
                continue  # these are in the table already
            for setting, found in ((None, calm), (study.main, hit)):
                if set(core) <= set(found.error):
                    head = survey, variant, name, str(setting or "untampered")
                    values = scan_values(found, calm, rows, core)
                    table.add_means(head, values, scans.place[rows], scans.kind[rows])

    if untampered.has_check:
        checked = {
            k: getattr(untampered, k)[enough] for k in ("rejected", "rare_rejected", "hears_rare")
        }
        flagged, heard = untampered.suspects("check")[0, enough], tested.heard[enough]
        where = tested.place[enough], tested.kind[enough]
        where_false_alarms_are(table, (survey, PLANNED), quarters, heard, flagged, checked, *where)
    if mock := study.answers(job := Job(survey, PLANNED, MOCK)):
        counts.enter(
            survey, MOCK, "all", "untampered", **score_mock(table, study, survey, mock, quarters)
        )
    else:
        results.missing.append(job.stored_as)

    verdicts = [
        {"variant": PLANNED, **row}
        for row in three_quantities(untampered, main, margin, limit) or ()
    ]
    for variant in changed_models(study.study, survey):
        own_scans = "heard_below_dbm" in study.study["changed_models"][variant]
        scans = study.tested(survey, variant) if own_scans else tested
        both = [results.evaluated(scans, survey, variant, s) for s in (None, study.main)]
        planned = None if own_scans else (untampered, main)
        verdicts += [
            {"variant": variant, **r} for r in three_quantities(*both, margin, limit, planned) or ()
        ]
    return [{"survey": survey, **row} for row in verdicts]


def score_mock(table: RowsOfMethods, study: Tampered, survey: str, mock: dict, quarters) -> dict:
    """The false alarms on the mock test, mixed like the real test, and the half-width that section
    6 of the plan held back."""
    relation, kind = study.relation(survey), mock["kind"]
    rejected, rare = mock["check.rejected"], mock["check.rare"]
    flagged = rejected.any(axis=1).astype(float)
    # as text like the names of the real places, because their order decides what the draws mean
    place = mock["place"].astype(str)
    head = (survey, MOCK, "all", "untampered")
    table.add_means(head, {("check", "flagged"): flagged}, place, kind, relation.shares)
    checked = {
        "rejected": rejected.sum(axis=1),
        "rare_rejected": (rejected & rare).sum(axis=1),
        "hears_rare": rare.any(axis=1),
    }
    where_false_alarms_are(
        table, head[:2], quarters, mock["heard"], flagged, checked, place, kind, relation.shares
    )
    cut = mock["in_width_check"]
    places = PlaceDraws(mock["place"][cut], kind[cut], relation.shares)
    half_width = places.expected_half_width(flagged[cut][:, None], relation.test_places)
    return {"scans": len(flagged), "expected_half_width_of_the_false_alarms": float(half_width[0])}


def score(study: Tampered) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """The tables by name, and the files of the answers that are missing. Whatever lacks one is
    left out."""
    results, table, counts, verdicts = AnswerReader(study), RowsOfMethods(), Counts(), []
    for survey in study.study["surveys"]:
        verdicts += score_survey(results, survey, table, counts)
        print(f"{survey} scored", flush=True)
    tables = {
        "comparisons": pd.DataFrame(verdicts),
        "every_setting": table.as_table(),
        "what_took_part": counts.as_table(),
    }
    return tables, sorted(set(results.missing))


def write_tables(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
