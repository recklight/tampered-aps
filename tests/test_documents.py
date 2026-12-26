"""What the documents say about files, commands, names and settings has to be true."""

import hashlib
import json
import re
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tampered_aps import cli
from tampered_aps.calibration import Calibrated
from tampered_aps.study import bench, predicting, settings
from tampered_aps.surveys import TITLES, fetching, uminho

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
TEXT = {page.name: page.read_text(encoding="utf-8") for page in PAGES}
MAIN = settings("tampering")
LIMITS = ("smallest", "largest")
OUTCOMES = {
    f"{file.parent.name}/{file.stem}": pd.read_csv(file, keep_default_na=False, na_values=[""])
    for file in (ROOT / "outcomes").glob("*/*.csv")
}


def test_the_plan_is_the_published_one():
    digest = hashlib.sha256((ROOT / "docs" / "plan.md").read_bytes()).hexdigest()
    assert digest == "c013471510253ba20119e00f3ab5004f331639c1b331e44ad7e2358c08b996a0"


def anchors(text):
    titles = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_lead_somewhere(page):
    for link in re.findall(r"\]\(([^)]+)\)", TEXT[page.name]):
        if link.startswith("https://"):
            continue
        file, _, anchor = link.partition("#")
        target = (page.parent / file).resolve() if file else page
        assert target.exists(), link
        if anchor:
            assert anchor in anchors(target.read_text(encoding="utf-8")), link


def test_the_commands_in_the_documents_exist():
    text = "\n".join(TEXT.values())
    lines = re.findall(r"^(tampered-aps [^\n]+)$", text, re.MULTILINE)
    lines += re.findall(r"`(tampered-aps [^`]+)`", text)
    assert len(lines) >= 8
    for line in lines:
        cli.parser().parse_args(shlex.split(line, comments=True)[1:])


def test_the_options_of_check_exist(capsys):
    with pytest.raises(SystemExit):
        cli.main(["check", "--help"])
    known = capsys.readouterr().out
    for option in re.findall(r"`(--[\w-]+)", TEXT["using-it.md"].split("## Running")[0]):
        assert f"{option} " in known


def test_the_shown_output_is_what_check_prints(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    cli.main(["check", "examples/map.csv", "examples/scans.csv"])
    shown = re.search(r"```text\n(.+?)\n```", TEXT["using-it.md"], re.DOTALL)[1]
    assert capsys.readouterr().out.strip() == shown


def said_in(page):
    return " ".join(TEXT[page].split())


def in_words(verdict, quantity):
    for place, method in zip(("first", "second"), quantity.split(" minus ")):
        verdict = verdict.replace(place, method)
    return verdict


NAMES = dict(zip(MAIN["surveys"], ("UJI library", "Minho", "DLULIB", "UJIIndoorLoc")))
THREE = ["subset", "check", "trees_dropped"]
MAIN_TAMPERING = str(predicting.Tampered(predicting.Folders()).main)
VALUES = (
    OUTCOMES["tampering/every_setting"]
    .set_index(["survey", "variant", "scans_of", "setting", "method", "quantity"])
    .estimate.sort_index()
)


def of(survey, setting, method, quantity="error (m)", variant="as_planned", scans="all"):
    return VALUES[survey, variant, scans, setting, method, quantity]


def errors_of(method, setting, surveys=("uji_library", "dlu_library", "uji_buildings")):
    if method == "best":
        return [min(of(s, setting, m) for m in THREE) for s in surveys]
    return [of(s, setting, method) for s in surveys]


def test_the_twelve_results_in_the_readme():
    table = OUTCOMES["tampering/comparisons"]
    table = table[table.variant == "as_planned"].set_index(["survey", "quantity"])
    assert len(table) == 12
    for survey, title in NAMES.items():
        for quantity, shown in zip(table.loc[survey].index, row_of(TEXT["README.md"], title)):
            r = table.loc[(survey, quantity)]
            low, high = r[f"{r.decides}_lower"], r[f"{r.decides}_upper"]
            if quantity == "false alarms":
                numbers = [100 * x for x in (r.estimate, low, high)]
                assert shown == "{:.1f} % [{:.1f}, {:.1f}], ".format(*numbers) + r.verdict
                continue
            assert shown == (
                f"{r.estimate:+.2f} [{low:+.2f}, {high:+.2f}], {in_words(r.verdict, quantity)} "
                f"(untampered {r.untampered_estimate:+.2f})"
            )

    said, alarms = said_in("README.md"), table.xs("false alarms", level="quantity")
    assert f"flagged {100 * alarms.estimate['uminho']:.0f} % of the untampered scans there" in said
    assert (alarms.verdict == "under control").sum() == 2
    assert "its false alarms stayed under 10 % in two of the four data sets" in said
    margins = "({:.2f}, {:.2f}, {:.2f} and {:.2f} m)"
    assert margins.format(*(s["margin_m"] for s in MAIN["surveys"].values())) in said

    definite = (table.verdict != "uncertain").groupby(level="quantity").sum()
    assert definite.to_dict() == {
        "subset minus learned": 3,
        "check minus subset": 4,
        "false alarms": 3,
    }
    assert "learned on three, check minus subset on four, the false alarms on three" in said_in(
        "since-the-plan.md"
    )


def test_nearest_neighbours_in_the_readme():
    said = said_in("README.md")
    knn, best = errors_of("knn_clean", MAIN_TAMPERING), errors_of("best", MAIN_TAMPERING)
    assert of("uminho", MAIN_TAMPERING, "knn_clean") > of("uminho", MAIN_TAMPERING, "check")
    ahead = np.subtract(best, knn)
    assert f"by {ahead.min():.1f} to {ahead.max():.1f} m." in said and ahead.min() > 0
    assert (
        "{:.2f} m in the UJI library, {:.2f} m in DLULIB and {:.2f} m in UJII".format(*knn) in said
    )
    assert "had {:.2f}, {:.2f} and {:.2f} m.".format(*best) in said

    knn, best = errors_of("knn_clean", "untampered"), errors_of("best", "untampered")
    shown = "way round: {:.2f}, {:.2f} and {:.2f} m against {:.2f}, {:.2f} and {:.2f} m."
    assert shown.format(*knn, *best) in said
    for method in THREE:
        assert (np.subtract(knn, errors_of(method, "untampered")) > 0).all()

    larger = ("dlu_library", "uji_buildings")
    knn, subset = (errors_of(m, "silenced_3ap", larger) for m in ("knn_clean", "subset"))
    assert "had {:.2f} m in DLULIB and {:.2f} m in UJIIndoorLoc, ".format(*knn) in said
    assert "the subset method {:.2f} and {:.2f} m.".format(*subset) in said


def test_what_the_readme_says_about_the_check():
    said = said_in("README.md")
    kept, dropped = (
        dict(zip(NAMES, errors_of(m, MAIN_TAMPERING, NAMES))) for m in ("product", "check")
    )
    pairs = {s: f"({kept[s]:.2f} against {dropped[s]:.2f} m)" for s in NAMES}
    assert f"smaller in DLULIB {pairs['dlu_library']} and UJIIndoorLoc" in said
    assert f"UJIIndoorLoc {pairs['uji_buildings']}, and larger in Minho {pairs['uminho']}." in said
    for survey, title in NAMES.items():
        numbers = [f"{x[survey]:.2f}" for x in (kept, dropped)]
        assert row_of(TEXT["results.md"].split("## With and")[1], title) == numbers
    assert kept["uji_buildings"] < errors_of("best", MAIN_TAMPERING)[-1]  # said in results.md

    found = {s: 100 * of(s, MAIN_TAMPERING, "check", "recall per AP") for s in NAMES}
    assert f"found {found['uji_library']:.0f} % of the raised APs in the UJI library, " in said
    assert (
        f"{found['uji_buildings']:.0f} % in UJIIndoorLoc and {found['dlu_library']:.0f} %" in said
    )
    right = 100 * of("uminho", MAIN_TAMPERING, "check", "precision per AP")
    assert f"it found {found['uminho']:.0f} %, but only {right:.0f} % of the APs it named" in said
    others = [share for survey, share in found.items() if survey != "uminho"]
    assert f"only {min(others):.0f} to {max(others):.0f} % of the raised APs, and it" in said

    ghosts = {s: [of(s, "ghost_3ap", m) for m in THREE] for s in NAMES}
    assert all(check < min(subset, trees) for subset, check, trees in ghosts.values())
    subset, check, trees = ghosts["uji_library"]
    assert f"by only {min(subset, trees) - check:.2f} m" in said
    caught = [100 * of(s, "ghost_3ap", "check", "recall per AP") for s in NAMES]
    assert f"It found {min(caught):.0f} to {max(caught):.0f} % of these APs" in said

    easier = ("shift+30dB_3ap", "random_3ap", "ghost_3ap")
    flagged = {
        s: [100 * of(s, t, "check", "flagged") for t in (*easier, MAIN_TAMPERING)] for s in NAMES
    }
    assert all(min(shares[:3]) > shares[3] for shares in flagged.values())
    shown = "{:.0f}, {:.0f} and {:.0f} % in the UJI library, against {:.1f} % at +20 dB"
    assert shown.format(*flagged["uji_library"]) in said_in("since-the-plan.md")


CHANGES = {
    "smallest SD halved": "least_sd_halved",
    "smallest SD doubled": "least_sd_doubled",
    "-100 instead of -110 dBm": "rarely_heard_at_-100",
    "without readings from -20 dBm up": "without_strong",
}


def test_the_verdicts_with_one_setting_changed():
    table = OUTCOMES["tampering/comparisons"]
    planned = table[table.variant == "as_planned"].set_index(["survey", "quantity"])
    changed = table[table.variant != "as_planned"]
    other = {
        (NAMES[r.survey], r.variant, r.quantity): (planned.loc[(r.survey, r.quantity)], r)
        for r in changed.itertuples()
        if r.verdict != planned.verdict[r.survey, r.quantity]
    }
    assert f"{len(other)} of {len(changed)} came out differently" in said_in("README.md")
    rows = re.findall(
        r"^\| (.+) \|$", TEXT["results.md"].split("## Verdicts with")[1], re.MULTILINE
    )
    rows = [row.split(" | ") for row in rows if row.split(" | ")[1] in CHANGES]
    assert len(rows) == len(other)
    for survey, change, quantity, *shown in rows:
        for r, cell in zip(other[survey, CHANGES[change], quantity], shown):
            number = f"{r.estimate:+.2f}"
            if quantity == "false alarms":
                number = f"{100 * r.estimate:.1f} %"
            assert cell == f"{number}, {in_words(r.verdict, quantity)}"
    _, doubled = other["Minho", "least_sd_doubled", "check minus subset"]
    assert f"in Minho shrinks to {-doubled.estimate:.1f} m and would be uncertain" in said_in(
        "README.md"
    )
    assert doubled.verdict == "uncertain"


def test_the_details_on_minho():
    said = said_in("results.md")

    def share_there(scans="all", variant="as_planned"):
        return 100 * of("uminho", "untampered", "check", "flagged", variant, scans)

    first, *later = [share_there(day) for day in uminho.TEST]
    assert len(later) == 5
    assert f"flagged {first:.0f} % of the untampered ones after three weeks" in said
    assert f"{min(later):.0f} to {max(later):.0f} % in the five surveys after that" in said
    assert f"the map's own survey it was {share_there(variant='mock_test'):.1f} %" in said
    assert f"from before the map {share_there(variant='before_the_map'):.0f} %" in said
    apart = [
        of("uminho", s, "subset") - of("uminho", s, "check") for s in (MAIN_TAMPERING, "untampered")
    ]
    assert "Most of the {:.1f} m between".format(*apart) in said and f"({apart[1]:.1f} m)" in said


def test_the_count_over_all_settings():
    table = OUTCOMES["tampering/every_setting"]
    table = table[(table.variant == "as_planned") & (table.scans_of == "all")]
    table = table[(table.quantity == "error (m)") & (table.setting != "untampered")]
    errors = table.pivot(index=["survey", "setting"], columns="method", values="estimate")
    three = errors[THREE]
    better = (errors.knn_clean < three.min(axis=1)).groupby("survey").sum()
    counts = [better[s] for s in ("uji_library", "uminho", "dlu_library", "uji_buildings")]
    assert counts == [10, 0, 5, 12]
    assert (three.loc["uminho"].idxmin(axis=1) == "check").sum() == 36
    said = said_in("results.md")
    assert "in 10 of the 36 in the UJI library, in none in Minho, in 5 in DLULIB and in 12" in said


SECOND = OUTCOMES["untouched/months_and_phones"].set_index(
    ["scans_of", "group", "method", "quantity"]
)
UNDER = "flagged under tampering"


def points(scans, method, quantity="flagged", group="all"):
    return 100 * SECOND.estimate[scans, group, method, quantity]


def test_the_months_in_the_documents():
    said = said_in("README.md")
    months = [points(f"S3, month {m}", "check") for m in range(1, 26)]
    assert f"flagged {min(months):.1f} to {max(months):.1f} % of the untampered scans" in said
    in_minho = 100 * of("uminho", "untampered", "check", "flagged")
    assert f"In Minho it was {in_minho:.0f} % within six months of the map" in said
    first_and_last = [
        [points(f"S3, month {m}", method, quantity) for m in (1, 25)]
        for method, quantity in (("check", UNDER), ("subset", "flagged"), ("subset", UNDER))
    ]
    shown = "it flagged {:.1f} % of the tampered scans in the first month and {:.1f} % in the last"
    assert shown.format(*first_and_last[0]) in said
    assert "flagged {:.1f} and {:.1f} % of the untampered scans".format(*first_and_last[1]) in said
    assert "and {:.1f} and {:.1f} % of the tampered ones".format(*first_and_last[2]) in said

    said, change = said_in("results.md"), "S3, month 25 minus month 1"
    fall = SECOND.loc[(change, "all", "subset", "flagged")]
    shown = "fell by {:.1f} points [{:.1f}, {:.1f}]"
    assert shown.format(*(-100 * fall[["estimate", "upper", "lower"]])) in said
    same_mix = SECOND.loc[(change, "all", "subset", "flagged, APs heard as in month 1")]
    rise = 100 * same_mix[["estimate", "lower", "upper"]]
    assert "risen by {:.1f} points [{:.1f}, {:.1f}]".format(*rise) in said
    many, scans, total = ("third quarter", "most APs"), 0, 0.0
    for group in ("fewest APs", "second quarter", *many):
        now, then = (SECOND.loc[(f"S3, month {m}", group, "subset", "flagged")] for m in (25, 1))
        part = then["of"] / SECOND["of"]["S3, month 1", "all", "subset", "flagged"]
        total += 100 * part * (now.estimate - then.estimate)
        if group in many:
            scans += now["of"]
        if group == "second quarter":
            few = total
    assert total == pytest.approx(rise.estimate, abs=0.05)
    assert f"{total - few:.1f} of the {total:.1f} points come from the two groups" in said
    every = SECOND["of"]["S3, month 25", "all", "subset", "flagged"]
    assert f"only {scans:.0f} of the {every:,.0f} scans of the last month" in said

    more = [points("month 25, A5 minus S3", "check", q) for q in ("flagged", UNDER)]
    shown = "flagged {:.1f} points more than of those of the usual phone, a Galaxy S3, and {:.1f}"
    assert shown.format(*more) in said
    steps = [points("S3, a month minus the one before", "check", f"flagged, {k}") for k in LIMITS]
    assert steps[0] < more[0] < steps[1] and f"The {more[0]:.1f} are within" in said


def test_the_missing_phone_in_the_documents():
    columns = [
        (method, quantity)
        for method, second in (
            ("check", UNDER),
            ("subset", UNDER),
            ("sfknn", "flagged with 3 ghosts"),
        )
        for quantity in ("flagged", second)
    ]
    phones, table = (
        ("A12", "POCO", "S20", "S7", "tabS7"),
        TEXT["results.md"].split("## One phone")[1],
    )
    for name in (*phones, "mean"):
        due = f"share due to {'the phone, mean' if name == 'mean' else name}"
        shown = [f"{points(due, *column):+.1f}" for column in columns]
        assert row_of(table, name) == [x[1:] if x[1:] == "0.0" else x for x in shown]

    mean = [points("share due to the phone, mean", *column) for column in columns]
    shown = (
        "on average {:.1f} points to the check's false alarms, nearly all of it from two phones, "
    )
    shown += (
        "and {:.1f} to the subset method's. Of the tampered scans they flagged {:.1f} and {:.1f}"
    )
    assert shown.format(mean[0], mean[2], mean[1], mean[3]) in said_in("README.md")

    grid = pd.DataFrame(
        [[points(f"{p}, map without {q}", "check", UNDER) for q in phones] for p in phones],
        index=phones,
        columns=phones,
    )
    others = grid.where(~np.eye(5, dtype=bool))
    alone, own = grid.loc["tabS7", "tabS7"], others.loc["tabS7"]
    said = said_in("results.md")
    assert f"flagged {alone:.1f} % of them there, and {own.min():.1f} to {own.max():.1f} %" in said
    middle = np.nanmean(others)
    added_up = middle + 4 / 3 * (own.mean() + others["tabS7"].mean() - 2 * middle)
    assert f"would come to {added_up:.0f} %" in said
    assert alone - added_up == pytest.approx(points("share due to tabS7", "check", UNDER))


def test_the_error_of_every_method_in_every_setting_is_there():
    """The second condition of section 8 of the plan."""
    table = OUTCOMES["tampering/every_setting"]
    errors = table[(table.variant == "as_planned") & (table.quantity == "error (m)")]
    errors = errors[errors.scans_of == "all"]
    study = predicting.Tampered(predicting.Folders())
    every = [None, *predicting.tamperings(study.study)]
    wanted = {(m, str(s or "untampered")) for m in bench.ALL for s in every}
    wanted |= {
        (m, str(s or "untampered"))
        for m in bench.MASKS
        for s in every
        if predicting.is_masked(s, study.main)
    }
    assert len(wanted) == 25 * 37 + 2 * 13  # untampered and 36 settings, 12 of them for the masks
    for survey in MAIN["surveys"]:
        there = errors[errors.survey == survey]
        there = there[~there.method.str.contains(" minus ")]
        assert set(zip(there.method, there.setting)) == wanted
        assert there.estimate.notna().all()


def test_every_method_is_explained_under_its_name():
    table = TEXT["methods.md"].split("## Tampering")[0]
    first = [line.split("|")[1] for line in table.splitlines() if line.startswith("| `")]
    assert sorted(re.findall(r"`(\w+)`", " ".join(first))) == sorted([*bench.ALL, *bench.MASKS])


def test_every_data_set_has_its_record_and_licence():
    for survey in TITLES:
        row = next(x for x in TEXT["surveys.md"].splitlines() if x.startswith(f"| `{survey}`"))
        url = fetching.ARCHIVES[survey]["url"]
        number = re.search(r"\d{3,}", url)[0]
        assert number in row and "CC BY 4.0" in row


def row_of(text, start):
    line = next(line for line in text.splitlines() if line.startswith(f"| {start}"))
    return [cell.strip() for cell in line.strip("|").split("|")[1:]]


def test_the_stored_settings_are_those_of_the_plan():
    """The table of section 6 against outcomes/calibration/, and the margins against
    tampering.json."""
    plan = TEXT["plan.md"].split("## 6 Settings")[1].split("## 7 Intervals")[0]
    shown = {
        name: row_of(plan, start)
        for name, start in {
            "sd": "σ (dB)",
            "mock threshold": "Threshold of MULD, log10, mock map",
            "threshold": "Threshold of MULD, log10, all",
            "scans": "Reference scans",
            "values": "Reference values",
            "knn": "kNN, k",
            "clean": "LightGBM, leaves",
            "dropped": "LightGBM: dropped",
            "shifted": "LightGBM: shifted",
            "learned": "Expected half-width, subset",
            "check": "Expected half-width, check",
            "margin": "Margin of section 7",
        }.items()
    }
    for column, survey in enumerate(MAIN["surveys"]):
        found = Calibrated.load(ROOT / "outcomes" / "calibration" / survey)
        plan_says, facts = {k: v[column] for k, v in shown.items()}, found.facts
        widths = facts["expected_half_widths"]
        assert float(plan_says["sd"]) == found.least_sd
        assert plan_says["threshold"] == f"{found.enough:.4f}"
        assert plan_says["mock threshold"] == f"{widths['threshold_on_the_mock_map']:.4f}"
        assert int(plan_says["scans"].replace(",", "")) == facts["mock_scans"]
        values = [int(n.replace(",", "")) for n in re.findall(r"\d+,\d+", plan_says["values"])]
        assert values == list(facts["reference_values"].values())
        for kind, size in facts["reference_values"].items():
            assert sum(len(half[kind]) for half in found.halves) == size
        trainings = ("clean", "dropped", "shifted")
        ks = [found.best[f"knn_{t}"]["k"] for t in trainings]
        assert plan_says["knn"] == " / ".join(map(str, ks))
        for training in trainings:
            size = found.best[f"trees_{training}"]
            assert plan_says[training] == f"{size['leaves']} × {size['trees']}"
        assert plan_says["learned"] == f"{widths['subset minus learned']:.4f}"
        assert plan_says["check"] == f"{widths['check minus subset']:.4f}"
        assert float(plan_says["margin"]) == MAIN["surveys"][survey]["margin_m"]
        errors = {float(sd): error for sd, error in facts["error_by_least_sd"].items()}
        assert min(errors, key=errors.get) == found.least_sd


def test_the_half_widths_that_were_held_back():
    table = OUTCOMES["tampering/what_took_part"].set_index(["quantity", "survey"]).value
    widths = table["expected half width of the false alarms"]
    said = " ".join(TEXT["since-the-plan.md"].split())
    shown = (
        "{:.4f} in the UJI library, {:.4f} in Minho, {:.4f} in DLULIB and {:.4f} in UJIIndoorLoc"
    )
    assert shown.format(*(widths[survey] for survey in MAIN["surveys"])) in said
    assert (widths <= 0.05).all()
    for survey in MAIN["surveys"]:
        facts = Calibrated.load(ROOT / "outcomes" / "calibration" / survey).facts
        assert facts["expected_half_widths"]["false alarms"] == pytest.approx(widths[survey])


def test_the_settings_of_the_second_study_are_those_of_the_plan():
    plan, second = TEXT["plan.md"].split("## 10 Second plan")[1], settings("untouched")
    sizes = second["phones"]["sizes"]
    assert row_of(plan, "Phone left out") == list(sizes)
    assert [int(n) for n in row_of(plan, "Test scans of this")] == [s for s, _ in sizes.values()]
    assert [int(n) for n in row_of(plan, "Their places")] == [p for _, p in sizes.values()]
    assert second["months"]["later"] == list(range(2, 26))
    maps = [int(n.replace(",", "")) for n in row_of(plan, "Scans in the map")]
    assert np.sum(maps) == 4 * second["phones"]["map_size"][0]  # each phone is missing once


def test_all_hashes_have_a_name():
    lines = (ROOT / "docs" / "frozen.sha256").read_text(encoding="utf-8").splitlines()
    assert all(re.fullmatch(r"[0-9a-f]{64}  \S.*", line) for line in lines)
    assert len({line[66:] for line in lines}) == len(lines)


def test_the_package_and_the_citation_have_one_version():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    package = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^version: (.+)$", citation, re.MULTILINE)[1] == cli.__version__
    assert f'version = "{cli.__version__}"' in package
    assert json.dumps(cli.__version__) in package
