# Methods, and what they are called in the tables

[plan.md](plan.md) says what each method does and why. This page is the way from there to the program: the
name in the tables of `outcomes/`, and the place in `tampered_aps/`.

## Locators

| In the tables | What it is | Program |
|---|---|---|
| `subset` | M-IDM with MULD, the subset method of the plan | `locators/gaussian.py`, `SubsetSums.estimate` |
| `check` | the per-AP check | `locators/per_ap.py`, `PerApCheck` |
| `trees_dropped` | LightGBM trained with dropped APs, the learned method of the plan | `locators/trained.py`, `Trees` |
| `middle` | the middle of the floor with the most map scans | `gaussian.py`, `middle_of_map` |
| `product`, `idm` | Bayesian product (M = 0) and IDM (M = N - 1) | `gaussian.py`, `SubsetSums.posterior` |
| `subset_told` | M-IDM that is told how many tampered APs the scan still hears | the same |
| `subset_ratio` | MULR in place of MULD | `SubsetSums.estimate(by_ratio=True)` |
| `subset_own_scans` | MULD with the threshold from the scans the map is made of, as in the thesis | `calibration.py`, `threshold_from_own_scans` |
| `subset_check_count` | M-IDM with M from the per-AP check | `study/bench.py` |
| `check_best_place`, `check_one_sd`, `check_fixed_p`, `check_one_round` | the check with one part changed | the settings of `PerApCheck` |
| `check_all_changed` | all four changes at once: a fixed threshold on a single scan | the same |
| `sfknn` | SFKNN | `locators/neighbours.py`, `Sfknn` |
| `knn_clean`, `knn_dropped`, `knn_shifted` | nearest neighbours by training | `neighbours.py`, `Neighbours` |
| `knn_median` | nearest neighbours with the median distance | the same |
| `trees_clean`, `trees_shifted`, `nets_clean`, `nets_dropped`, `nets_shifted` | LightGBM and small networks by training | `trained.py` |
| `masks`, `masks_even` | the learned method on twenty copies without the suspicious APs, and the control | `locators/hiding.py` |

In three places a method differs from its paper, and the plan says so where it describes them: the
threshold of MULD comes from held-out scans, the floors are decided before the position, and SFKNN has the
weights and the reach that I read into a paper that leaves them open.

## Tampering

`tampering.py` has the five kinds. A setting is written as kind, strength and number of APs:
`shift+20dB_3ap` is the main tampering, `ghost_5ap` lets five APs turn up that the scan did not hear.

## Settings

`calibration.py` finds them on the map scans. Mine are in `outcomes/calibration/`, a pair of files per map:
`.json` has the smallest SD, the threshold of MULD, the sizes of the learned models and all errors they were
chosen by, `.npz` the reference values of the check. `run` uses these files. `tampered-aps calibrate` works
them out again and writes to `recalibrated/`; `run --calibration recalibrated --runs runs_recalibrated` takes
them from there. It needs a folder of its own, because a run keeps every answer that is already stored; give
`score` the same `--runs`. The file `made_with.json` in that folder says which settings and packages the
answers are from, and a run with others stops. `reproduce` does all of this in `runs/`, with settings it has
found itself.

Everything else that is set by hand is in `study/tampering.json` and `study/untouched.json`.

## Tables

`outcomes/tampering/` is the main study.

| Table | A row is |
|---|---|
| `comparisons.csv` | one of the three quantities on one data set, with both intervals, which of them decides and the verdict. `variant` is `as_planned`, or one of the changed models of section 9 (below), for which the verdict is a description. "First" and "second" are the two methods in the order of `quantity`; the `untampered_` columns are the same difference without tampering, with a 95 % interval |
| `every_setting.csv` | a quantity of one method in one setting, with a 95 % interval over the test places. `scans_of` names a part of the test: a survey, a building, a file, a quarter by APs heard |
| `what_took_part.csv` | how many scans, places and readings were left out, and what the limits of -10 and -100 dBm did |
| `seconds_per_scan.csv` | the time of one method for a scan, wall clock and processor, on 200 untampered scans with two threads |

More names under `variant`: `mock_test` is the held-out part of the map, `before_the_map` the two early Minho
surveys. The changed models are `least_sd_halved` and `least_sd_doubled` (the smallest SD),
`rarely_heard_at_-100` (the mean in dBm where a place heard an AP less than twice, otherwise -110) and
`without_strong`, the run without readings from -20 dBm up.

`outcomes/untouched/` is the second study, and `months.png` there shows its 25 months.

| Table | A row is |
|---|---|
| `months_and_phones.csv` | a quantity of one detector. `table` is `months`, `differences`, `phones left out` (the 5 x 5 table and the share due to each phone) or `phones of the map` (UJIIndoorLoc, by phone number) |
| `days.csv` | first and last day of a month's scans and their mean distance from the last day of the map |
| `maps_without_a_phone.csv` | what the calibration found on each of the five TUJI1 maps |
| `what_took_part.csv` | as above |

Quantities: `rise (m)` is the error minus the one without tampering on the same scans. `flagged` is the
share of scans a method takes as tampered with, with or without reason. `count right` is how often the
estimated number of tampered APs is exactly the number still heard. Precision, recall and F1 count single
APs. `cost (m)` is what acting on a detector adds to the error of the Bayesian product when nobody tampers.
