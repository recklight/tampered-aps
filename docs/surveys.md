# Data sets

`tampered-aps download` gets the archives from the records below, checks their SHA-256
(`tampered_aps/surveys/downloads.json`) and unpacks the needed parts into `data/<name>/`. Nothing of the
data is in this repository. They belong to their authors and keep their licences; if you use them, please
cite the papers.

| Name | Data set | Record | Licence |
|---|---|---|---|
| `uji_library` | UJI library, version 2.2 | [Zenodo 3748719](https://doi.org/10.5281/zenodo.3748719) | CC BY 4.0 for the data according to its Readme, MIT according to the record |
| `uminho` | Minho (UMinho DSI), version 1.1.0 | [Zenodo 6928554](https://doi.org/10.5281/zenodo.6928554) | CC BY 4.0 for the data, MIT for its scripts |
| `dlu_library` | DLULIB | [Zenodo 19434712](https://doi.org/10.5281/zenodo.19434712) | CC BY 4.0 on its page; the registration of the DOI also lists Apache 2.0 |
| `uji_buildings` | UJIIndoorLoc | [UCI 310](https://doi.org/10.24432/C5MS59) | CC BY 4.0 |
| `tuji_phones` | TUJI1 | [Zenodo 7641701](https://doi.org/10.5281/zenodo.7641701) | CC BY 4.0 |

The papers:

- G. M. Mendoza-Silva, P. Richter, J. Torres-Sospedra, E. S. Lohan, J. Huerta, "Long-Term WiFi
  Fingerprinting Dataset for Research on Robust Indoor Positioning", Data 3(1):3, 2018
- I. Silva, C. Pendão, A. Moreira, "Collection of a Continuous Long-Term Dataset for the Evaluation of
  Wi-Fi-Fingerprinting-Based Indoor Positioning Systems", Sensors 22(22):8585, 2022
- K. Nguyen-Huu et al., "DLULIB: a multi-floor WiFi Fingerprinting dataset for indoor positioning in Dalat
  University library", Data in Brief 69:113292, 2026
- J. Torres-Sospedra et al., "UJIIndoorLoc: A new multi-building and multi-floor database for WLAN
  fingerprint-based indoor localization problems", IPIN 2014
- L. Klus et al., "TUJI1 Dataset: Multi-device dataset for indoor localization with high measurement
  density", Data in Brief 54:110356, 2024

## What is read

| Name | Map | Test |
|---|---|---|
| `uji_library` | the training files of month 1 (`trn..`) | the test files of month 1 (`tst..`); for the second study those of months 2 to 25 |
| `uminho` | survey of 2019-06-11 | six surveys from 2019-07-03 to 2019-12-11; for a description the two before the map |
| `dlu_library` | the training workbooks with 20 scans per place | the testing workbooks |
| `uji_buildings` | `trainingData.csv` | `validationData.csv` |
| `tuji_phones` | the training part without one phone | the testing part without nine scans that repeat one of the training part |

Sections [2](plan.md#2-data) and [10](plan.md#10-second-plan-false-alarms-without-tampering) of the plan
have the numbers of scans and places and what is peculiar about each set. A run stops if it finds other
numbers. Four things that are easy to get wrong:

- Not heard is written as +100 in three of the sets and as -100 in DLULIB; Minho leaves the AP out.
- The library's floors 3 and 5 are neighbours.
- UJIIndoorLoc has Web Mercator coordinates. A metre on the ground is 1.305 m there, and the errors in the
  tables are in these longer metres.
- A phone number of UJIIndoorLoc stands for a model with one Android version, not for a single phone.
