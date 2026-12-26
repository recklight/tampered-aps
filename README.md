# tampered-aps

Wi-Fi positioning compares the signal levels in a scan with a map that was measured beforehand. If somebody
forges some of the access points (APs), makes them louder or switches them off, the position comes out
wrong. This project asks which kind of method is off by the least when that happens, and how often a
detector cries wolf when it does not:

- the subset method: a likelihood summed over subsets of the APs, which estimates how many of them are
  forged (M-IDM with MULD);
- the check: a test of every AP against the map, which drops the ones that do not fit;
- the learned method: gradient-boosted trees trained on scans with randomly dropped APs.

They are compared on four public data sets, with simulated tampering. I published the [plan](docs/plan.md)
with its rules when the predictions were stored, but before computing any score.

No method was best everywhere. The check of every AP was far ahead in one building, but flagged 74 % of the
untampered scans there; the interval of its false alarms stayed under 10 % in two of the four data sets. Under
the main tampering, plain nearest neighbours, which defend against nothing, had a smaller mean error than all
three methods in the other three data sets, by 0.3 to 0.7 m. Without tampering they had the largest there.

Fu-Kai Chuang, Independent Researcher, Taiwan

## Results

The main tampering raises three APs of a scan by 20 dB. The first two columns are differences of the mean error
in metres (horizontal distance plus 3 m per wrong floor); below 0 the first of the two is better. The third is
the share of untampered scans that the check flags. The intervals are at 99.583 %, which keeps all twelve
together at 95 %. In round brackets is the difference without tampering, which has no verdict; its 95 %
interval is in [comparisons.csv](outcomes/tampering/comparisons.csv).

| Data set | Subset minus learned | Check minus subset | False alarms of the check |
|---|---|---|---|
| UJI library | +0.03 [-0.17, +0.22], practically the same (untampered +0.16) | +0.26 [+0.14, +0.38], practically the same (untampered +0.13) | 2.1 % [0.9, 3.2], under control |
| Minho | +1.08 [-0.76, +2.92], uncertain (untampered +1.28) | -4.34 [-6.06, -2.62], check more accurate (untampered -3.64) | 73.7 % [66.1, 81.3], not under control |
| DLULIB | -0.20 [-0.33, -0.07], practically the same (untampered +0.13) | +0.76 [+0.66, +0.85], subset more accurate (untampered +0.08) | 9.9 % [7.7, 12.1], uncertain |
| UJIIndoorLoc | -2.43 [-3.18, -1.68], subset more accurate (untampered -0.57) | +0.62 [+0.24, +0.99], practically the same (untampered +0.21) | 6.5 % [4.5, 8.8], under control |

Practically the same: the whole interval is closer to 0 than half the distance between neighbouring map places
(0.90, 1.80, 0.60 and 1.45 m), whether it contains 0 or not. More accurate: the interval leaves out 0 and the
difference is at least that large. Under control: the whole interval is at most 10 %; not under control: all of
it is above. Everything else is uncertain. The plan fixed these rules. The rest has no verdict in the plan:

- Nearest neighbours without any defence had errors of 2.49 m in the UJI library, 5.52 m in DLULIB and 8.73 m
  in UJIIndoorLoc under the main tampering; the best of the three methods had 2.77, 6.24 and 9.38 m. Without
  tampering it was the other way round: 2.40, 5.08 and 9.42 m against 2.05, 3.54 and 8.79 m. With three APs
  switched off they had 8.00 m in DLULIB and 18.46 m in UJIIndoorLoc, the subset method 4.44 and 9.43 m.
- Dropping what the check named did not always help. With all APs kept its error was smaller in DLULIB (6.56
  against 7.00 m) and UJIIndoorLoc (9.31 against 10.00 m), and larger in Minho (1.88 against 0.81 m).
- The check found 4 % of the raised APs in the UJI library, 14 % in UJIIndoorLoc and 36 % in DLULIB. In Minho
  it found 88 %, but only 24 % of the APs it named there had been raised.
- I worked out the verdicts again with one setting changed at a time; 9 of 39 came out differently. With the
  smallest standard deviation doubled, the lead of the check in Minho shrinks to 1.5 m and would be uncertain.
- Against three APs that turn up although the scan did not hear them, the check had the smallest error of the
  three methods in all four data sets (in the UJI library by only 0.03 m). It found 70 to 99 % of these APs.

### When nobody tampers

![Share of flagged scans in the UJI library by days since the map](outcomes/untouched/months.png)

UJI library, with 95 % bands; the circles are another phone in the last month. SFKNN rejects a scan when two of
its APs are too far apart on the map. Louder APs do nothing to it; there, three APs turn up that were not heard.

A second study counts false alarms months later and with another phone. APs that were really replaced or moved
count as such too, because the data do not record them. In the UJI library the check flagged 1.6 to 4.5 % of the
untampered scans in each of 25 months, always with the same phone. In Minho it was 74 % within six months of the
map, so the age of the map alone does not explain that. The check also misses most of the tampering in the
library: it flagged 10.5 % of the tampered scans in the first month and 26.5 % in the last. The subset method
flagged 20.4 and 7.6 % of the untampered scans in these two months, and 63.0 and 40.4 % of the tampered ones.

On a fifth data set, TUJI1, five phones scanned the same points and each map lacks one of them. The missing
phone, and perhaps a walk of its own, added on average 6.8 points to the check's false alarms, nearly all of it
from two phones, and 9.3 to the subset method's. Of the tampered scans they flagged 1.0 and 5.6 points more.

[docs/results.md](docs/results.md) has more, [outcomes/](outcomes/) all tables ([how to read
them](docs/methods.md)). I wrote the programs again for this repository. Their scoring makes the same tables
from my stored answers; the answers I repeated only in part ([docs/since-the-plan.md](docs/since-the-plan.md)).

## Your own scans

```bash
git clone https://github.com/recklight/tampered-aps.git
cd tampered-aps
pip install -e .
tampered-aps check examples/map.csv examples/scans.csv
```

This locates twelve made-up scans, four of them with two APs raised by 25 dB, and finds three of the four. A
scan without suspicious APs is no proof that nobody tampered: in three of the four data sets the check found
only 4 to 36 % of the raised APs, and it cannot see APs that are missing. [docs/using-it.md](docs/using-it.md)
shows the output, the format of your files and how to do it in Python.

## Running it again

`tampered-aps reproduce --processes 2` gets about 740 MB of [data](docs/surveys.md), runs and scores both
studies and prints how the tables differ from mine. My own runs took about 38 hours, added up over the
processes. [docs/using-it.md](docs/using-it.md) has the single steps, times and memory.

## Limits

- All tampering is simulated. Somebody who knows the defence can do worse.
- The verdicts on the two differences hold only for +20 dB on three APs. In the plan I called that one of the
  easiest to notice, but in every data set the check flagged more scans at +30 dB, with random levels and when
  APs turned up that the scan had not heard.
- Nobody but me can confirm when the plan was written, or that I had no scores yet when I published it.
  Everybody can see that the plan was here before the scores.
- The test scans are not unseen: I had counted them before, and located many of them without tampering in
  [radiomap-drift](https://github.com/recklight/radiomap-drift), which is about other phones and maps that
  have aged.
- Errors on UJIIndoorLoc are in Web Mercator metres, 1.305 of which make one on the ground.
- [Section 13 of the plan](docs/plan.md#13-weak-points) has more.

## Sources and licence

IDM is by Fang, Chuang and Wang (2012); M-IDM, MULD and MULR are from Lai's master's thesis (Yuan Ze University,
2012). SFKNN is by Machaj et al. (2024). Shifat et al. (2025) compare AP by AP with the map at the estimated
position, for many queries at one place. Doing it on a single scan, the calibration on held-out scans and the
threshold of MULD from folds are mine. The full list is in [section 14 of the plan](docs/plan.md#14-sources).

Code: MIT ([LICENSE](LICENSE)). The data sets belong to their authors and are not in this repository. Please
cite [CITATION.cff](CITATION.cff).
