# The plan

On 22 December 2026 at 21:10 (UTC+8) I froze two plans together with all 36 program files of the project at
that time: a main plan, in which twelve quantities get a verdict, and a second plan, which only describes how
often the detectors raise a false alarm. This file states both in English. It is not a translation line by
line. The frozen texts are in Chinese and not public, so nobody else can check now whether this file says the
same. Where it differs from them, they count, and if I find a difference, it will go into
`docs/since-the-plan.md`.

[frozen.sha256](frozen.sha256) has the hashes of the plans, the freeze record, the programs and the settings,
and one each over the lists of the stored predictions and of their input files. Three things to know about it:

- Not all of the 36 files carry out the plans. Some take stock of the data or repeat an older method.
- The programs that I publish later will be sorted and named differently, so their hashes will not be in this
  list. The list ties down the files that computed the predictions and will compute the scores.
- The file that says where the data are ("settings 1") is not part of the freeze record. I took its hash on 26
  December.

What this file can show, and what it cannot:

- The predictions of the main plan were finished on 23 December, before this file was published. I have checked
  that the files are whole, but not looked at a value in them.
- No score had been computed when this file was published. I compute the scores afterwards.
- Nobody but me can confirm the dates before the publication, or that no score had been computed by then. The
  hashes tie me to the files I had on the day of the publication; they do not prove when I wrote them.

Contents: [1 Question](#1-question) · [2 Data](#2-data) · [3 Tampering](#3-tampering) ·
[4 Error](#4-error) · [5 Methods](#5-methods) · [6 Settings](#6-settings-found-on-the-map-data) ·
[7 Verdicts](#7-intervals-and-verdicts) · [8 Limits I set myself](#8-stopping-and-what-counts-as-done) ·
[9 Described only](#9-described-only) · [10 Second plan](#10-second-plan-false-alarms-without-tampering) ·
[11 Seen before](#11-what-i-had-seen-before) · [12 Since the freeze](#12-since-the-freeze) ·
[13 Weak points](#13-weak-points) · [14 Sources](#14-sources)

## 1 Question

Wi-Fi fingerprinting compares the signal levels in a scan with a map measured beforehand. If somebody
forges a few access points (APs), boosts them or switches them off, the estimated position moves. Which kind
of method is off by the least while that happens? Three are compared:

| Short name | Method |
|---|---|
| subset method | M-IDM with MULD: a likelihood summed over all subsets of the APs, the number of forged APs estimated from the scan |
| per-AP check | test every AP against the map at the estimated position, drop the ones that do not fit, locate with the rest |
| learned method | LightGBM trained on the map scans plus copies with randomly dropped APs |

Three quantities on each of four public data sets get a verdict, twelve in all:

| Quantity | Definition |
|---|---|
| subset minus learned | mean error of the subset method minus mean error of the learned method, under the main tampering |
| check minus subset | mean error of the per-AP check minus mean error of the subset method, under the main tampering |
| false alarms | share of untampered test scans in which the per-AP check rejects at least one AP |

The main tampering adds 20 dB to three APs of a scan (section 3). All three quantities use the same test
scans: those that hear at least 5 APs after the APs unknown to the map have been taken out. Everything else
in this file is described and gets no verdict.

I judge the error under tampering and not its rise. The rise rewards methods that are bad to begin with:
always answering the middle of the floor has a rise of 0. The error in turn favours a method that is good
without tampering, so the results will show the same difference without tampering next to each of the first
two quantities, with a 95 % interval and no verdict. What I will claim is "more accurate under tampering",
never that a method is more stable.

## 2 Data

| | UJI library | Minho | DLULIB | UJIIndoorLoc |
|---|---|---|---|---|
| Map (training scans) | month 1: 8,640 at 48 places | survey of 2019-06-11: 980 at 49 places | 13,000 at 650 places | 19,937 at 933 places |
| Test scans | month 1: 3,120 at 212 places | six surveys, 2019-07-03 to 2019-12-11: 5,840 at the same 49 places | 6,500 at the same 650 places | validation part: 1,111 at 1,053 places |
| Kept back | test files of months 2 to 25 | three surveys from 2020-01-15 on | nothing | nothing |
| Floors | 2 | 1 | 3 | 13 (building and floor) |
| Written for "not heard" | +100 | the AP is not listed | -100 | +100 |
| APs per map scan, median / most | 18 / 42 | 56 / 81 | 10 / 17 | 17 / 51 |
| Median distance between neighbouring map places (m) | 1.79 | 3.60 | 1.20 | 2.90 |

The frozen text gives 49 instead of 42 for the UJI library, which is the most over the training scans of all 25
months.

A place is a distinct (floor, x, y), with x and y rounded to three decimals. Before anything else, the APs
that the map never heard are taken out of the test scans, for every method; how many readings that costs is
reported. Map scans that heard no AP at all are left out (76 in UJIIndoorLoc, none in the other three).

- **UJI library.** Month 1 has the densest map, 180 scans per place, and no time passes between map and
  test. Of the test scans, 1,152 (37 %) are at the 48 map places, 24 at each, and 1,968 (63 %) at 164 new
  places, 12 at each. The new places are 1.0 m from the nearest map place in the median, 2.37 m at most.
  The map scans face two directions and 1,392 test scans (44.6 %) face the two others; among the scans at
  map places it is half. The floors are numbered 3 and 5 but are neighbours. The first of the six scans in
  a row may be a stale reading from the phone's cache; I keep it in map and test.
- **Minho.** There is no official split. The map is the first survey that covers all 49 places, with 20
  scans at each. The test is the six surveys of the following half year: 2019-07-03, 07-29, 09-11, 10-09,
  11-13 and 12-11. Two surveys from before the map (26 and 43 places) are only described. Neither plan
  opens the three from 2020 on.
- **DLULIB.** Test and map are at the same places, 10 and 20 scans at each, so errors will be smaller than
  elsewhere. Methods are compared within a set, never between sets.
- **UJIIndoorLoc.** The official test part is not public, so the validation part is the test, as is common.
  It was measured three months later. Only 18 of its 1,053 places are in the map and only two phone numbers
  are in both parts, so time, place and phone cannot be told apart. The 137 map readings of 0 dBm stay as
  they are; one of the sensitivity runs takes out everything from -20 dBm up.

TUJI1 and Tampere have too few scans per place for one Gaussian per place, which two of the three methods
need. The main plan does not use them. The second plan uses TUJI1 with neighbouring points merged.

## 3 Tampering

All tampering is simulated on the test scans. I found no public set with a measured attack.

| Kind | What happens to the M chosen APs | Values |
|---|---|---|
| shift | the reading is moved | +10, +20, +30, -10 or -20 dB |
| random | the reading is replaced | uniform between -70 and -30 dBm |
| copied | the reading is replaced by that of another, untouched AP of the same scan plus a bit; the other AP disappears from the scan | plus uniform 0 to 10 dB |
| silenced | the AP is no longer heard | |
| ghost | M APs that are in the map and that the scan did not hear turn up | uniform between -70 and -30 dBm |

M is 1, 2, 3 or 5. With five shifts that makes 36 settings, and no tampering is the 37th. **The main tampering
is a shift of +20 dB on three APs**, the only tampering with a verdict. Chen et al. (2006, 2009) and Shifat et
al. (2025) all use shifts, Shifat et al. only downward ones. With three APs a scan needs five, which at least
95 % of the map scans have in every set. The 20 dB and the three are my choice. A jump of 20 dB is also one of
the easiest to notice, see section 13.

- The M APs are drawn at random from those the scan hears, for "ghost" from those in the map that it does not
  hear. A scan takes part if it hears at least M + 2 APs; "copied" needs 2M + 2, because the M donors are
  different APs of the same scan. "Ghost" also needs M APs in the map that the scan does not hear. A scan that
  cannot take part is left out for all methods in that setting, and the number is reported. A scan with three
  APs therefore takes part only when M is 1, one with four when M is 1 or 2, and neither in the twelve
  quantities.
- Every scan gets five draws per setting, seeds 0 to 4, the same for all methods. Its error is the mean over
  the five, and the statistics start from there. For one seed the first four kinds hit the same APs, and the
  APs hit at a small M are among those hit at a larger one.
- A tampered reading is capped at -10 dBm, and below -100 dBm it counts as not heard. In UJIIndoorLoc a
  reading of 0 dBm therefore goes down when 20 dB are added; how often that happens is reported.

## 4 Error

The error of a scan is the horizontal distance plus 3 m for every floor it is off, after equation 2 of Machaj
et al. (2024), with the absolute value that the printed formula lacks. The two floors of the UJI library count
as one apart. In UJIIndoorLoc the penalty compares the floor numbers only: a wrong building gets none of its
own, since the distance is large already. The error of a method is the mean over the test scans.

## 5 Methods

### The model shared by the probabilistic methods

Every place has one Gaussian per AP, with the mean and the variance (n - 1) of the readings heard there. The
standard deviation is at least σ, a lower limit with one value per set (section 6). Where a place heard an AP
fewer than twice, the AP gets mean -110 dBm and standard deviation σ; the lowest reading in the four maps is
-104. A scan uses only the N APs it hears. With a posterior over the places, the position is taken in two
steps: the floor with the most posterior mass (the first in order on a tie), then the mean of its places
weighted by the posterior.

### Subset method: M-IDM with MULD

If M of the N APs are forged, M-IDM gives a place the sum, over all subsets of N - M APs, of the product of
their densities. That sum is an elementary symmetric polynomial. I compute it with the usual recursion on
logarithms, so the number of APs needs no limit. M = 0 is the plain Bayesian product and M = N - 1 is IDM.

MULD estimates M. Let W(M) be the largest posterior over the places for a given M.

1. Take the largest Bayesian product over the places, as log10. If it reaches a threshold, M = 0.
2. Otherwise M is where W(M - 1) - W(M) is largest, the smaller M on a tie.
3. The position comes from M-IDM with that M.

The threshold is the largest value that at least 90 % of untampered scans reach. In the thesis behind MULD
those are the scans the map was built from, which flatters them. I take them from five folds of the map scans
(seed 0), each fold scored on a map without it. The folds come in two kinds. One holds out scans at every
place, like a test at map places; the other holds out whole places, like a test at new ones. The two are mixed
by the share s of the real test scans that are at map places: 1 for Minho and DLULIB, 0 for UJIIndoorLoc (18
places in 1,053 are ignored), 1,152/3,120 for the UJI library, and it stays as it is when scans drop out. The
APs that the rest of the map does not have are taken out of a fold first. Scans with fewer than 5 APs then do
not count towards the threshold.

One weakness is foreseeable: the size of the product depends on N, so a single threshold will flag scans
with many APs too often and scans with few too rarely.

### Per-AP check

1. A first posterior w over all places from M-IDM with M = ⌊(N - 1)/2⌋.
2. For every AP a, the statistic T = Σ w_j |z_j|: how many standard deviations its reading is from the mean
   at place j, averaged with w.
3. p = (1 + number of reference values ≥ T) / (number of reference values + 1).
4. Benjamini-Hochberg at q = 0.05 over the N p-values. The rejected APs are taken as forged.
5. If any was rejected, the rest gets one more round: w becomes the posterior of the Bayesian product of the
   remaining APs, and steps 2 to 4 are repeated on them with the same reference values. There is no third
   round.
6. The position is that of the Bayesian product of the APs still left. If none is left, the posterior is
   flat, which gives the middle of the floor with the most places. Such scans are counted.

The reference values are the T of untampered scans held out of the map (section 6), one collection per set.
They contain what the statistic does by itself: that an AP pulls the posterior towards itself, that places
are new, that some APs were rarely heard, that readings are integers. They do not contain the time and the
phones that lie between map and test, and that is what the false alarms measure. In the UJI library
p = s · p(map places) + (1 - s) · p(new places), each from its own reference values, with the s from above.

The second round only starts after a rejection in the first, so the share of false alarms is that of the first
round. Benjamini-Hochberg would hold it at 5 % if the p-values were valid for every kind of scan and
independent or positively dependent. Mine are calibrated for all scans together, and those of one scan share a
posterior, so it can be higher.

Comparing AP by AP with the map at the estimated position follows Shifat et al. (2025), who do it over many
queries.

### Learned methods

Features are the APs that the map heard, scaled as (level + 110) / 80, with -110 dBm for not heard. The floor
is a classification. The coordinates are a regression on the training scans of the predicted floor.

| Model | Setting |
|---|---|
| kNN | k from 1, 3, 5, 7, 9; Euclidean distance; floor by majority, on a tie that of the nearest neighbour among the tied floors; coordinates from the k nearest on that floor, weighted by 1/distance, where scans at distance 0 share all the weight |
| LightGBM | leaves from 15, 31, 63 and trees from 200, 500; learning rate 0.05, feature fraction 0.8, seed 0, deterministic with two threads |
| small neural network | two layers of 256 and 128 units, ReLU, early stopping, mean of seeds 0, 1 and 2; coordinates standardized per floor. Nothing is tuned |

Everything not listed is the default of scikit-learn 1.7.2 and LightGBM 4.7.0. Each model is trained in three
ways:

- clean: the map scans;
- dropped APs: the map scans and five copies in which every heard AP is missing with probability 0.2 (seed 0);
- shifted APs: the map scans and five copies with the shift of section 3, M from 1 to 5 and ±10 or ±20 dB
  drawn for every scan (seeds 5 to 9). A scan with fewer than M + 2 APs stays as it is.

**The learned method of the verdicts is LightGBM with dropped APs.** Like the subset method it knows nothing
about the kind of attack, and Shifat et al. (2025) use LightGBM on the UJI library data too. I picked it
before I had any result; it need not be the best of the nine.

### For comparison, without a verdict

- The middle of the most common floor of the map scans, which every method should beat.
- The Bayesian product (M = 0); IDM (M = N - 1); M-IDM told the number of forged APs the scan still hears,
  which nobody knows in practice.
- MULR, which takes the largest ratio W(M - 1)/W(M) instead of the difference.
- MULD with the threshold from the map's own scans, as in the thesis (scans with 5 APs or more).
- M-IDM with M from the per-AP check, at most N - 1. No AP is dropped, so this compares the check with
  MULD's threshold as two ways of finding M.
- SFKNN, after algorithm 3 of Machaj et al. (2024). An AP sits at the mean of the map scans that heard it,
  weighted by 10^(level/10), and reaches as far as the farthest of them. If two APs of a scan are farther apart
  than their two reaches together, the scan is rejected as spoofed. Otherwise kNN with k = 4 and equal weights
  locates it, with the floor found as for kNN above. Distances here are horizontal. The weights and the reach
  are my reading of a paper that leaves them open. The share it rejects and the error on the rest are reported
  apart.
- kNN with the median distance: the median of the absolute differences over the APs that the test scan hears,
  after the description in Li et al. (2019), with the k of the clean kNN.
- Masks: from M-IDM comes, for every AP, the probability that it is forged, averaged over M with W(M) as
  weights. Twenty masks (seed 0) drop each AP with its probability, the learned method locates every masked
  scan, and the answers are pooled: floor by majority, coordinates averaged over the masks that gave that
  floor. On a tie the floor of the unmasked scan counts, and if no mask gave that floor, its coordinates too.
  As a control, all APs of a scan are dropped with their mean probability.
- The per-AP check with one part changed at a time: T only at the most probable place; one standard
  deviation for the whole set in T (the root of the mean variance over places and APs heard at least twice, at
  least σ); p < 0.05 for every AP instead of Benjamini-Hochberg; only one round. The first two get their own
  reference values.
- All four changes at once, again with its own reference values. That is a fixed threshold on the difference
  between a reading and the map, for a single scan.

Left out: the test of Shifat et al. (2025) needs many queries at one place with the same APs forged. The
multi-voting of Li et al. (2019) needs measurements that these sets do not have. The truncated distance that
they compare (TDFM) needs to know about how many APs are forged; tuned without tampering it becomes plain
nearest neighbour. The frozen plan names one more idea of mine and rules it out; it has no part in the
analysis, so I do not describe it here.

## 6 Settings found on the map data

Everything here used training scans only and was finished before the freeze. The training scans are split
into a mock map and a mock test that stand to each other like the real map and test (seed 0):

| Set | Mock test |
|---|---|
| Minho, DLULIB | half of the scans at every place |
| UJIIndoorLoc | all scans at 311 of the 933 places |
| UJI library | all scans at 16 of the 48 places, and half of the scans at the other 32 |

As in the real test, APs unknown to the mock map are taken out first, and mock test scans with fewer than 5
APs do not count. Four steps, in this order:

1. σ from 0.5, 1, 2, 4, 8, 16 and 32 dB: the smallest mean error of the Bayesian product without tampering,
   the larger σ on a tie.
2. The k of the kNN and the leaves and trees of LightGBM, separately for each way of training: the smallest
   mean error without tampering, the first in the list on a tie. No tampered scan is looked at.
3. The threshold of MULD, on the mock map and on all map scans, and the reference values of the per-AP check.
4. A width check: would the intervals of section 7 be narrow enough for a verdict?

The mock test places are shuffled (seed 0) and split into two halves, in the UJI library separately for map
places and new places. Whenever mock test scans are checked, one half is tested against the reference values
of the other. The main run uses both halves together, with the full map. The full map is denser than the mock
map from which the values come, and I do not correct for that. In which order the rows and the draws are taken
is not spelled out here; the frozen text and the programs have it.

| | UJI library | Minho | DLULIB | UJIIndoorLoc |
|---|---|---|---|---|
| σ (dB) | 2 | 4 | 4 | 8 |
| Threshold of MULD, log10, mock map | -42.5267 | -78.7423 | -17.4330 | -45.6047 |
| Threshold of MULD, log10, all map scans | -38.6596 | -75.5629 | -16.9862 | -43.8749 |
| Reference scans | 5,759 | 490 | 6,332 | 6,435 |
| Reference values | 54,991 at map places, 52,719 at new ones | 26,820 | 64,556 | 117,436 |
| kNN, k: clean / dropped / shifted | 3 / 3 / 9 | 1 / 1 / 1 | 7 / 9 / 9 | 7 / 9 / 9 |
| LightGBM, leaves × trees: clean | 31 × 500 | 15 × 500 | 63 × 200 | 15 × 500 |
| LightGBM: dropped (the learned method) | 63 × 500 | 63 × 200 | 63 × 500 | 31 × 500 |
| LightGBM: shifted | 63 × 200 | 63 × 200 | 63 × 500 | 15 × 500 |
| Expected half-width, subset minus learned (m) | 0.1406 | 1.1417 | 0.1301 | 0.6824 |
| Expected half-width, check minus subset (m) | 0.1530 | 0.9660 | 0.1076 | 0.3355 |
| Margin of section 7 (m) | 0.90 | 1.80 | 0.60 | 1.45 |
| Expected half-width of the false alarms above 0.05 | no | no | no | no |

The programs read the unrounded values from the files behind this table, whose hashes are in "settings 2".

The width check runs the main tampering on the mock test. The scans per place are cut to those of the real test
(24 at map places and 12 at new ones in the UJI library, 10 in DLULIB, 1 in UJIIndoorLoc, all 10 in Minho).
Those kept at a place are drawn at random (seed 0), and scans with fewer than 5 APs are removed after that. The
half-width of the wider of the two intervals of section 7 is then multiplied by the root of mock places over
real places; the t interval uses the degrees of freedom of the real test (210, 48, 649 and 1,052). In the UJI
library this is done for the 32 and the 16 mock places separately, against 48 and 164 real ones, and the two
are weighted 0.369 and 0.631. The program gave out the half-widths of the two differences, and for the false
alarms only whether 0.05 is exceeded. It never gave out an estimate, so no quantity of section 1 was known
before the freeze, not even on the mock test.

For UJIIndoorLoc the plan says the factor is √(311/1,053). The program counts the places left after the scans
with fewer than 5 APs are gone, which makes it √(306/1,053). With 311 the two half-widths would be 0.8 %
larger, 0.688 and 0.338, and the decision the same.

The list for σ first ended at 8 dB. For UJIIndoorLoc the error was still falling there (11.27, 10.04 and
9.45 m at 2, 4 and 8 dB), so I added 16 and 32 for all four sets and chose again. No choice changed;
UJIIndoorLoc gave 9.62 and 16.06 m at the new values. By then I had seen the untampered mock errors and the
half-widths above, but no value of the twelve quantities.

## 7 Intervals and verdicts

The intervals say how much a result would change with other test places. The map, the trained models and the
five draws are held fixed. Two intervals are computed for each of the twelve quantities, and **the wider one
decides**:

- a percentile bootstrap that draws test places with all their scans, 100,000 times, seed 20261205, the same
  places for all methods. Percentiles are interpolated linearly;
- a t interval with the places as clusters: with S and n the sum and the number of scans at a place, and d the
  mean over all scans, the standard error is the standard deviation of (S - d·n) / mean(n) over the places,
  divided by the root of their number. Degrees of freedom are places minus 1.

Scans of one Minho place from all six surveys stay together. In the UJI library the 48 map places and the 164
new ones are drawn separately and weighted by their shares of the scans that take part (0.369 and 0.631 if none
drops out), so the estimate stays the plain mean over the scans. For the t interval the standard error is
worked out within each part, with that part's own mean, and the two are combined as the root of the sum of
(share × standard error)²; it has two degrees of freedom fewer than places.

The level is 1 - 0.05/12, about 99.583 %, which keeps the twelve together at 95 % (Bonferroni).

**Margins.** For the two differences the margin is half the median distance between neighbouring map places:
0.90 m (UJI library), 1.80 m (Minho), 0.60 m (DLULIB) and 1.45 m (UJIIndoorLoc). Anything smaller cannot be
told apart at the resolution of the map. This is my judgement, not a published value, and I set it before any
result. For the false alarms the limit is 0.10, twice the q of the check.

**A difference** gets the first of these that applies:

1. practically the same: the whole interval lies strictly between minus and plus the margin;
2. the first method is more accurate: the upper end is below 0 and the estimate is at most minus the margin;
3. the second method is more accurate: the lower end is above 0 and the estimate is at least the margin;
4. uncertain.

Verdicts 2 and 3 mean that the difference is not 0 and that its estimate exceeds the margin. They do not mean
that the difference is certainly larger than the margin, and I will not write them that way.

**The false alarms** are

1. under control: the upper end is at most 0.10;
2. not under control: the lower end is above 0.10;
3. uncertain otherwise.

## 8 Stopping, and what counts as done

- If the expected half-width of a difference had exceeded the margin of its set, or that of the false alarms
  0.05, the quantity would only have been described, while the others would still have been judged at 99.583 %.
  With that in two sets for the same quantity, I would have had to decide whether to go on at all. None did, so
  all twelve get a verdict.
- The main analysis runs once. Nothing is changed and run again after its results are known, and results that
  look bad are kept and reported like the others.
- It has seven days from the freeze, until 2026-12-29 21:10. What is not finished by then is reported as not
  finished, and nothing is picked out to be run later. The second plan has no deadline of its own.
- The order is fixed: first the three methods without tampering and under the main tampering, then everything
  described only, the masks last. If my estimate before the freeze had come out above 96 hours, the masks and
  then the fixed-threshold variant would have been dropped. It was 17 to 23 hours with four processes, so
  nothing was.
- At most eight threads, no GPU.

The round counts as successful if all three hold:

1. each of the three quantities gets a definite verdict, meaning anything but "uncertain", on at least three
   of the four sets. The direction does not matter;
2. the error of every method on every set in every setting is reported. The same plan runs the masks in 12
   settings only (section 9), so I read this as every method in the settings it runs in;
3. the whole analysis can be run again from the public data with one command and gives the same numbers.

The most I can conclude is how these methods compare on these four sets under these five simulated kinds of
tampering, and whether the check keeps its false alarms down there.

## 9 Described only

With 95 % percentile intervals, except for counts, times and the spread between the draws, and no verdict:

- all methods of section 5 in all 36 settings and without tampering: mean error, its rise, median and 90 %
  quantile, floor hit rate, share of scans taken as tampered, how the estimated M compares with the number of
  forged APs still heard, and how much the five draws differ. The masks run without tampering and in 12
  settings only: +20 dB with each M, and M = 3 with every other shift and kind;
- whether training on shifted copies helps only against shifts or against the other kinds too;
- how well the per-AP check finds the forged APs: precision, recall and F1. Silenced APs leave nothing to
  test, so its recall is 0 there, and the table will say why;
- the false alarms by quarters of the number of APs heard, and split by whether a scan hears an AP that is
  mostly judged by the -110 dBm model (at least half of the first posterior on places that heard it fewer than
  twice), with the share of such APs among the rejected ones;
- the false alarms on the mock test, each half against the other's reference values and split in the same two
  ways (in the UJI library weighted 0.369 and 0.631). The real test minus this is roughly what time and phones
  add. The half-width held back in section 6 is reported with it;
- the three methods by Minho survey, by UJIIndoorLoc building and by test file of the UJI library, and on the
  two Minho surveys from before the map, without tampering and under the main tampering;
- sensitivity: σ halved, σ doubled, -100 instead of -110 dBm for rarely heard APs, and UJIIndoorLoc without
  readings from -20 dBm up in map and test. Only the three methods, untampered and under the main tampering.
  The threshold of MULD and the reference values are worked out again, σ and the settings of LightGBM are not.
  The first three reuse the predictions of the learned method, the last trains it again. I report both
  intervals of section 7 at the same level and what its rules would say, as a description;
- time per scan on 200 scans per set, one process with two threads.

There is no bootstrap over spatial blocks. A block size would need the distance over which errors are related,
which I have not measured, and the 49 places of Minho would leave too few blocks for these levels.

## 10 Second plan: false alarms without tampering

Nobody tampers, but the phone is one the map does not know, or the map is months old. How many scans are taken
as tampered with, and what does acting on it cost? The false alarms of section 1 mix phone, time and place;
this plan takes them apart as far as the data allow. It describes and gives no verdicts, it runs once after the
predictions of the main plan, and it changes nothing there. A false alarm here includes APs that were really
replaced or moved, since the data do not record that.

Three detectors, with everything not mentioned as in the main plan: the per-AP check, M-IDM with MULD, and
SFKNN.

**Time: UJI library, months 1 to 25.** The map, σ, threshold and reference values are those of month 1 (phone:
Galaxy S3). The tests are the files of months 2 to 25, 3,120 scans of the S3 at 212 places each month, and
3,120 more from a Galaxy A5 in month 25. The reader stops if a count is different. Month 1 comes from the main
run. All months are reported, against the days since the last day of the map.

- Two years: S3 in month 25 minus S3 in month 1.
- Another phone: A5 in month 25 minus S3 in month 25. There is only one round of each, so next to its
  difference in the share of scans flagged without tampering stand the 24 differences of that share between
  consecutive months of the S3. If it lies between the smallest and the largest of them, ends included, I write
  that it cannot be told whether it is the phone or just another round.

A difference uses the places that both sides still have scans at: first the mean per place, then over the
places, with the weights 0.369 and 0.631 for map places and new ones. This uses up the library files that the
main plan kept back.

**Phone: TUJI1, leaving out one of five.** Five phones scanned the same points, 1,351 for training and 431
others for testing. Five maps are built, each from four phones, and the test scans of all five phones are
located on each. Whether the phones were carried on the same walk is not recorded, so a difference between
phones includes one between walks.

| Phone left out | A12 | POCO | S20 | S7 | tabS7 |
|---|---|---|---|---|---|
| Scans in the map | 5,375 | 5,439 | 5,344 | 5,416 | 5,434 |
| Test scans of this phone | 458 | 420 | 420 | 420 | 420 |
| Their places | 431 | 420 | 420 | 420 | 420 |

- Nine test scans of the tabS7 have exactly the readings of one of its training scans at another point. They
  are taken out, which leaves the 420.
- The points are 0.42 m apart with about four scans each, too few for a Gaussian. Scans are therefore merged
  into squares of 1.2 m, counted from the smallest coordinates and the same for all five maps. A square sits at
  the mean of its training points. SFKNN uses the points themselves. I chose 1.2 m, the spacing of DLULIB,
  after trying on synthetic data whether merging dulls the detectors, and before any of the three had run on
  TUJI1.
- σ, threshold and reference values are worked out for each map as in section 6, treating TUJI1 like
  UJIIndoorLoc: 450 points held out as mock test, folds that hold out points, s = 0.
- A scan takes part if it hears at least 5 APs that all five maps have. Tampering picks from these APs, once
  per scan and seed, the same for all five maps.
- With D the value of a phone on the map without it, R and C the means of the other four values in its row and
  its column of the 5 × 5 table, and G the mean of the 20 values off the diagonal, the share due to that phone
  is D - G - (4/3)(R + C - 2G). This assumes that the effect of the scanning phone and that of the missing
  phone add up. The mean over the five phones does not depend on it.

**On the side: UJIIndoorLoc by phone.** The scans of the main run in two groups: the two phone numbers that the
map has (369 and 28 scans) and the nine others (714). Places differ as well, so this supports nothing by
itself. Section 12 says what a phone number of this set stands for.

**What is reported.** Scans need at least 5 APs, as always.

| Quantity | Per-AP check | M-IDM with MULD | SFKNN |
|---|---|---|---|
| flagged without tampering | at least one AP rejected | M above 0 | scan rejected |
| flagged under the main tampering, mean of five draws | the same | the same | not applicable; instead under "ghost" with M = 3 |
| cost in metres without tampering: error minus that of the Bayesian product | yes | yes | none, a rejected scan has no position |

- The three detectors are built for different rates (5 %, 10 %, none), so they are not ranked against each
  other. What counts is each one with the change against itself without it.
- The first two rows always stand side by side. A detector that never flags anything has no false alarms
  either. The second row includes false alarms and is not a hit rate.
- SFKNN looks at which APs are heard and not at how strong they are, so 20 dB do nothing to it.
- Next to the first row: the quartiles of the APs heard per scan, and the share of APs flagged (for MULD, the
  sum of the estimated M over the APs heard). For the library also four groups by the quartiles of month 1, and
  both differences above weighted to the mix of month 1.
- The cost is given over all scans and over the falsely flagged ones, the latter only from 10 places up. The
  differences use all scans.
- Also reported: for every month and phone, how many scans are left out and what share of the readings belongs
  to APs unknown to the map; for every TUJI1 map, the σ chosen, the scans per square, and the share of squares
  that heard an AP fewer than twice.
- Tables: one row per month, both differences, the 5 × 5 tables with the share of each phone, their mean,
  smallest and largest, and the two groups of UJIIndoorLoc. One figure shows the first two rows against the
  days.

Intervals are 95 % percentile bootstraps over the test places, 100,000 draws, seed 20261205. Both sides of a
difference and all 25 cells of TUJI1 get the same places. In the library map places and new ones are drawn
separately. A count of 0 gives the interval [0, 0], which does not mean that the rate is 0, so counts are
always shown. The intervals do not cover another round of measurements or other phones.

## 11 What I had seen before

The test scans are not unseen, and the reader should know how far:

- Before the plan I had read all files of all sets for an inventory, the test parts and the files kept back
  included. I kept rows, places, phones, dates, how many scans heard nothing, and whether a test scan repeats a
  training scan (one in DLULIB does, at another place; it stays in). Statistics of the readings were computed
  for the training parts only.
- In another project, [radiomap-drift](https://github.com/recklight/radiomap-drift), I have run and scored
  ordinary positioning (nearest neighbours and small neural networks) without tampering on test scans of all
  five sets: every test scan of TUJI1 and DLULIB, practically all of UJIIndoorLoc, scans of the six Minho
  surveys tested here and of the three later ones, and in the UJI library two of the five test files of month 1
  and three of the five of months 2 to 25. TUJI1 was the main data there for a change of phone, the library for
  the passing of time. What is new here are the probabilistic methods, the tampering and the detectors.
- On the mock test of section 6 I had seen the untampered errors: 1.94, 0.57, 3.14 and 9.03 m for the learned
  method (UJI library, Minho, DLULIB, UJIIndoorLoc) against 2.76, 0.02, 3.06 and 9.45 m for the Bayesian
  product. That hints at the first difference without tampering, not at the one under it.
- On an older set of measurements that I do not publish, MULD took 28.3 % of the untampered scans as
  tampered. That is one reason why I wanted a calibrated per-AP check. No setting for the public sets was chosen
  on it.
- On synthetic scans from a sparse building the per-AP check rejected something in 8.5 % of the untampered
  scans (one seed), although its p-values were calibrated overall. So I expect that the 5 % may not hold.
- For the second plan I already knew that the A12 of TUJI1 misses more APs than the other phones (96.8 % of the
  cells of its training scans are "not heard", 89.2 to 93.2 % for the others), and that levels differ between
  the phones by only -4.3 to +3.7 dB at -70 dBm. For the library I knew that in month 25 a kNN on the training
  scans of the S3 located the S3 with 2.70 m and the A5 with 2.51 m, and that positioning gets worse as the map
  ages. How often the detectors would flag anything there I did not know before the freeze. Section 12 has what
  I have seen since.

## 12 Since the freeze

No plan, setting or program has been changed since 2026-12-22, 21:10.

**The main run stopped four times.** It is cut into 1,122 chunks and goes on from the finished ones.

| Stopped on 2026-12-23 | Chunks done | Why | Went on |
|---|--:|---|---|
| 01:02 | 200 | another program had used up the memory, and my watchdog stopped the run | 01:21, two processes |
| 02:59 | 411 | Windows restarted for an update | 08:20, two processes |
| 08:57 | 488 | by hand, to try four processes | 08:57, four processes |
| 09:58 | 577 | by hand, four were only about 1.1 times as fast | 09:58, two processes |

It had started on 22 December at 21:16 and finished on 23 December at 19:47. A chunk that was being computed
when the run stopped was started afresh, and no finished chunk was computed twice. What a chunk contains does
not depend on the order or on the number of processes, because every draw has its own seed.

**Distances in UJIIndoorLoc come out too long.** Its coordinates are Web Mercator, which stretches horizontal
distances at that latitude by 1.305. In radiomap-drift I have converted them since 1 December. This plan does
not convert them, and I noticed that only after the freeze, on 22 and 23 December. I left the analysis as it
is. Horizontal errors on that set, its 2.90 m between places and its margin of 1.45 m are in stretched metres;
the margin is about 1.11 m on the ground. The 3 m per floor are not stretched.

**The phone numbers of UJIIndoorLoc are not single phones.** On 22 December, after the freeze, I learned that a
number stands for a model with one Android version. Five of the nine numbers that the map lacks (2, 9, 12, 15
and 20; 448 of the 714 scans) are models that the map has under another version. The grouping of the second
plan stays as it is.

**The time per scan** was measured on 26 December, on 200 test scans per set. Apart from it nothing has been
worked out from the test scans in this project but the predictions. In radiomap-drift I ran ordinary
positioning again after the freeze, partly on the same test scans, without tampering or detectors.

**Another detector, on training scans only.** On 26 December, after the freeze and before any score, I tried a
detector that is in neither plan. It compares the readings of a short walk with the map. Set to catch 90 % of
the simulated tampering, it also flagged 71 % of the untampered walks in TUJI1 and 63 % in DLULIB, where map
and scans came from different phones. So I expect a change of phone to cost false alarms in the second plan
too. None of its three detectors was run, no test scan was opened, and neither plan was changed.

**The plan is public.** The frozen text says that it stays on my computer. I decided afterwards to publish it, in
this form, before computing any score. The second plan has not been run.

## 13 Weak points

- Simulated tampering is not an attacker. Somebody who knows the defence can do worse than any of the five
  kinds.
- The verdicts on the two differences hold for one setting, +20 dB on three APs. It moves a reading far from
  the map, which favours methods that look for the AP that does not fit. "Copied" is harder and is only
  described.
- There is no direct comparison with a published per-AP detector, for the reasons in section 5.
- The check is calibrated on all numbers of APs together, and in the UJI library only on the two directions of
  the map. Both can push the false alarms up. It is also calibrated on a thinner map than the one it runs on; I
  do not correct for that and do not know which way it pushes them. That time and phones push them up is what
  the quantity is meant to show.
- The second round of the check has no calibration of its own. That does not touch the false alarms.
- That the false alarms' half-width stayed below 0.05 says a little about their share on the mock test. I needed
  the rule, so I accept it.
- For all four sets the mock test of the width check lacks the time and the phones that lie between map and
  test, while its map is thinner. The two pull in opposite directions, and I do not know which one wins.
- The width check may be too optimistic for the UJI library, whose real test has directions that the mock test
  lacks, and too strict for Minho, with 10 mock scans per place against about 119.
- The 16 places held out in the UJI library are farther from the rest of the map than the real new places are.
- Errors at neighbouring places are probably related, so intervals over single places may be too narrow.
- M-IDM treats APs as independent. Networks that seem to come from the same device are not: in the UJI library
  the readings of such pairs correlate with 0.89 in the median over repeated scans. That makes the
  probabilistic methods too sure of themselves.
- The probabilistic methods use only the APs a scan hears, so silenced APs are invisible to them.
- MULD gets a better threshold here than in the thesis. The way of the thesis is among the comparisons.
- A margin of fixed metres is small where errors are large.
- For the second plan: a square of TUJI1 mixes points and phones, which makes the detectors duller than enough
  scans at every point would. Without squares it is worse: on synthetic data the check found 88 and 94 % of the
  forged APs with them and 65 and 77 % without (two seeds). APs that vanished or are new are invisible to all
  three detectors. As APs vanish from the library, fewer scans hear five of them, and not at random. There are
  seven phones and two buildings.
- Four sets stand for their own buildings and phones and for nothing else.

These values have no source and are my judgement: the main tampering, all strengths but the range of -70 to -30
dBm, the limits and the five draws of section 3; the list for σ and the -110 dBm; the folds and the mixing for
the threshold of MULD; every value in the per-AP check, including q = 0.05; the ranges for the learned models,
the scaling of the features, the five copies and the 0.2; the choice of the learned method; the weights and the
reach in SFKNN; which APs the median distance looks at, and its k; the margins and the 0.10; the bootstrap
settings and the rule of the wider interval; the mock split, the width check and its limits; the masks; the
variant with a fixed threshold; the grouping of the false alarms; the -20 dBm of the sensitivity run; the seven
days and the 96 hours. In the second plan: that all months are used and reported, the squares, the five APs
heard by all five maps, the mock split of TUJI1, the formula for the share of a phone, the comparison with the
24 differences between months, the groups by APs heard, the 10 places, and the three reported quantities.

## 14 Sources

| What | From | What I read |
|---|---|---|
| IDM | S.-H. Fang, C.-C. Chuang, C. Wang, "Attack-Resistant Wireless Localization Using an Inclusive Disjunction Model", IEEE Trans. Commun. 60(5), 2012, [doi](https://doi.org/10.1109/TCOMM.2012.040212.100291) | abstract |
| M-IDM, MULD, MULR | Lai, "Estimating the Number of Attacks in Wireless Networks and its Applications", master's thesis, Dept. of Electrical Engineering, Yuan Ze University, Taiwan, 2012 | the equations; the rules as its author applied them |
| SFKNN, floor penalty, the range -70 to -30 dBm | J. Machaj et al., "Detection of Access Point Spoofing in the Wi-Fi Fingerprinting Based Positioning", Sensors 24(23):7624, 2024, [doi](https://doi.org/10.3390/s24237624) | in full |
| Median distance | T. Li et al., "Secure Indoor Positioning Against Signal Strength Attacks via Optimized Multi-Voting", IWQoS 2019, [doi](https://doi.org/10.1145/3326285.3329068) | the methods; not the paper it cites for the median |
| Shifts of the signal as an attack | Y. Chen et al., "The Robustness of Localization Algorithms to Signal Strength Attacks: A Comparative Study", DCOSS 2006, [doi](https://doi.org/10.1007/11776178_33); Y. Chen et al., "A Security and Robustness Performance Analysis of Localization Algorithms to Signal Strength Attacks", ACM Trans. Sensor Netw. 5(1), 2009, [doi](https://doi.org/10.1145/1464420.1464422) | abstracts |
| Comparing AP by AP with the map at the estimated position; random and constant readings as attacks | Shifat, Ela, Jahan, "Securing WiFi Fingerprint-Based Indoor Localization Systems from Malicious Access Points", IEEE ISCI 2025, [doi](https://doi.org/10.1109/ISCI65687.2025.11167252), [arXiv 2505.07724](https://arxiv.org/abs/2505.07724) | in full (arXiv) |
| Training with shifted copies | S. Tiku, S. Pasricha, "Overcoming Security Vulnerabilities in Deep Learning-Based Indoor Localization Frameworks on Mobile Devices", ACM TECS 18(6), 2019, [doi](https://doi.org/10.1145/3362036), and their patent US 11,751,057 B2 | abstract; claim 1 |
| Rejection rule of the check | Y. Benjamini, Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing", J. Royal Stat. Soc. B 57(1), 1995, [doi](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) | from memory |

Doing the check on a single scan, its calibration on held-out scans, and the threshold of MULD from folds are
mine.

The data are not in this repository. They belong to their authors, under these licences:

| Set | Paper | Record | Licence |
|---|---|---|---|
| UJI library, version 2.2 | G. M. Mendoza-Silva, P. Richter, J. Torres-Sospedra, E. S. Lohan, J. Huerta, "Long-Term WiFi Fingerprinting Dataset for Research on Robust Indoor Positioning", Data 3(1):3, 2018, [doi](https://doi.org/10.3390/data3010003) | [Zenodo 3748719](https://doi.org/10.5281/zenodo.3748719) | CC BY 4.0 for the data according to its Readme, MIT according to the record |
| Minho (UMinho DSI), version 1.1.0 | I. Silva, C. Pendão, A. Moreira, "Collection of a Continuous Long-Term Dataset for the Evaluation of Wi-Fi-Fingerprinting-Based Indoor Positioning Systems", Sensors 22(22):8585, 2022, [doi](https://doi.org/10.3390/s22228585) | [Zenodo 6928554](https://doi.org/10.5281/zenodo.6928554) | CC BY 4.0 for the data, MIT for its scripts |
| DLULIB | K. Nguyen-Huu et al., "DLULIB: a multi-floor WiFi Fingerprinting dataset for indoor positioning in Dalat University library", Data in Brief 69:113292, 2026, [doi](https://doi.org/10.1016/j.dib.2026.113292) | [Zenodo 19434712](https://doi.org/10.5281/zenodo.19434712) | CC BY 4.0 on its page; the registration of the DOI also lists Apache 2.0 |
| UJIIndoorLoc | J. Torres-Sospedra et al., "UJIIndoorLoc: A new multi-building and multi-floor database for WLAN fingerprint-based indoor localization problems", IPIN 2014 | [UCI 310](https://doi.org/10.24432/C5MS59) | CC BY 4.0 |
| TUJI1 | L. Klus et al., "TUJI1 Dataset: Multi-device dataset for indoor localization with high measurement density", Data in Brief 54:110356, 2024, [doi](https://doi.org/10.1016/j.dib.2024.110356) | [Zenodo 7641701](https://doi.org/10.5281/zenodo.7641701) | CC BY 4.0 |
