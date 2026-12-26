# Since the plan

I published [plan.md](plan.md) on 26 December 2026 at 20:19 (UTC+8), and it has not changed since then. What
happened afterwards is here, the newest last.

## A label in the list of hashes

[frozen.sha256](frozen.sha256) has an entry "list of the 1,122 prediction files", and the first lines of the
plan call it the list of the stored predictions. It covers everything that the main run stored: 1,080 files
with predictions and 42 with fitted models and calibrations. The hash is right, the name says too little. I
noticed it a few minutes after publishing and left both files as they are.

## The scores

All of this ran on 26 December 2026 (UTC+8), each step once, with the programs whose hashes are in
[frozen.sha256](frozen.sha256) and with nothing missing. No setting was changed.

| Step | From | To |
|---|---|---|
| `plan.md` published, commit `7688757` | 20:19 | |
| scores of the main study | 20:34 | 21:27 |
| predictions of the second study | 21:43 | 22:00 |
| its scores | 22:00 | 22:04 |

So I knew the results of the main study when the second one ran. Its plan had been frozen with the first.

Before the scores, the programs only said whether the expected half-width of the false alarms was above 0.05
(section 6 of the plan). The values came out with the scores: 0.0172 in the UJI library, 0.0456 in Minho,
0.0129 in DLULIB and 0.0214 in UJIIndoorLoc. I added them to `outcomes/calibration/` only then.

## What counts as done

Section 8 of the plan names three conditions. Two of them hold; the third I have checked only in part.

1. Every quantity has a definite verdict on at least three of the four sets: subset minus learned on three,
   check minus subset on four, the false alarms on three. Uncertain are the first one in Minho and the last one
   in DLULIB.
2. The error of every method on every set in every setting it runs in is in
   `outcomes/tampering/every_setting.csv`.
3. One command runs the whole analysis again, `tampered-aps reproduce`. I have not run it from start to end, so
   I do not claim that it gives the same numbers. What I did compare is below.

The plan calls the round successful only if all three hold, so I do not call it successful.

## Another phone

In section 12 I expected a change of phone to cost false alarms in the second study too. With the check it did
for two of the five TUJI1 phones, tabS7 and S20, and hardly at all for the other three. With the subset method
it did for the S20 and a little for the A12 (2.6 points), with SFKNN hardly for any.

## How easy the main tampering is to notice

Section 3 of the plan calls a jump of 20 dB one of the easiest to notice. The results do not bear that out for
the check. With three APs it flagged more scans in every data set at +30 dB, with random levels and when APs
turned up that the scan had not heard: 42, 62 and 100 % in the UJI library, against 10.5 % at +20 dB.

## The programs in this repository

I wrote those programs for my own computer. For this repository I wrote them again, sorted by what they do.
The numbers have to stay the same. This is how I checked it:

- Tables. The scoring of this repository read the stored predictions, all 1,080 files of the main study and
  all 319 of the second, and made every table anew. These are the tables in `outcomes/`. The predictions have
  other names inside, so a small program translated them. Neither it nor the 2.4 GB of predictions are in this
  repository. All rows that the frozen programs had also written, 30,122 and 1,475, say the same; the largest
  relative difference of a number is 6e-15. For another 83 rows of `what_took_part.csv`, counts of scans and of
  APs that a map does not know, there was nothing to compare with, because the frozen programs did not write
  them down. The times in `seconds_per_scan.csv` are from the frozen programs.
- Predictions. Computing all of them a second time would take about 36 hours, added up over the processes, so
  I repeated a part that I had picked beforehand. For each of the four sets I fitted the models again, except
  for two networks (see below), and located every tenth scan, from the fourth on, with all methods: without
  tampering, under the main tampering, under one setting of every other kind with three APs, and with one AP
  at -20 dB and five at +30 dB, one draw each. The masks ran without tampering and under the five kinds, the
  changed models of section 9 without tampering and under the main one. That touches 96 of the 1,080 files.
  From the second study it was month 25 of the library and the TUJI1 map without the A12. It started from
  archives that I had downloaded again. Nothing differed.
- Settings. `tampered-aps calibrate` found the settings of all four maps again, from the same archives. They are
  the same, with all the errors they were chosen by and all reference values of the check.
- Made-up data. Both sets of programs went through both studies on made-up buildings, from the map to the
  tables, with every method and every kind of tampering. I compared 591 results of single methods, 156 files of
  predictions and 7,958 rows of tables from the main study, and 790 rows from the second. None differed.

In all of this a number counted as different from a relative 1e-9 on, and a floor, a count or a rejected AP if
it was not the same.

What I did not check:

- `tampered-aps reproduce` from start to end;
- the settings of the other four TUJI1 maps;
- the predictions that are not in that part, among them the draws with seeds 1 to 4 under the main tampering;
- the training of the networks for UJIIndoorLoc on copies (`nets_dropped`, `nets_shifted`). There the repeated
  predictions use the networks from the main run;
- other computers and other versions of the packages. Trees and networks can come out slightly different there,
  and so can nearest neighbours and SFKNN: where scans are equally far away, it depends on the processor which
  of them count. The per-AP check compares with many reference values that are the same but for the last digit,
  so it may judge a few scans differently.

My runs used Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2 and LightGBM 4.7.0 on Windows.
