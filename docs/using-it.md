# Using the programs

## Your own scans

```bash
tampered-aps check examples/map.csv examples/scans.csv
```

```text
3 of 12 scans have suspicious APs.
On the map itself, 10 of 144 held-out scans were flagged (6.9%), though nobody tampered with them.
That is one map against itself. Expect more with another phone or months later.

 scan    x     y  aps suspicious
    9 8.66 15.61   13  ap12 ap14
   10 8.83 14.55   14  ap07 ap08
   12 4.18  8.47   14  ap07 ap12
```

[examples/make_floor.py](../examples/make_floor.py) makes these two files. Scans 9 to 12 had two APs raised by
25 dB, and scan 11 went unnoticed.

Your files need one row per scan and one column per AP with its level in dBm, empty if it was not heard. The map
also has `x` and `y` in metres. It needs several scans at every place, with the same x and y in each; one
averaged row per place does not work. `--floor` names a column with the floor, `--unheard` a number that stands
for not heard, and `--table` writes the answers for all scans to a file.

The check tunes itself on a third of the map's places. If your scans are taken exactly where the map was
measured, `--at-map-places` holds out scans instead of places. Suspicious means that an AP does not fit the
map there; an AP that was moved or replaced does not fit either. APs that are missing are not noticed.
No suspicious AP does not mean that nobody tampered. Where many APs are heard only now and then, even 30 dB
can go unnoticed.

In Python, [examples/one_scan.py](../examples/one_scan.py) locates one tampered scan in three ways.

## Running it again

```bash
tampered-aps reproduce --processes 2
```

This gets the data, finds the settings of the four maps again, stores the answers in `runs/`, writes the tables
to `rescored/` and prints how they differ from mine. A stopped run goes on where it was. One by one, the steps
start from my settings in `outcomes/calibration/` and spare the time for finding them:

```bash
tampered-aps download
tampered-aps run tampering --processes 2
tampered-aps score tampering
tampered-aps run untouched               # needs the answers of the first
tampered-aps score untouched
```

`tampered-aps calibrate` finds the settings again on its own, and `tampered-aps seconds` measures the time
per scan. LightGBM needs OpenMP: `libgomp1` on Debian and Ubuntu, `brew install libomp` on macOS.
`pip install -e ".[dev]"` and `pytest` run the tests, which need no data.

I have times only from my own runs with the frozen programs ([since-the-plan.md](since-the-plan.md)), with two
threads per process:

| Step | Time, added up over the processes | Memory of a process | Disk |
|---|--:|--:|--:|
| settings of the four maps | 81 minutes | 1.9 GB | |
| predictions of the main study | 35.6 hours, with two processes most of the time | 1.9 GB | 2.4 GB |
| its scores | 53 minutes | 0.7 GB | |
| predictions of the second study | 17 minutes | 0.5 GB | 0.1 GB |
| its scores | 5 minutes | 0.4 GB | |
