"""One scan with three raised APs, located by the plain Bayesian product, by M-IDM and by the
check.

Run make_floor.py first if map.csv is not there.

    python examples/one_scan.py
"""

from pathlib import Path

import numpy as np

from tampered_aps.calibration import MapScans, calibrate, pooled
from tampered_aps.locators.gaussian import SubsetSums
from tampered_aps.locators.per_ap import PerApCheck
from tampered_aps.own_files import AT_NEW_PLACES, Columns, as_scans, read
from tampered_aps.tampering import Setting, tamper

columns = Columns()
scans = as_scans(*read(Path(__file__).with_name("map.csv"), columns, is_map=True), columns)
at_12_8 = np.flatnonzero((scans.xy == [12, 8]).all(axis=1))
scan, rest = scans.dbm[at_12_8[0]], np.delete(np.arange(len(scans)), at_12_8)

whole = MapScans.of(scans.pick(rest))  # the map without this place
found = calibrate(whole, AT_NEW_PLACES)
model = whole.gaussians(found.least_sd)
hit = tamper(scan[None], Setting("shift", 3, 20.0), seed=1, known=whole.known)
scan = hit.dbm[0]
print("20 dB added to", " ".join(np.array(scans.aps)[hit.touched[0]]))

sums = SubsetSums(model.log_density(scan)[1])
m = sums.estimate(found.enough)
answer = PerApCheck()(model, scan, pooled(found.halves, AT_NEW_PLACES))
suspicious = " ".join(scans.aps[i] for i in answer.aps[answer.rejected])
for name, xy, note in (
    ("Bayesian product", model.answer(sums.posterior(0))[1], ""),
    ("M-IDM", model.answer(sums.posterior(m))[1], f"takes {m} APs as tampered with"),
    ("per-AP check", answer.xy, f"rejects {suspicious}"),
):
    print(f"{name:16}  {np.hypot(*(xy - [12, 8])):4.1f} m off  {note}")
