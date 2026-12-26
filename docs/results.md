# Results in detail

The verdicts are in the [README](../README.md#results). The plan gives none to anything on this page; the ones
with a changed setting are a description. Where no interval is given here, the tables in `outcomes/` have one at
95 %. Three methods means the subset method, the check and the learned method.

## Nearest neighbours in all 36 kinds and strengths

`every_setting.csv` has all of them. Nearest neighbours without a defence (`knn_clean`) had a smaller mean error
than all three methods in 10 of the 36 in the UJI library, in none in Minho, in 5 in DLULIB and in 12 in
UJIIndoorLoc, sometimes by a few centimetres only. In Minho the check had the smallest error of the three in all
36.

## With and without dropping APs

The check drops the APs it names and locates the scan with the rest, by the Bayesian product. That product with
all APs kept (`product` in the tables) shows what the dropping does. Errors in metres under the main tampering:

| Data set | All APs kept | Named APs dropped |
|---|--:|--:|
| UJI library | 3.08 | 3.05 |
| Minho | 1.88 | 0.81 |
| DLULIB | 6.56 | 7.00 |
| UJIIndoorLoc | 9.31 | 10.00 |

In UJIIndoorLoc the product with all APs even had a smaller error than all three methods. The tables have no
interval for these differences.

## Verdicts with one setting changed

Section 9 of the plan names the changes: half and twice the smallest standard deviation (SD) that the model
allows, -100 instead of -110 dBm where a place heard an AP less than twice, and UJIIndoorLoc without the
readings from -20 dBm up. The three quantities with each of them make 39 verdicts. Nine differ from the planned
one:

| Data set | Change | Quantity | As planned | With the change |
|---|---|---|---|---|
| Minho | smallest SD halved | subset minus learned | +1.08, uncertain | +2.39, learned more accurate |
| Minho | smallest SD doubled | check minus subset | -4.34, check more accurate | -1.48, uncertain |
| DLULIB | smallest SD doubled | subset minus learned | -0.20, practically the same | -0.66, subset more accurate |
| DLULIB | -100 instead of -110 dBm | check minus subset | +0.76, subset more accurate | +0.56, uncertain |
| UJIIndoorLoc | smallest SD halved | subset minus learned | -2.43, subset more accurate | -0.96, uncertain |
| UJIIndoorLoc | smallest SD halved | false alarms | 6.5 %, under control | 8.3 %, uncertain |
| UJIIndoorLoc | smallest SD doubled | check minus subset | +0.62, practically the same | +1.31, uncertain |
| UJIIndoorLoc | -100 instead of -110 dBm | check minus subset | +0.62, practically the same | +1.76, subset more accurate |
| UJIIndoorLoc | without readings from -20 dBm up | false alarms | 6.5 %, under control | 10.0 %, uncertain |

## Minho

The test scans are three weeks to six months younger than the map. The check flagged 69 % of the untampered ones
after three weeks and 60 to 81 % in the five surveys after that. On held-out scans of the map's own survey it
was 5.7 %, and on the two surveys from before the map 84 %.

Most of the 4.3 m between the check and the subset method under the main tampering is there without tampering
(3.6 m).

## The UJI library over 25 months

The false alarms of the subset method fell by 12.8 points [10.0, 15.8] from the first month to the last, and the
later scans hear fewer of the map's APs. With the first month's mix of scans that hear few and many APs they
would have risen by 21.2 points [16.5, 26.2]. That rests on few scans: 17.2 of the 21.2 points come from the two
groups that hear the most APs, and only 81 of the 3,112 scans of the last month are in them.

In the last month there are also scans of another phone, a Galaxy A5. Of these the check flagged 1.4 points more
than of those of the usual phone, a Galaxy S3, and 8.0 points more under tampering. The 1.4 are within the
differences from one month to the next, so it may be just another round.

## One phone missing from the map

TUJI1, in points of the share of flagged scans. The plan works out the share due to a phone from a 5 x 5 table
of phones and maps, and assumes that the effects of the phone and of the map add up (section 10).

| Phone | Check | Check, tampered | Subset | Subset, tampered | SFKNN | SFKNN, 3 APs not heard |
|---|--:|--:|--:|--:|--:|--:|
| A12 | +0.9 | +5.8 | +2.6 | +5.3 | 0.0 | +1.6 |
| POCO | +0.8 | +3.1 | -2.0 | -2.4 | +0.3 | -0.5 |
| S20 | +12.8 | +12.0 | +45.1 | +25.3 | +0.8 | +3.3 |
| S7 | -0.3 | +0.6 | -0.5 | -1.7 | 0.0 | -0.6 |
| tabS7 | +19.8 | -16.5 | +1.1 | +1.4 | +0.8 | +0.1 |
| mean | +6.8 | +1.0 | +9.3 | +5.6 | +0.4 | +0.8 |

The -16.5 of the tabS7 does not mean that its tampered scans were flagged less often without it in the map. The
check flagged 98.8 % of them there, and 88.2 to 95.5 % on the four maps that have it. Added up, the effects
would come to 115 %, so they do not add up there.
