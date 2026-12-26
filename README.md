# tampered-aps

Wi-Fi positioning compares the signal levels in a scan with a map that was measured beforehand. If somebody
forges some of the access points (APs), makes them louder or switches them off, the position comes out wrong.
This project asks which kind of method is off by the least when that happens, and how often a detector cries
wolf when it does not:

- a likelihood summed over subsets of the APs, which estimates how many of them are forged;
- a test of every AP against the map, which drops the ones that do not fit;
- gradient-boosted trees trained on scans with randomly dropped APs.

They are compared on four public data sets, with simulated tampering.

## Status

The plan is here, the results are not. All predictions of the main comparison have been computed and stored,
but **no score has been computed yet**. I publish the plan first, so that anybody can check later whether I
kept to it.

- [docs/plan.md](docs/plan.md): the twelve quantities that get a verdict, the rules for each, the data, the
  tampering, every method with its settings, what is only described, and what happened since the plan was
  frozen on 22 December 2026
- [docs/frozen.sha256](docs/frozen.sha256): hashes of the frozen plans, programs and settings, and of the lists
  of the stored predictions and of their input files

`plan.md` does not change from the day it is published. Whatever differs from it will be in
`docs/since-the-plan.md`. The programs, the results and instructions for running everything again will follow.

## Data and licence

The data belong to their authors and are not in this repository; [section 14 of the
plan](docs/plan.md#14-sources) has the links and licences. What is mine is under the [MIT licence](LICENSE).

Fu-Kai Chuang, Independent Researcher, Taiwan
