# Exploratory feature splits on real data

Four other choices of baseline (B) and additional (Z) features, suggested by the tutors after the final
run, fixed and committed before running (commit `df5bfb3`, notes section "Exploratory feature splits").
They were run once with `scripts/feature_splits.py --real` on 2 December 2026, from that commit with no
uncommitted changes (recorded in `run.json`), and copied here unchanged from `data/results/feature_splits/`.

These results are exploratory. They never replace the pre-registered conclusion of the final run
(`report/results/final/`). A split "shows value" only if Holm's step-down procedure on the one-sided EWC
p-values rejects at family level 10%.

| Split | B | Z |
|---|---|---|
| `analyst` | every Price predictor | Analyst only |
| `event` | every Price predictor | Event only |
| `small_b` | 8 classic signals (Size, Mom12m, STreversal, LRreversal, IdioVol3F, Beta, MaxRet, High52) | Analyst only |
| `small_b_all` | the same 8 signals | Analyst and Event |

`splits.csv` has one row per split: features kept, mean of Y_t, one-sided 90% EWC and self-normalised
bounds, the Bonferroni (97.5%) EWC bound, the p-value, Holm's verdict, the dependence ratio, the Part 4
bound, the two books and the share of months at the largest ridge penalty. Each folder holds the full
output of the final-run pipeline for that split (same files as `report/results/final/`).

Result: no split shows value; no one-sided 90% EWC bound is above 0.
