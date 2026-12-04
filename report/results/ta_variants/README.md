# Exploratory pipeline variants on real data

Six changes to the pipeline of the final run, five of them suggested by the tutors after the final run, fixed
and committed before running (commit `01eb4ac`, notes section "Exploratory pipeline variants"). They were
run once with `scripts/ta_variants.py --real` on 4 December 2026, from that commit with no uncommitted
changes (recorded in `run.json`; 63 minutes, including about 17 minutes of sleep of the computer), and
copied here unchanged from `data/results/ta_variants/`. Before the variants, the script checked that
`Settings()` reproduces the committed Y_t of the final run (largest gap 1e-16).

These results are exploratory. They never replace the pre-registered conclusion of the final run
(`report/results/final/`). A variant "shows value" only if Holm's step-down procedure on the one-sided EWC
p-values rejects at family level 10%.

| Variant | Change to the final run |
|---|---|
| `half_scale` | features ranked inside each month onto [-0.5, 0.5] instead of sqrt(12) times the centred rank |
| `raw_target` | the ridge learns the raw next-month return, not the return minus the month's mean |
| `top_bottom_20` | equal-weighted book: long the 20% best predictions, short the 20% worst |
| `exp_utility` | utility -exp(-5 q) instead of log(1 + q) |
| `wide_alphas` | ridge penalties up to 1e4 instead of 1e2 |
| `combined` | the five changes together |

`variants.csv` has one row per variant: mean of Y_t, one-sided 90% EWC and self-normalised bounds, the
Bonferroni (98.3%) EWC bound, the p-value, Holm's verdict, the dependence ratio, the Part 4 bound, the two
books (mean net return, annualised Sharpe ratio, turnover) and the share of months at the largest ridge
penalty. Means and bounds are in return units: under the exponential utility they are divided by eta = 5.
Each folder holds the full output of the final-run pipeline for that variant (same files as
`report/results/final/`; under `exp_utility` and `combined` those files are in utility units).

Result: no variant shows value; no one-sided 90% EWC bound is above 0.
