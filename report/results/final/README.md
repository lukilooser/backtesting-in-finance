# Results of the single final run on real data

These files come from the one run of `scripts/final_run.py --real` (Part 0 point 18), made on
2 December 2026 from commit `186cf81` of `main`, with no uncommitted changes in `scripts/`
(recorded in `run.json`). They are copied unchanged from `data/results/final/`. Nothing here may be
rerun: any later computation on the real data is a robustness check, not the final result.

Rule (Part 0, as amended on 30 November): "Z has value" only if the one-sided 90% EWC lower bound
(nu = 8) is above 0.

| File | Content |
|---|---|
| `conclusion.txt` | conclusion of the Part 0 reading grid |
| `intervals.csv` | main (EWC) and robustness one-sided 90% lower bounds |
| `dependence.csv` | point 19: dependence of Y_t (Omega / gamma_0) |
| `overlap.csv` | point 20: multiple correlation of each Z feature with the B features |
| `preview_lengths.csv` | point 21: shorter previews, same end date |
| `power.csv` | point 22: smallest improvement detected with probability 80% |
| `states.csv` | value of Z in calm and volatile months, earlier and later halves |
| `sensitivity_summary.csv` | influential dates: block deletion, jackknife, trimmed mean |
| `outside.csv` | Part 4 secondary analysis (point 16): PPI++ with Z imputed from B |
| `run.json` | settings, commit, kept and dropped features, and every reading above |
| `y_series.csv` | Y_t month by month, with Q0, Q1, the chosen ridge penalties and the turnovers |
| `outside_predictor.csv` | Part 4: Y_t (empty before the preview) and the predictors f_t from 1968 |
| `sensitivity.csv` | influential dates: the estimate and bounds without each 12-month block |
| `extreme_dates.csv` | the five months that move the mean of Y_t the most |
| `sensitivity.pdf` | figure of the block deletion |

The monthly series were added at the group's request. They are portfolio-level results derived from
the licensed WRDS/CRSP data; the stock-level panel and the raw files stay in `data/`, which is never
committed.

**Display bug in `conclusion.txt` and `run.json` (fixed in the code on 14 December 2026).** The text
"largest plausible value inf" comes from `decision.read_grid`, which printed the upper end of the main
interval; with one-sided bounds that end is +inf. The decision ("no evidence of value") is unaffected. The
code now prints the upper bound at the same level, the upper end of the two-sided 80% EWC interval: 0.00032
(+3.2 bp per month) for this run. The committed files are left as written by the single real run; the same
display bug appears in the `conclusion.txt` of the exploratory splits and variants.
