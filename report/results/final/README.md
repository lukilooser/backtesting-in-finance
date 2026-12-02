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

Only aggregated statistics are kept here. The monthly series (`y_series.csv`, `outside_predictor.csv`),
the block-by-block deletion table, the extreme dates and the raw panel stay in `data/`, which is
licensed WRDS/CRSP material and never committed.
