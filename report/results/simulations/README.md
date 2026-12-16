# Results of the simulation studies

The simulation scripts write their results to `data/results/`, which is not committed (the folder also
holds the licensed real data). The small result tables behind the report are copied here so that the
numbers can be checked without running the studies. To redraw a figure from them, copy the files back into
`data/results/` and run the figure script (see the table in the main README).

All files are at the final rule: one-sided 90% lower bounds (`boundaries_level.csv` also varies the level, on
purpose). File names use the code's level names: L1.5 is the report's Level 2, L2 its Level 3.

| File | Study (script) | In the report |
|---|---|---|
| `coverage_level1.csv` | Level 1, $Y_t$ simulated directly: coverage, margin and power by design, preview length and method (`coverage.py`, 2,000 series per scenario) | Table VI; Fig. 2; Appendix B |
| `coverage_level1_5.csv`, `coverage_level1_5_designs.csv` | Level 2, a simple strategy with exact $\theta$ and $\Omega$ (`coverage_var.py`) | Fig. 2 |
| `coverage_level2.csv`, `level2_oracle.csv` | Level 3, the full pipeline on synthetic panels (`coverage_level2.py`, 500 panels, 300 for $s = 2$), and $\theta^*$ from long oracle runs (`level2.py`) | Table II; Fig. 1 ($\theta^* = 41$ bp); Fig. 2 |
| `methods_scorecard.csv` | every method across the levels (`compare_methods.py`) | Table II |
| `power_mde.csv`, `power_months.csv` | power of the decision rule: smallest gain detected 80% of the time, months needed (`power.py`) | Fig. 3; Section III; Appendix B |
| `coverage_outside.csv`, `coverage_outside_ewc.csv` | outside data at Level 1, PPI++ and Lynch-Wachter with HAC, SN and EWC variances (`coverage_outside.py`, `coverage_outside_ewc.py`) | Appendix B |
| `boundaries_level.csv` | false buys and power by confidence level (`boundaries.py`) | Section III, "Which confidence level" |
| `boundaries_dependence.csv` | coverage as the dependence of $Y_t$ grows (`boundaries.py`) | background, not shown |
| `level2_outside.csv`, `.json`, `level2_outside_oracle.csv` | outside data on simulated panels, market summaries (`level2_outside.py`, 500 panels) | Fig. 4, left |
| `level2_impute.csv`, `.json`, `level2_impute_oracle.csv` | outside data, Z imputed from B (`level2_impute.py`, 200 panels) | Fig. 4, middle |
| `level2_impute_realistic.csv`, `.json`, `level2_impute_realistic_oracle.csv` | the same at the size of the real data (`level2_impute_realistic.py`, 50 panels) | Fig. 4, right; Section III |

Not here: the stored series of `scripts/stock.py` (`data/results/stock/`, about 230 MB) and the simulated
timelines (`*.npz`, 3 to 17 MB each), which are too large; `stock.py build` and the study scripts recreate
them.
