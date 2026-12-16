# Results of the simulation studies

The simulation scripts write their results to `data/results/`, which is not committed (the folder also
holds the licensed real data). The small result tables behind the report are copied here so that the
numbers can be checked without running the studies. To redraw a figure from them, copy the files back into
`data/results/` and run the figure script (see the table in the main README).

All files are at the final rule: one-sided 90% lower bounds.

| File | Study (script) | In the report |
|---|---|---|
| `level2_outside.csv`, `.json`, `level2_outside_oracle.csv` | outside data on simulated panels, market summaries (`level2_outside.py`, 500 panels) | Fig. 4, left |
| `level2_impute.csv`, `.json`, `level2_impute_oracle.csv` | outside data, Z imputed from B (`level2_impute.py`, 200 panels) | Fig. 4, middle |
| `level2_impute_realistic.csv`, `.json`, `level2_impute_realistic_oracle.csv` | the same at the size of the real data (`level2_impute_realistic.py`, 50 panels) | Fig. 4, right; Section III |

Not here: the stored series of `scripts/stock.py` (`data/results/stock/`, about 230 MB) and the simulated
timelines (`*.npz`, 3 to 17 MB each), which are too large; `stock.py build` and the study scripts recreate
them.
