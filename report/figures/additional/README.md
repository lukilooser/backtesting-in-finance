# Additional figures

Figures of the studies that the report does not show. All are at the final rule (one-sided 90% lower
bounds, or the two-sided 80% interval whose lower end it is); figures that vary the level do so on purpose.
Most use the code's level names: L1.5 is the report's Level 2, L2 its Level 3.

The scripts still write these figures next to the report's (`report/figures/` or `report/figures/final/`);
the copies here are the committed versions.

| Figures | Script | What they show |
|---|---|---|
| `coverage_level1`, `bootstrap_level1`, `level1_by_n` | `coverage.py`, `report_figures.py` | Level 1: coverage by method and preview length; block length of the bootstrap |
| `bootstrap_level2` | `coverage_level2.py` | Level 3: block length of the bootstrap |
| `methods_ladder`, `methods_tradeoff`, `methods_decisions`, `tradeoff` | `compare_methods.py`, `report_figures.py` | every method across the levels: coverage against width, buy rates |
| `one_sided_calibration` | `coverage_one_sided.py` | calibration of the one-sided bounds at 80, 90 and 95% |
| `boundary_*` | `boundary_figures.py` | where each method breaks: dependence, level, preview length, redundancy of Z, stress, window |
| `coverage_outside`, `part4_level1` | `coverage_outside.py`, `report_figures.py` | outside data at Level 1 |
| `level2_outside`, `level2_impute`, `level2_impute_realistic` | the scripts of the same name | the three panels of Fig. 4, one by one |
| `sensitivity_synthetic_signal_scale0.15` | `sensitivity.py` | influential dates, on a simulated panel |
| `synthetic_tour` | `tour_synthetic.py` | a tour of the simulated stock panel |
| `real_overlap`, `real_previews`, `real_splits`, `real_states` | `real_figures.py` | final run: how well B predicts each Z feature, shorter previews, feature splits, market states and halves |
| `real_variants` | `real_variants_figures.py` | the six pipeline variants |
| `real_book10*` | `real_book10_figures.py` | the top/bottom 10% book |
| `real_momentum` | `real_momentum_figures.py` | sign of the model's momentum bet |
| `real_signals_periods`, `real_vs_noise`, `real_costs`, `real_by_year`, `real_scale`, `real_momentum_gain` | `real_meeting_figures.py` | checks after the final run: classic signals before 2000 and after 2005, each book against the noise book, costs, $Y_t$ by year, feature scale and penalty grid, richer models against momentum alone |
