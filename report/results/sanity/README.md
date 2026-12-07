# Sanity checks of the data and of the model

Diagnostics run after the final run, because every book of every split and variant lost money over 2005-2019
(notes section "Sanity checks of the data and of the model"). Run once with `scripts/sanity_checks.py --real`
on 7 December 2026 from commit `eafc548` (no uncommitted changes, recorded in `run.json`; 13 minutes) and
copied here unchanged from `data/results/sanity/`. They check the pipeline; they make no new claim about
the value of Z.

- `run.json`: settings, feature lists and the timing check (the outcome of month t equals the return of
  month t+1 on all 365,443 stock-months where both are observed).
- `single_features.csv`: rank-weighted books sorted on eight classic signals, without any model, by period.
- `ladder_books.csv`: monthly net return of every book of the ladder, formation months 1963-2019 (trading
  from 1968): one feature (Mom12m), eight classic signals, B (42 Price features), B and Z (the final run,
  twice), every predictor (189), least squares on B and on B and Z, a noise feature and noise plus the
  next-month return (leak test).
- `ladder.csv`: mean, t-statistic, annualised Sharpe ratio, turnover and share of months at the largest
  penalty of every book, by period (1968-1999, 2000-2004, 2005-2019, whole).

Result: no bug. The pipeline earns before 2000 (Sharpe ratio 1.4 to 1.9 from B on) and finds the leaked
oracle; after 2005 the signals no longer work on S&P 500 stocks, and the books, mostly momentum, are hit
by the 2007 and 2009 momentum crashes.
