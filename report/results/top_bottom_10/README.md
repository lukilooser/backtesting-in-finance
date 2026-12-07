# Equal-weighted top/bottom 10% book

Exploratory variant (notes, Section "Exploratory pipeline variants", paragraph "Equal-weighted top/bottom
10% book"). Run once with `scripts/top_bottom_10.py --real` on 7 December 2026 from commit `583be4e` (no
uncommitted changes, recorded in `run.json`; 10 minutes) and copied here unchanged from
`data/results/top_bottom_10/`. The book was picked after an outside analysis had tried 18 constructions,
so it is exploratory twice over and never replaces the pre-registered conclusion of the final run.

- `variants.csv`: the 10% book through the whole final-run pipeline (evaluation 2005-2019): mean of Y_t,
  one-sided 90% EWC bound, Bonferroni bound over the 18 tries, p-value, book returns, Sharpe ratios,
  turnover.
- `top_bottom_10/`: every output of the final-run pipeline under this variant.
- `long_history.csv`: monthly q0, q1, Y_t and turnovers of the rank book and of the 10% book, formation
  months 1963-2019 (trading from 1968), with the final run's feature lists.
- `by_period.csv`: the same summaries by period (1968-1999, 1990-2004, 2005-2019, 1990-2019) for both books.
- `run.json`: settings, commit and the reference checks (the rank book reproduces the sanity ladder and
  the 10% book over 2005-2019 reproduces the variant, both to 1e-16).

Result: over 2005-2019 the 10% book gives a mean gain of +9.4 bp per month for Z, but the one-sided 90% EWC
bound is -5.2 bp (p = 0.20; Bonferroni bound -25.1 bp): no evidence of value. Both 10% books lose more
money than the rank books (-0.77% and -0.68% per month). Over 1968-1999 the gain is +18.3 bp (bound +8.9 bp,
p = 0.014), not significant after the correction for 18 tries (-4.0 bp).
