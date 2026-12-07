# Sign of the momentum bet chosen by the rolling model

Diagnostic of the sanity checks (notes, Section "Sanity checks of the data and of the model", paragraph
"Does the model bet on momentum in the wrong direction?"). Run once with `scripts/momentum_sign.py --real`
on 7 December 2026 from commit `e773fa2` (no uncommitted changes, recorded in `run.json`; 71 seconds) and
copied here unchanged from `data/results/momentum_sign/`. It checks the pipeline; it makes no new claim
about the value of Z.

- `months.csv`: one row per trading month 1968-2019: slope and penalty of the ridge with Mom12m as its
  only feature, gross and net returns and turnover of the fixed momentum book (always long past winners),
  of the model's book and of the B book (42 Price features), and the rank correlation of the B prediction
  with Mom12m.
- `summary.csv`: the same by period (1968-1999, 2000-2004, 2005-2019 with and without 2009, 2007, 2009,
  2016).
- `run.json`: settings, features, commit and the reference check (the net books reproduce `one_feature`
  and `price_b` of `report/results/sanity/ladder_books.csv` to 1e-16).

Result: before 2000 the model almost always bets with momentum. After 2005 it bets against momentum in
47% of the months, and at the wrong times (momentum earned +0.41% per month when the model was short it
and lost 0.46% when it was long it), which costs about 0.38% per month. The fixed momentum book loses less
than the noise book.
