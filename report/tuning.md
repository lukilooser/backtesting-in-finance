# Tuning: why does Z not help? Checks of the setup

Branch `tuning`. Exploratory diagnostics run **after** the official final run (2 Dec 2026, commit 186cf81).
They never replace its pre-registered conclusion ("no evidence that Z has value"). Their purpose is to tell
apart two explanations of the null:

1. **The setup is broken or cannot use information** (alignment of features and returns, signs, ranking,
   costs, ridge tuning), or
2. **the setup works, and the analyst and event features simply carry little usable information** for
   S&P 500 stocks in 2005-2019.

The experiments and what each should show are fixed here **before** they are run. Every result is reported,
whatever it shows. Settings are those of the final run (`config.Settings()`: preview 2000-2019, 60-month
rolling window, ridge with the penalty tuned on the last 12 months, rank long-short, 10 bp costs, log
utility, one-sided 90% EWC lower bound with 8 terms) unless stated.

Script: `scripts/tuning.py` (outputs in `data/results/tuning/`, not committed).

## Experiments

| | B (baseline) | Z (added) | Expected if the setup is correct |
|---|---|---|---|
| **E1 positive control** | `Size` only | one artificial feature: next month's excess return plus noise, rank correlation c with the return = 0.01, 0.02 or 0.05 | gain grows with c; EWC bound above 0 at least for c = 0.05 |
| **E2 known signals** | `Size` only | 7 classic price signals: `Mom12m`, `STreversal`, `LRreversal`, `IdioVol3F`, `Beta`, `MaxRet`, `High52` | plausible gain, **not guaranteed**: these signals are known to be weak in large caps after 2000 |
| **E3 negative control** | Price (as the final run) | 22 pure-noise features (as many as the real Z) | gain about 0 or slightly negative: the cost of useless data |
| **E4 information in each feature** | - | - | monthly rank correlation (IC) of every B and Z feature with next month's excess return, 2005-2019; mean IC and its t-statistic |

How to read them together:

- E1 fails: the setup is broken; fix it before anything else.
- E1 passes, E4 shows near-zero IC for Z: the data carry little information; the null is about Z.
- E1 passes, E4 shows clear IC for Z but no gain in the final run: the pipeline does not exploit Z
  (ridge, ranking, costs); this would be the case worth tuning.
- E3 gives the size of the "useless data costs a little" effect, to compare with the final run's -0.022%.

The E1 feature uses future returns on purpose: it is a test of the machinery, not a strategy.
Construction: in each month, the excess return is scaled to unit variance across stocks and
z = r + s e with e standard normal and s = sqrt(1/c^2 - 1), so corr(z, r) = c; stocks without a return get a
missing value (0 after rank-normalisation). E3 noise features are independent standard normal. Seed 0.

## Results (2026-12-05)

Per month, n = 180 evaluation months (2005-2019). Y in utility units (about percentage points of monthly
return / 100). "Bound" = one-sided 90% EWC lower bound.

| Experiment | B | Z | Mean Y_t | Bound | Bound > 0? | Book without Z | Book with Z |
|---|---|---|---|---|---|---|---|
| E1, c = 0.01 | Size | leak | +0.00164 | -0.00021 | no | -0.00273 | -0.00129 |
| E1, c = 0.02 | Size | leak | +0.00327 | +0.00062 | **yes** | -0.00273 | +0.00030 |
| E1, c = 0.05 | Size | leak | +0.00741 | +0.00424 | **yes** | -0.00273 | +0.00436 |
| E2 | Size | 7 classic signals | -0.00405 | -0.00785 | no | -0.00273 | -0.00617 |
| E3 | Price (42) | 26 noise | -0.00039 | -0.00060 | no | -0.00397 | -0.00435 |
| *Final run (reference)* | *Price (42)* | *Analyst + Event (22)* | *-0.00022* | *-0.00076* | *no* | *-0.00397* | *-0.00417* |

E4, mean monthly rank IC with next month's excess return (2005-2019; naive t ignores autocorrelation, so
it overstates significance):

| Group | Features | Mean IC | Mean abs IC | abs t > 2 |
|---|---|---|---|---|
| B (Price) | 45 | -0.009 | 0.018 | 5 |
| Z Analyst | 18 | -0.001 | 0.006 | 0 |
| Z Event | 8 | -0.003 | 0.006 | 0 |

Largest Z features: ForecastDispersion -0.021 (t -1.8), FEPS +0.012 (t 1.3), ChForecastAccrual +0.012
(t 1.2). Classic B signals are also weak here: Mom12m +0.008 (t 0.6), STreversal -0.014, IdioVol3F -0.015,
LRreversal +0.020 (t 1.8).

### Reading

1. **The setup works (E1).** A single feature with rank correlation 0.02 with next month's return is
   detected (bound above 0); the gain grows with the signal's strength (0.16%, 0.33%, 0.74% per month for
   c = 0.01, 0.02, 0.05). Alignment of features and returns, signs, ranking and costs are correct.
2. **Z carries almost no information (E4).** The Z features' ICs average 0.006 in absolute value, a third of
   the B features' and well below the 0.02 that E1 shows the setup can detect; none is significant.
3. **The small negative gain is the cost of useless data (E3).** Adding 26 pure-noise features costs
   -0.039% per month, the same order as the final run's -0.022%. The real Z behaves like slightly-better-than-noise.
4. **Unexpected: the classic price signals hurt (E2).** Adding them to Size lowers the book by 0.40% per month.
   In S&P 500 stocks over 2005-2019 these signals are weak (E4) and unstable, and a rolling ridge fitted on
   60 months appears to follow relations that reverse. This also fits the weak baseline of the final run
   (both books lose money). Not investigated further yet.

Conclusion: the null of the final run is about the data, not the machinery. Analyst and event features hold
too little information about next month's returns of large US stocks in 2005-2019 for this strategy to use.

## E5: is E2 a data problem or a period problem? (planned 2026-12-06, before running)

E2 showed the classic price signals *lowering* the book by 0.40% per month in 2005-2019. Three explanations:
the signals stopped working in large caps after 2000 (period), the features are misdated or wrong (data), or
the rolling ridge chases relations that reverse (method). E1 checks the returns' alignment, not the features'.
These signals are documented to work in older US data, so:

- **E5a**: E4's rank IC of Size and the 7 classic signals over 1975-2004, next to 2005-2019.
- **E5b**: E2 (B = Size, Z = 7 classic signals) with the preview moved to 1980-1999, all else unchanged.

Expected if the data are fine: E5a shows clearly larger ICs before 2005 (momentum, short-term reversal); E5b
shows a positive gain. If not, check the features' dating and definitions before anything else.

### E5 results (2026-12-06)

E5a, mean monthly rank IC (naive t):

| Signal | 1975-2004 | t | 2005-2019 | t |
|---|---|---|---|---|
| Mom12m | +0.028 | 3.0 | +0.008 | 0.6 |
| STreversal | -0.033 | -4.5 | -0.014 | -1.2 |
| MaxRet | -0.020 | -2.6 | -0.016 | -1.2 |
| IdioVol3F | -0.017 | -2.1 | -0.015 | -1.3 |
| Beta | -0.017 | -1.5 | -0.009 | -0.5 |
| High52 | -0.008 | -0.8 | +0.006 | 0.4 |
| LRreversal | +0.001 | 0.1 | +0.020 | 1.8 |
| Size | -0.004 | -0.6 | +0.001 | 0.1 |

E5b, E2 with the preview 1980-1999: mean Y +0.00237 per month (bound -0.00079), book without the signals
-0.00014 (Sharpe -0.02), with them +0.00226 (Sharpe 0.28).

Reading: **the data are fine.** Before 2005 the signals behave as documented: momentum, short-term
reversal (CZ's STreversal is the past month's return, so a negative IC is the reversal), lottery-like
returns and idiosyncratic volatility are all significant with the published signs, and the same E2
strategy gains 0.24% per month in 1980-1999. After 2005 every one of them weakens to insignificance, and
LRreversal and High52 change sign. So E2's loss is the period (and a rolling model following relations
that fade or reverse), not a data error. This matches the decay of published anomalies (McLean and
Pontiff 2016) and their weakness in large caps.

## E6: the main experiment in an earlier period (planned 2026-12-06, before running)

Same B (Price) and Z (Analyst + Event) as the final run, same settings, preview moved to **1985-2004**:
train from 1985, evaluate **1990-2004 (180 months)**, right before the official 2005-2019 with no overlap.
Analyst coverage is too thin before 1985 (see coverage by period below). The Part 0 coverage rule is
recomputed on this preview. One period only, reported whatever it shows; it never replaces the official
conclusion, since a fund deciding today cares about recent data.

Questions: was Z ever valuable here (decay), and does the procedure say "buy" on the real Z in a period
where it may have worked? Reported: mean Y, one-sided 90% EWC bound, both books, the earlier/later halves.

Coverage (features present in at least 10% of stock-months): Analyst 1 of 18 in 1960-74, 8 in 1975-79,
10 in 1980-84, 11 in 1985-89, 14-15 from 1990; Event 7 of 8 throughout.

### E6 results (2026-12-06)

| | 1990-2004 (E6) | 2005-2019 (final run) |
|---|---|---|
| Features kept | B 42, Z 21 (ConsRecomm also dropped, 9.7% coverage) | B 42, Z 22 |
| Mean Y_t per month | +0.00020 | -0.00022 |
| One-sided 90% EWC bound | -0.00044 | -0.00076 |
| Decision | no evidence of value | no evidence of value |
| Earlier half / later half mean Y | +0.00116 / -0.00075 | +0.00041 / -0.00085 |
| Book without Z (mean, Sharpe) | +0.00569, 0.53 | -0.00397, -0.36 |
| Book with Z (mean, Sharpe) | +0.00592, 0.54 | -0.00417, -0.37 |
| Ridge penalty at the grid's top | 17-18% of months | 52-53% |

Reading: **Z shows no clear value in 1990-2004 either**: the mean is slightly positive (+0.02% per month)
but well inside the noise. The strategy itself worked then (B alone: +0.57% per month, Sharpe 0.53, and the
ridge chose the largest penalty in only 17% of months against 52% after 2005), so the machinery finds real
price signals when they exist; Z adds little on top of them in either period. The halves are positive
then negative in both periods; with two halves per period this is weak evidence and could be chance.
Overall: analyst and event data never added much to price signals for S&P 500 stocks under this strategy,
and whatever they added faded further after 2005.

## E7: do costs or the portfolio weighting hide Z's value? (planned 2026-12-06, before running)

- **E7a, costs**: Y_t without trading costs, recomputed from the saved series of the final run and E6
  (gross return = net return + 10 bp x turnover); no rerun.
- **E7b, weighting**: the official B and Z with a conventional decile sort instead of rank weights: long the
  top 10% of predicted returns, short the bottom 10%, equal weights (+1 / -1 in total), on 2005-2019 and
  1990-2004, each with 10 bp costs and without.

Expected if neither matters: Z's gain stays near 0 and inside the noise in every variant. A decile sort
concentrates on the extremes, where event and analyst signals might matter most, so it is the most
favourable conventional alternative for Z. Diagnostic only, every variant reported.

### E7 results (2026-12-06)

| Variant | Period | Mean Y_t | sd Y_t | EWC bound | Book without Z | Book with Z |
|---|---|---|---|---|---|---|
| Rank, 10 bp (official) | 2005-2019 | -0.00022 | 0.0044 | -0.00076 | -0.00397 | -0.00417 |
| Rank, no costs | 2005-2019 | -0.00028 | 0.0044 | -0.00082 | -0.00254 | -0.00280 |
| Decile, 10 bp | 2005-2019 | +0.00095 | 0.0113 | -0.00052 | -0.00768 | -0.00675 |
| Decile, no costs | 2005-2019 | +0.00087 | 0.0113 | -0.00059 | -0.00553 | -0.00466 |
| Rank, 10 bp (E6) | 1990-2004 | +0.00020 | 0.0062 | -0.00044 | +0.00569 | +0.00592 |
| Rank, no costs | 1990-2004 | +0.00022 | 0.0062 | -0.00043 | +0.00743 | +0.00768 |
| Decile, 10 bp | 1990-2004 | +0.00053 | 0.0187 | -0.00094 | +0.00910 | +0.00981 |
| Decile, no costs | 1990-2004 | +0.00052 | 0.0186 | -0.00093 | +0.01173 | +0.01244 |

Reading:

- **Costs do not matter for Z.** Both books trade about the same amount, so costs nearly cancel in Y_t:
  removing them moves Z's gain by at most 0.006% per month (and slightly against Z after 2005, since the book
  with Z trades a little less). Costs lower both books (by about 0.14% per month with rank weights) but not
  the difference.
- **The decile sort makes Z look better but not significant.** Z's gain becomes positive in both periods
  (+0.095% per month after 2005, about 1.1% a year), consistent with Z's information sitting in the extreme
  stocks. But Y_t is 2.6-3 times noisier with 10% of stocks per side, so no bound is above 0 (t about 0.9
  after 2005, 0.4 before). The decile books are also worse after 2005 (-0.77% per month with costs).
- So the conclusion does not depend on costs or on this weighting, but the size of the point estimate does:
  "Z adds nothing" is too strong; "Z adds at most a little, which 180 months cannot detect" is right.

## E8: grid of weightings and periods (planned 2026-12-06, before running)

Official B and Z, 10 bp costs (E7 shows costs do not move Y_t), every cell of:

- **Weighting** (6): rank (official); equal-weighted long-short on the top/bottom 10%, 20%, 30%;
  value-weighted on the top/bottom 10% and 30% (30% is the Fama-French convention). Value weight =
  market cap, exp(Size) (Size = log market cap in $ million; missing Size -> month median). Each side sums
  to +1 / -1.
- **Period** (3): evaluate 1990-2004 (preview 1985-2004), 2005-2019 (official preview), and 1990-2019
  (preview 1985-2019, n = 360, the longest span with analyst data; more months, more power).

18 cells, all reported. Because many variants are tried, a cell "shows value" only if Holm's step-down
procedure on the one-sided EWC p-values rejects at family level 10% over all 18 (as in
feature_splits.py). Diagnostic only; the official conclusion is unchanged whatever this gives.

### E8 results (2026-12-06)

Mean gain from Z per month (Y_t), with the one-sided EWC p-value in brackets; n = 180 for the two
15-year periods, 360 for 1990-2019. Book Sharpe ratios are annualised.

| Weighting | 1990-2004 | 2005-2019 | 1990-2019 |
|---|---|---|---|
| rank (official) | +0.00020 (0.34) | -0.00022 (0.71) | -0.00002 (0.52) |
| EW top/bottom 10% | +0.00053 (0.32) | +0.00095 (0.20) | +0.00071 (0.23) |
| EW 20% | +0.00011 (0.44) | -0.00004 (0.52) | +0.00005 (0.47) |
| EW 30% | +0.00075 (0.12) | -0.00093 (0.99) | -0.00012 (0.60) |
| VW 10% | -0.00073 (0.67) | -0.00027 (0.60) | -0.00049 (0.66) |
| VW 30% (Fama-French) | +0.00062 (0.26) | -0.00025 (0.76) | +0.00019 (0.33) |
| Book without Z, Sharpe range | 0.35 to 0.59 | -0.45 to -0.24 | 0.04 to 0.10 |

- **No cell shows value**: Holm rejects none of the 18; the smallest p-value is 0.12; no EWC bound is
  above 0 (the closest, EW 30% in 1990-2004, is -0.00008).
- **Signs are mixed**, 9 positive and 9 negative, which is what 18 noisy estimates of something near 0
  look like. The only weighting positive in every period is EW 10% (+0.05% to +0.10% per month, p 0.20
  to 0.32); VW 10% is negative in every period.
- **The longer period does not help Z**: with 360 months the rank estimate is -0.00002, the bound
  -0.00055 (vs -0.00076 with 180), so the extra power mainly rules out larger gains.
- **Check**: the rank and EW 10% cells of 1990-2004 and 2005-2019 equal E6, E7 and the final run exactly.

Reading: neither the weighting nor the period produces evidence that Z has value. Across 18 reasonable
variants Z's gain stays within about +/-0.1% per month and inside the noise. The period changes the
strategy a lot (positive Sharpe before 2005, negative after) but not the value of Z.

## E10: all US stocks instead of the S&P 500 (planned 2026-12-07, before running)

Data: `scripts/download_universe.py` (Victor), default settings: every CRSP common stock on NYSE, AMEX or
NASDAQ passing the Chen-Zimmermann screen with a price of at least $5 at the month end; same B (Price) and
Z (Analyst + Event) groups; 2.74 million stock-months 1963-2025, about 3,200-5,200 stocks a month
(3,686 in Jun 1990, 5,248 in 2000, 3,239 in 2019). Settings otherwise unchanged (rank weights, 10 bp).

- **E10a**: official period, evaluate 2005-2019 (preview 2000-2019). The main comparison with the final run.
- **E10b**: evaluate 1990-2019 (preview 1985-2019), for more power.
- **E10c**: E4's information check (rank IC of every feature with next month's excess return, 2005-2019)
  on this universe.

Expected: published signals are stronger in smaller stocks, so this is the setting most likely to show some
value for Z. If it does, whether that survives realistic trading costs for small stocks is the next question
(10 bp is optimistic there). Two cells, both reported; diagnostic only.

### E10 results (2026-12-07)

The coverage rule keeps B 44 and Z 23 here (vs 42 and 22 on the S&P 500). Rank weights, 10 bp.

| | All stocks 2005-2019 (E10a) | All stocks 1990-2019 (E10b) | S&P 500 2005-2019 (final run) |
|---|---|---|---|
| Stocks per month | 3,458 | 4,088 | ~500 |
| Mean Y_t per month | +0.00010 | **+0.00062** | -0.00022 |
| sd Y_t | 0.0031 | 0.0034 | 0.0044 |
| One-sided 90% EWC bound | -0.00022 | **+0.00029** | -0.00076 |
| p-value | 0.34 | **0.015** | 0.71 |
| Book without Z (mean, Sharpe) | +0.00309, 0.34 | +0.01263, 1.09 | -0.00397, -0.36 |
| Book with Z (mean, Sharpe) | +0.00321, 0.34 | +0.01325, 1.15 | -0.00417, -0.37 |

E10b by half (post hoc, not planned): 1990-2004 mean +0.00111 (bound +0.00077, p 0.001); 2005-2019 +0.00014
(bound -0.00020, p 0.29). Higher costs barely move Y_t, since both books trade the same amount: at 25 bp
the E10b mean is +0.00065 (bound +0.00033), at 50 bp +0.00070 (bound +0.00040).

E10c, mean rank IC, all stocks, 2005-2019: B mean abs IC 0.015 (22 of 45 with abs t > 2); Z Analyst 0.012
(8 of 18); Z Event 0.009 (4 of 8). Strongest Z: FEPS +0.037 (t 5.1), AgeIPO +0.035 (t 4.4),
ForecastDispersion -0.034 (t -4.8), DivSeason +0.013 (t 6.2). On the S&P 500 no Z feature had abs t > 2.

Reading:

- **First positive result for Z.** Over 1990-2019 on all stocks the one-sided 90% EWC bound is above 0
  (p 0.015). It passes Bonferroni within the two planned E10 cells (0.015 < 0.05) and does not depend on
  costs. It would not survive a correction over every variant tried in this file (about 20 runs of Z,
  threshold about 0.005), so it is strong evidence, not proof.
- **The value comes from before 2005.** Z adds about 0.11% per month in 1990-2004 and about 0.01% after
  2005 (no evidence), the same decay as on the S&P 500, at a higher level.
- **Z's information lives in smaller stocks.** On all stocks a third of the Z features predict returns
  significantly, none on the S&P 500. This matches the literature (anomalies stronger in small, less-followed
  stocks; analyst signals priced fast in large caps).
- **The strategy works far better on all stocks** (Sharpe 1.1 over 1990-2019, 0.34 after 2005 against
  -0.36 on the S&P 500). Its book returns, not Y_t, are sensitive to realistic costs of small stocks.
- The official conclusion (S&P 500, 2005-2019) is unchanged; on all stocks in the same years it is also
  "no evidence", with a tighter bound (-0.022%).

## E11: all stocks above the NYSE 20th-percentile market cap (planned 2026-12-07, before running)

Meeting feedback: the "price >= $5" filter keeps many tiny stocks (it is known to give higher returns); the
standard filter in the literature drops stocks below the monthly NYSE 20th-percentile market cap (microcaps).
Data: E10's panel (data/universe, price >= $5) restricted each month to Size >= log(NYSE 20th-percentile
market cap), the breakpoint from Kenneth French's public ME_Breakpoints file (data/external/french/,
$ million, same units as Size). Same B, Z and settings.

- **E11a**: evaluate 2005-2019. **E11b**: evaluate 1990-2019. Same two cells as E10, for comparison.

Also for context (meeting point 4): the market's annualised Sharpe ratio (French Mkt-RF) over the same
periods. Our books are long-short (+1 / -1), i.e. self-financing, so their returns are already excess
returns; no risk-free rate is subtracted.

### E11 results (2026-12-07)

| Universe | Stocks / month | 2005-2019: mean Y, bound, p | 1990-2019: mean Y, bound, p | Sharpe of B (2005-19 / 1990-2019) |
|---|---|---|---|---|
| S&P 500 (final run; E8 rank) | ~500 | -0.00022, -0.00076, 0.71 | -0.00002, -0.00055, 0.52 | -0.36 / 0.08 |
| Above NYSE 20th pct (E11) | ~2,000-2,200 | +0.00026, -0.00015, 0.20 | +0.00054, -0.00002, 0.11 | -0.29 / 0.52 |
| All stocks >= $5 (E10) | ~3,500-4,100 | +0.00010, -0.00022, 0.34 | **+0.00062, +0.00029, 0.015** | 0.34 / 1.09 |
| Market (French Mkt-RF), for context | | | | 0.62 / 0.57 |

Z features with abs t > 2 (2005-2019): S&P 500 0 of 26, above NYSE 20th pct 5, all >= $5 12.

Reading:

- **Without microcaps, no evidence of value in either period.** The 1990-2019 bound is just below 0
  (-0.00002, p 0.11); the E10 "buy" came from stocks below the NYSE 20th percentile.
- **A clear size gradient:** Z's mean gain, its information (0 -> 5 -> 12 significant features) and the
  strategy's own Sharpe all rise as smaller stocks enter. Z's value, where it exists, sits in microcaps,
  which are the most expensive to trade in size; 10 bp is optimistic there.
- **The negative Sharpe after 2005 is not specific to the S&P 500:** without microcaps the book loses too
  (-0.29). Only the microcaps make it profitable after 2005 (0.34). The market's Sharpe was 0.62 then.
- Matches the data paper's point (Chen and Zimmermann) that a $5 price filter keeps many tiny stocks and
  gives higher returns than the standard NYSE-percentile filter.

## Log

- 2026-12-05: plan written and fixed before any run.
- 2026-12-05: all four run once (`scripts/tuning.py`, a few seconds each). One deviation from the plan:
  E3 used 26 noise features (the size of Z before the coverage rule), not 22. E4 computes Spearman as the
  Pearson correlation of within-month ranks (no scipy); features never present in 20 stocks of a month
  (ChNAnalyst, AgeIPO) get no IC.
- 2026-12-06: E5 planned after E2's surprise, then run once (`scripts/tuning.py E5`).
- 2026-12-06: E6 planned, then run once (`scripts/tuning.py E6`, 65 s).
- 2026-12-06: E7 planned, then run once (`scripts/tuning.py E7`, about 5 min).
- 2026-12-06: E8 planned, then run once (`scripts/tuning.py E8`, 18 cells, about 15 min).
- 2026-12-07: E10 planned, then run once on Victor's all-stocks panel (`scripts/tuning.py E10`, about 20 min).
  The split of E10b by half and the cost check were added after seeing E10b.
- 2026-12-07: E11 planned after the meeting (supervisor: use the NYSE 20th-percentile filter), then run once
  (`scripts/tuning.py E11`, about 5 min).
