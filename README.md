# When Is More Information Worth Paying For? Uncertainty Quantification in Financial Backtesting under Temporal Dependence

A fund can test new stock features only over a short preview. We run the same rolling ridge strategy with
and without the new features, record each month the gain in log utility $Y_t$, and build a lower bound for
its mean $\theta^* = E[Y_t]$ that stays honest when the months are dependent. The methods are checked on
simulated markets where the truth is known, then applied once, as pre-registered, to S&P 500 stocks over
2005-2019. The report is in [`report/final_report/report.pdf`](report/final_report/report.pdf).

**Main results.** On simulated markets, the usual bounds are over-confident once $Y_t$ is persistent: the
naive bound covers the true gain in 65% of previews and HAC in 73-77%, instead of 90%, so they buy
worthless data 2-3 times more often than promised; EWC with 8 cosine terms keeps 85-87%. Data from outside
the preview (PPI++) narrow the bound only when a predictor follows $Y_t$. On the real data, adding Analyst
and Event features to Price features shows no value: the mean gain is $-2.2$ bp per month and the one-sided
90% EWC lower bound is $-7.6$ bp, with every robustness bound below 0 as well.

Authors: Clément Badré, Brandon Tang, Victor Legrand (EPFL, CS-433, 2026).

## Setup

You need [pixi](https://pixi.sh). From the repository root:

```bash
pixi install          # the pinned environment of pixi.toml and pixi.lock (Python 3.12)
pixi run test         # about 520 tests, a few minutes; none of them reads the licensed data
pixi run lint         # ruff
```

Without pixi, `pip install -r requirements.txt` (Python 3.12) installs the same libraries at the versions
used for the report.

Every command below is run from the root with `pixi run python scripts/<name>.py`.

**Quick check, no data needed (about 10 minutes on a laptop).** After `pixi install` and `pixi run test`:

```bash
pixi run python scripts/real_figures.py --only bounds series   # Figs. 5-6 from report/results/final/
pixi run python scripts/final_run.py --dry-run                  # the whole final run on a synthetic panel
```

Both were run from a fresh clone before submission. The redrawn figures carry the same numbers as the
committed ones; label positions can shift slightly with the fonts of the machine.

## What can be reproduced without the data

The real data are licensed (CRSP through WRDS), so they are never committed. Everything the report shows
about the real data is committed instead in `report/results/` (the outputs of each real-data run, with a
README per folder), so every real-data figure and table can be redrawn without access; the checks on larger
universes (Table V, Fig. 8) are recorded in `report/tuning.md`. The simulation studies need no data at all,
and their result tables are committed in `report/results/simulations/`. There are no model checkpoints to
store: the ridge models are refitted every month inside each run, and the imputation network of PPI++ is
retrained with a fixed seed, so every model is rebuilt by the code that uses it.

## Repository layout

```
scripts/      all the code (one module or one study per file, each with a docstring saying how to run it)
tests/        pytest suite, one file per script
report/
  final_report/   report.tex, report.pdf, literature.bib and the IEEE template
  figures/        the report's figures (final/, report/, tuning/); additional/ holds the other figures of
                  the studies, which the report does not show (see its README)
  results/        committed outputs: the real-data runs (final run, splits, variants, checks) and the
                  small result tables of the simulation studies (results/simulations/)
  tables/         LaTeX tables written from the simulation results
  tuning.md       working notes: plan and results of the checks of the setup, each written before it ran
data/         (not committed) data/monthly from the download scripts, data/results from the studies
```

### The code, by role

| Role | Scripts |
|---|---|
| Choices | `config.py`: every design choice in one `Settings` object; the defaults are the final run's |
| Data | `download_monthly.py` (S&P 500 panel), `download_universe.py` (all US stocks) |
| Strategy | `pipeline.py` (rank-normalised features, rolling ridge, long-short book, costs, $Y_t$) |
| Intervals | `inference.py` (naive, HAC, block bootstrap, self-normalised, EWC), `decision.py` (main bound and reading rules) |
| Outside data | `outside_data.py` (PPI, PPI++, Lynch-Wachter with dependence-robust variances), `impute_z.py` (predictor from $Z$ imputed from $B$) |
| Real-data run | `final_run.py` (the single pre-registered run), `diagnostics.py`, `states.py`, `sensitivity.py`, `preview_length.py` |
| Simulators | `simulate_y.py`, `simulate_var.py`, `simulate_xy.py`, `synthetic.py` (stock panels), `level2.py` (oracle $\theta^*$) |
| Simulation studies | `stock.py` (simulate once, store), `coverage.py`, `coverage_var.py`, `coverage_level2.py`, `compare_methods.py`, `boundaries.py`, `power.py`, `coverage_outside.py`, `coverage_outside_ewc.py`, `level2_outside.py`, `level2_impute.py`, `level2_impute_realistic.py`, `coverage_states.py`, `coverage_one_sided.py` |
| Exploratory checks on real data | `feature_splits.py`, `ta_variants.py`, `sanity_checks.py`, `tuning.py`, `momentum_sign.py`, `half_scale_fair.py`, `top_bottom_10.py` |
| Figures and tables | `report_figures.py`, `real_figures.py`, `real_sanity_figures.py`, `matched_figure.py`, `tuning_figures.py`, `boundary_figures.py`, `real_variants_figures.py`, `real_meeting_figures.py`, `real_momentum_figures.py`, `real_book10_figures.py`, `tour_synthetic.py`, `notes_tables.py` |

### Vocabulary used in the code

- **Levels.** The code calls the three simulation levels L1, L1.5 and L2; the report calls them Level 1, 2
  and 3. L1 simulates $Y_t$ directly, L1.5 a simple strategy with exact $\theta$ and $\Omega$, L2 the full
  pipeline on synthetic stock panels.
- **The rule.** $Z$ is bought only if the one-sided 90% EWC lower bound (8 cosine terms) is above 0.
- **Working notes.** `report/tuning.md` is a working note and uses the code's level names: its Level 1.5 and
  Level 2 are the report's Level 2 and Level 3. The longer working notes of the project (`report/notes.tex`)
  are not part of the final version; they are in the git history (commit `b980c08`).

## Reproducing the report

### Simulations (no data needed)

The simulation studies store their series once, then every study reads them. On a laptop the whole set
takes a few hours; set `SCORE_WORKERS=16` to spread the slow methods over 16 processes.

```bash
pixi run python scripts/stock.py build                   # every simulated series, stored once
pixi run python scripts/coverage.py                      # Level 1
pixi run python scripts/coverage_var.py                  # Level 2 (L1.5 in the code)
pixi run python scripts/coverage_level2.py               # Level 3 (L2 in the code)
pixi run python scripts/compare_methods.py               # scorecard and buy rates
pixi run python scripts/power.py                         # Fig. 3
pixi run python scripts/boundaries.py level              # false and correct buys by level
pixi run python scripts/boundaries.py dependence         # where each method breaks
pixi run python scripts/coverage_outside.py              # outside data on simulated series
pixi run python scripts/coverage_outside_ewc.py
pixi run python scripts/level2_outside.py                # outside data on simulated panels
pixi run python scripts/level2_impute.py
pixi run python scripts/level2_impute_realistic.py
pixi run python scripts/report_figures.py                # Figs. 2 and 4
pixi run python scripts/notes_tables.py                  # Tables II and VI
```

### Real data (WRDS access needed)

After `download_monthly.py` (see [Data](#data)):

```bash
pixi run python scripts/final_run.py --dry-run           # every step on a synthetic panel, no data
pixi run python scripts/final_run.py --real              # the pre-registered run (refuses to run twice)
pixi run python scripts/real_figures.py                  # Figs. 5 and 6 from report/results/final/
```

The exploratory checks follow the same pattern (`feature_splits.py`, `ta_variants.py`, `sanity_checks.py`,
each with `--dry-run` and `--real`, and `tuning.py`). Their committed outputs are in `report/results/`, so
the real-data figures can be redrawn without access to the data.

### Where each figure and table comes from

| In the report | Command | Output |
|---|---|---|
| Table I (choices) | `config.py` (read only) | |
| Table II (coverage at Level 3) | `stock.py build`, `coverage.py`, `coverage_level2.py`, `compare_methods.py`, then `notes_tables.py --only scorecard` | `report/tables/scorecard.tex` |
| Fig. 2 (coverage and margin against dependence) | `coverage_var.py`, then `report_figures.py --only dependence_ladder_report` | `report/figures/report/dependence_ladder.pdf` |
| Fig. 3 (power, months needed) | `power.py` | `report/figures/report/power.pdf` |
| Fig. 4 (outside data) | `level2_outside.py`, `level2_impute.py`, `level2_impute_realistic.py`, then `report_figures.py --only part4_level2` | `report/figures/final/part4_level2.pdf` |
| Choice of the 90% level, EWC limits | `compare_methods.py` (buys at 90%), `boundaries.py level` and `boundaries.py dependence` | `report/results/simulations/` (`methods_scorecard.csv`, `boundaries_level.csv`, `boundaries_dependence.csv`) |
| Table III, Figs. 5-6 (final run) | `final_run.py --real` (done once), then `real_figures.py --only bounds series` | `report/results/final/`, `report/figures/final/real_bounds.pdf`, `real_series.pdf` |
| Fig. 1 (synthetic vs real) | `matched_figure.py` | `report/figures/tuning/matched.pdf` |
| Table IV, Fig. 7 (sanity checks) | `sanity_checks.py --real`, then `real_sanity_figures.py` | `report/results/sanity/`, `report/figures/final/real_sanity.pdf` |
| Splits and pipeline variants | `feature_splits.py --real`, `ta_variants.py --real` | `report/results/feature_splits/`, `report/results/ta_variants/` |
| 6 books x 3 periods, larger universes (Table V, Fig. 8) | `download_universe.py`, then `tuning.py E8 E10 E11` and `tuning_figures.py` | `report/figures/tuning/universe.pdf` |
| Table VI (Level 1 coverage) | `coverage.py`, then `notes_tables.py --only level1` | `report/tables/level1_coverage.tex` |
| Outside data at Level 1 (Appendix B) | `coverage_outside.py`, `coverage_outside_ewc.py` | `report/results/simulations/` (`coverage_outside.csv`, `coverage_outside_ewc.csv`) |

The real-data scripts have a `--dry-run` mode that runs every step on a synthetic panel, and their `--real`
mode refuses to run twice or from uncommitted code, so each committed result can be traced to a commit.

## Data

Before downloading, you need a **WRDS account** with CRSP access (for example from your university).

```bash
pixi run python scripts/download_monthly.py
```

- The first run asks for your WRDS username and password, and possibly to create a `.pgpass` file
  (either answer works) and to approve a two-factor login.
- The first download is about 1.93 GB; later runs reuse the cache. Output goes to `data/monthly/`.

### Monthly: ready-made Open Source Asset Pricing features

The script uses Chen-Zimmermann's [October 2026 release](https://www.openassetpricing.com/data/), pinned to
a fixed revision, and historical CRSP S&P 500 membership. The sample is 1963-2025. WRDS is needed only for
membership and the original monthly stock returns.

- `data/monthly/panel.parquet`: `permno`, `yyyymm`, actual month-end market `date`, the predictors,
  `target_date`, `target_ret_1m`.
- Signals for month **t** predict the original CRSP total return of **t+1**, in decimal units. Missing
  outcomes stay missing; a missing month is never skipped.
- `data/monthly/feature_groups.json`: feature lists and the authors' `Cat.Data` categories. The baseline is
  the **Price** group and the additional features are **Analyst + Event** (`BASELINE_GROUPS` and
  `ADDITIONAL_GROUPS` at the top of the script). `additional_by_group` gives each additional block separately.
- `data/monthly/features.csv`: definitions, references, categories and observed coverage of each predictor.

The table holds all **212 predictors**: the 209 public signals plus **Price** = log(|price|), **Size** =
log(market equity in millions of USD) and **STreversal** = current-month return, built from CRSP with the
[authors' v2.1.0 conventions](https://github.com/OpenSourceAP/CrossSection/tree/v2.1.0/Signals/pyCode/Predictors).
The public features are copied unchanged: no extra lags, sign flips, imputation, winsorisation or
standardisation. Some features have shorter histories (several options-based predictors end in 2022). These
are research-release characteristics, not certified historical vintages, and holding out categories is a
feature-group ablation, not a claim that the categories are separate commercial datasets.

`download_universe.py` builds the same panel on every US stock (`data/universe/`) for the larger-universe
check; it reuses the predictors already downloaded and only fetches the returns again.

## Development

- Use pixi for everything (`pixi run ...`); add packages with `pixi add <package>` (or `pixi add --pypi`),
  which updates `pixi.toml` and `pixi.lock`, and commit both.
- `pixi run lint` and `pixi run test` must pass before every commit; add a test with every new feature or fix.
- Never commit local configuration, compiled Python files, data or secrets. `data/` is ignored on purpose.
- Every choice of the pipeline lives in `config.Settings`; change it with `dataclasses.replace` in code
  rather than by editing the defaults, which are those of the pre-registered final run.
