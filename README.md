# Backtesting in Finance

## Before you start

You need:

- A **WRDS account** from your university. The script downloads CRSP data through WRDS.
- **git** to clone the repository:
  - **macOS:** run `git --version` in Terminal. If it is missing, macOS offers to install the Command Line Tools, which include git. Or download it from [git-scm.com](https://git-scm.com/downloads).
  - **Windows:** install [Git for Windows](https://git-scm.com/downloads/win) with the default settings.

## 1. Install pixi

Pixi manages the Python environment for this project. Download and install it from the official website: [pixi.sh](https://pixi.sh).

## 2. Get the repository and dependencies

Run these in Terminal (macOS) or PowerShell (Windows). The commands are the same on both systems:

```bash
git clone https://github.com/lukilooser/backtesting-in-finance.git
cd backtesting-in-finance
pixi install
```

`pixi install` creates the Python environment from `pixi.toml` and `pixi.lock`. Every `pixi run` command in this repository uses that same pinned environment.

## 3. Download the data

From the `backtesting-in-finance` folder (the one created in step 2), run the same command on both systems:

```bash
pixi run python scripts/download_monthly.py
```

- The first run asks for your WRDS username and password.
- If it asks whether to save your credentials, answer yes so you are not asked again.
- If WRDS asks you to approve a two-factor login, complete it.
- The first download is about 1.93 GB. Later runs reuse the cache.
- Output goes to `data/monthly/` (shown as `data\monthly\` in Windows Explorer). Do not commit it. It is already in the gitignore.


## 4. The data

### Monthly: ready-made Open Source Asset Pricing features

This independent script uses Chen–Zimmermann's [October 2026 release](https://www.openassetpricing.com/data/), pinned to a fixed revision, and historical CRSP S&P 500 membership. The sample is 1963–2025. WRDS is needed only for membership and original monthly stock returns.

- `data/monthly/panel.parquet`: `permno`, `yyyymm`, actual month-end market `date`, supplied predictors, `target_date`, `target_ret_1m`.
- Signals for month **t** predict the original CRSP total return in **t+1**, in decimal units. Missing outcomes remain missing; a missing month is never skipped.
- In the supplied WRDS extract, returns end in December 2025. December 2025 feature rows therefore have no January 2026 label; use origins through November 2025 for observed-outcome evaluation.
- `data/monthly/feature_groups.json`: feature lists and the authors' `Cat.Data` categories. Set `BASELINE_GROUPS` and `ADDITIONAL_GROUPS` at the top of the script. Defaults: **Price** baseline, **Analyst + Event** additional. Groups must not overlap. Other groups stay in the table but are unused by this comparison. `additional_by_group` also provides each additional block separately.
- `data/monthly/features.csv`: original definitions, references, categories and observed coverage of each downloaded predictor.

For lower-memory loading, use `pd.read_parquet("data/monthly/panel.parquet", dtype_backend="pyarrow")`. The 209 public features are copied unchanged: no extra lags, sign flips, imputation, winsorization or standardization. Use only the selected feature lists as model inputs, excluding identifiers and outcomes. The first download is about 1.93 GB; cached reruns avoid downloading it again. Changing dates or the pinned release requires a fresh monthly cache; changing feature groups does not.

The table contains all **212 predictors**: the 209 public signals plus **Price = log(abs(price))**, **Size = log(market equity in millions of USD)** and **STreversal = current-month return**, built from WRDS CRSP using the [authors' v2.1.0 code conventions](https://github.com/OpenSourceAP/CrossSection/tree/v2.1.0/Signals/pyCode/Predictors). The same share/exchange screen is applied to these three signals, without removing universe rows. Following their code, a missing current-month return becomes zero for STreversal only; missing outcomes remain missing. All three belong to the authors' Price category and are known at month-end t for predicting t+1.

Some features have shorter histories (notably several options-based predictors end in 2022); inspect coverage before fixing the study period. These are research-release characteristics with the authors' availability conventions, not certified unrevised historical vintages. Holding out categories is a **feature-group ablation**, not a claim that the categories are independent commercial datasets.

