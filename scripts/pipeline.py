"""Rolling ridge pipeline: paired utility differences Y_t with and without the additional features.

Run: pixi run python scripts/pipeline.py              (real data, data/monthly)
     pixi run python scripts/pipeline.py --synthetic  (fake data in data/synthetic)
Choices (window, preview, portfolio, costs, utility) live in config.Settings.
Output: data/results/y_series_<source>.csv with one row per evaluation date, and
        data/results/y_series_<source>.json with the settings and feature lists that produced it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from decision import interval_report, read_grid

ROOT = Path(__file__).resolve().parents[1] / 'data'


def load_data(data_dir):
    """Read only the keys, outcome and selected features; return the panel and both feature lists.

    `baseline` (B_t) and `additional` (Z_t) are lists of column names, read from feature_groups.json.
    """
    groups = json.loads((data_dir / 'feature_groups.json').read_text())
    baseline, additional = groups['baseline'], groups['additional']
    columns = ['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + baseline + additional
    panel = pd.read_parquet(data_dir / 'panel.parquet', columns=columns)
    panel[baseline + additional] = panel[baseline + additional].astype(float)
    panel['target_ret_1m'] = panel.target_ret_1m.astype(float)
    return panel, baseline, additional


def rank_normalise(panel, features, scale='unit_variance'):
    """Cross-sectional ranks per month, centred on 0; missing -> 0.

    scale='unit_variance' (Part 0): centred ranks times sqrt(12), variance about 1.
    scale='half': ranks mapped exactly onto [-0.5, 0.5], (rank - 1) / (N - 1) - 0.5, the largest value at +0.5.
    The two differ by a factor sqrt(12) N / (N - 1) only, so for ridge the change acts like a penalty about
    12 times larger. Puts all features on the same scale before ridge. Uses only stocks of the same month,
    so it needs no fitting and cannot leak future information.
    """
    # Month by month, rank each feature in percent: 1/N for the smallest, 1 for the largest.
    ranks = panel.groupby('yyyymm')[features].rank(pct=True)
    counts = panel.groupby('yyyymm')[features].transform('count')  # non-missing values per month
    # Map ranks 1/N..1 onto a centred uniform on [-(1 - 1/N)/2, (1 - 1/N)/2].
    centred = ranks - 0.5 * (1 + 1 / counts)
    if scale == 'unit_variance':
        centred = centred * np.sqrt(12)
    elif scale == 'half':
        centred = (centred * counts / (counts - 1)).where(counts > 1, 0.0)
    else:
        raise ValueError(f'Unknown feature scale {scale!r}')
    return centred.fillna(0.0)


def feature_coverage(panel, features, settings):
    """Share of non-missing values of each feature over the preview months (formation months a..b).

    Uses the feature columns only: no return and no Y_t enters the Part 0 data rule.
    """
    preview = panel[(panel.yyyymm >= settings.preview_start) & (panel.yyyymm <= settings.preview_end)]
    if preview.empty:
        raise ValueError('the panel has no row inside the preview window')
    return preview[features].notna().mean()


def select_features(panel, baseline, additional, settings):
    """Part 0 data rule: drop, in both groups, the features whose preview coverage is below
    settings.min_feature_coverage. Returns (baseline kept, additional kept, {dropped feature: coverage})."""
    coverage = feature_coverage(panel, baseline + additional, settings)
    dropped = {f: float(c) for f, c in coverage.items() if c < settings.min_feature_coverage}
    kept_baseline = [f for f in baseline if f not in dropped]
    kept_additional = [f for f in additional if f not in dropped]
    if not kept_baseline or not kept_additional:
        raise ValueError('the coverage rule leaves a feature group empty')
    return kept_baseline, kept_additional, dropped


def by_month(panel, baseline, additional, settings=None):
    """Split the panel into per-month arrays: X^(0) = B_t and X^(1) = (B_t, Z_t).

    settings.feature_scale and settings.target (defaults: the Part 0 pipeline) set the feature scale and
    the training target: the return minus the month's cross-sectional mean ('excess') or the return ('raw').
    """
    settings = Settings() if settings is None else settings
    x = rank_normalise(panel, baseline + additional, settings.feature_scale)
    months = {}
    for month, rows in panel.groupby('yyyymm').groups.items():
        ret = panel.loc[rows, 'target_ret_1m'].to_numpy()
        months[month] = {
            'permno': panel.loc[rows, 'permno'].to_numpy(),
            'target_date': panel.loc[rows[0], 'target_date'],
            'x0': x.loc[rows, baseline].to_numpy(),
            'x1': x.loc[rows, baseline + additional].to_numpy(),
            'ret': ret,
            # Training target: return in excess of the month's cross-sectional mean (Part 0), or the raw return.
            'y': ret - np.nanmean(ret) if settings.target == 'excess' and np.isfinite(ret).any() else ret,
        }
    return months


def ridge_path(x, y, alphas):
    """Ridge coefficients for every alpha at once (closed form through one SVD).

    Minimises (1/N) ||y - c - X b||^2 + alpha ||b||^2 with an unpenalised intercept c.
    Returns the intercepts (A,) and coefficients (p, A) for the A values of alpha.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    # b(alpha) = V diag(s / (s^2 + N alpha)) U' y
    shrink = s[:, None] / (s[:, None] ** 2 + len(y) * alphas[None, :])
    coef = vt.T @ (shrink * (u.T @ (y - y_mean))[:, None])
    return y_mean - x_mean @ coef, coef


def spearman(prediction, ret):
    """Spearman correlation of every column of `prediction` (stocks, penalties) with `ret` (stocks), with
    average ranks for ties; NaN for a constant column or fewer than two stocks."""
    if len(ret) < 2:
        return np.full(prediction.shape[1], np.nan)
    ranks = pd.DataFrame(prediction).rank().to_numpy()
    ranks_ret = pd.Series(ret).rank().to_numpy()
    ranks, ranks_ret = ranks - ranks.mean(axis=0), ranks_ret - ranks_ret.mean()
    scale = np.sqrt((ranks ** 2).sum(axis=0) * (ranks_ret ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(scale > 0, ranks.T @ ranks_ret / scale, np.nan)


def validation_scores(validation, key, intercept, coef, settings):
    """Score of every penalty on the validation months, from what the book uses (settings.tuning):

    'book': mean over the validation months of the gross return of the month's book,
            portfolio(prediction, permno, settings), a stock without an observed return earning 0 as in run();
    'rank_ic': mean over the validation months of the Spearman correlation between the predictions and the
            returns of the stocks with an observed return.
    `intercept` (A,) and `coef` (p, A) are the ridge path fitted before the validation months. Returns one
    score per penalty, larger is better; NaN where no validation month gives a score.
    """
    scores = []
    for month in validation:
        prediction = intercept + month[key] @ coef          # (stocks, penalties)
        if settings.tuning == 'book':
            realised = np.nan_to_num(month['ret'], nan=0.0)
            scores.append([portfolio(prediction[:, a], month['permno'], settings).to_numpy() @ realised
                           for a in range(prediction.shape[1])])
        elif settings.tuning == 'rank_ic':
            observed = np.isfinite(month['ret'])
            scores.append(spearman(prediction[observed], month['ret'][observed]))
        else:
            raise ValueError(f'validation_scores has no score for tuning {settings.tuning!r}')
    scores = np.asarray(scores, dtype=float)
    counts = np.isfinite(scores).sum(axis=0)
    return np.where(counts > 0, np.nansum(scores, axis=0) / np.maximum(counts, 1), np.nan)


def best_penalty(alphas, scores):
    """The penalty with the largest score; ties, and the case where no penalty has a score, go to the
    largest penalty (the more regularised model)."""
    alphas, scores = np.asarray(alphas, dtype=float), np.asarray(scores, dtype=float)
    finite = np.isfinite(scores)
    if not finite.any():
        return alphas.max()
    return alphas[finite & (scores == scores[finite].max())].max()


def fit(train, key, settings):
    """Tune alpha on the last validation months of the window, then refit on the whole window.

    `train` is the list of per-month dicts for t-l, ..., t-1 in chronological order and
    `key` selects the features: 'x0' (baseline) or 'x1' (baseline + additional).
    settings.tuning 'mse' (Part 0): alpha with the smallest validation mean squared error of the training
    target. 'book' or 'rank_ic': alpha with the largest validation score of validation_scores.
    """
    def stack(part):
        x = np.vstack([m[key] for m in part])
        y = np.concatenate([m['y'] for m in part])
        keep = np.isfinite(y)  # stocks without an observed next-month return are not labels
        return x[keep], y[keep]

    alphas = np.asarray(settings.alphas)
    validation = train[-settings.validation_months:]
    x_fit, y_fit = stack(train[:-settings.validation_months])
    intercept, coef = ridge_path(x_fit, y_fit, alphas)
    if settings.tuning == 'mse':
        x_val, y_val = stack(validation)
        mse = ((y_val[:, None] - intercept - x_val @ coef) ** 2).mean(axis=0)
        alpha = alphas[np.argmin(mse)]
    else:
        alpha = best_penalty(alphas, validation_scores(validation, key, intercept, coef, settings))

    x_all, y_all = stack(train)
    intercept, coef = ridge_path(x_all, y_all, np.array([alpha]))
    return intercept[0], coef[:, 0], alpha


def portfolio(prediction, permno, settings=None):
    """Long-short weights of the month; the long side sums to +1 and the short side to -1.

    settings.book 'rank' (Part 0): rank weights on every stock, the highest predicted return gets the
    largest positive weight, the lowest the largest negative one.
    settings.book 'top_bottom': equal weights 1/k on the k = floor(book_fraction N) highest predictions and
    -1/k on the k lowest (at least one stock on each side); the other stocks get 0.
    """
    settings = Settings() if settings is None else settings
    order = np.argsort(prediction)
    weights = pd.Series(0.0, index=permno)
    if settings.book == 'rank':
        centred = np.argsort(order) - (len(prediction) - 1) / 2
        weights[:] = 2 * centred / np.abs(centred).sum()
    elif settings.book == 'top_bottom':
        if len(prediction) < 2:
            raise ValueError('a top-bottom book needs at least two stocks')
        k = max(1, int(np.floor(settings.book_fraction * len(prediction))))
        values = np.zeros(len(prediction))
        values[order[-k:]], values[order[:k]] = 1 / k, -1 / k
        weights[:] = values
    else:
        raise ValueError(f'Unknown book {settings.book!r}')
    return weights


def utility(q, settings):
    """Utility of net returns q: log(1 + q) or -exp(-eta q), as chosen in the settings."""
    q = np.asarray(q, dtype=float)
    if settings.utility == 'log':
        if np.any(q <= -1):
            raise ValueError('log utility needs net returns above -1')
        return np.log1p(q)
    if settings.utility == 'exp':
        return -np.exp(-settings.eta * q)
    raise ValueError(f'Unknown utility {settings.utility!r}')


def run(months, settings):
    """Roll through the preview: train on t-l..t-1, trade at t, record Q_t^(0), Q_t^(1) and Y_t."""
    calendar = sorted(m for m in months if settings.preview_start <= m <= settings.preview_end)
    if len(calendar) != settings.preview_months:
        raise ValueError('Missing months inside the preview window')

    # Previous weights of each model, for the turnover cost. Note that this state links
    # neighbouring dates, which the dependence analysis of Y_t must allow for.
    previous = {'x0': pd.Series(dtype=float), 'x1': pd.Series(dtype=float)}
    rows = []
    for i in range(settings.window, len(calendar)):
        train = [months[m] for m in calendar[i - settings.window:i]]
        now = months[calendar[i]]
        # A held stock without a next-month return (e.g. delisted) earns 0: we cannot drop it
        # in advance without using future information.
        realised = np.nan_to_num(now['ret'], nan=0.0)
        row = {'yyyymm': calendar[i], 'target_date': now['target_date'],
               'n_stocks': len(realised), 'n_missing_ret': int(np.isnan(now['ret']).sum())}
        for j, key in enumerate(['x0', 'x1']):
            intercept, coef, alpha = fit(train, key, settings)
            w = portfolio(intercept + now[key] @ coef, now['permno'], settings)
            # Trading cost on the change in holdings (previous weights, not drifted).
            turnover = w.sub(previous[key], fill_value=0.0).abs().sum()
            q = w.to_numpy() @ realised - settings.cost_bps / 1e4 * turnover
            row |= {f'q{j}': q, f'alpha{j}': alpha, f'turnover{j}': turnover}
            previous[key] = w
        rows.append(row)

    out = pd.DataFrame(rows)
    out['y'] = utility(out.q1.to_numpy(), settings) - utility(out.q0.to_numpy(), settings)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--synthetic', action='store_true', help='use data/synthetic instead of data/monthly')
    source = 'synthetic' if parser.parse_args().synthetic else 'monthly'
    settings = Settings()

    panel, baseline, additional = load_data(ROOT / source)
    # Part 0 data rule: drop the features too empty over the preview (features only, no returns).
    baseline, additional, dropped = select_features(panel, baseline, additional, settings)
    print(f'{len(panel):,} stock-months; {len(baseline)} baseline and {len(additional)} additional features',
          flush=True)
    if dropped:
        print(f'Dropped (coverage below {settings.min_feature_coverage:.0%} over the preview): '
              + ', '.join(f'{f} {c:.0%}' for f, c in dropped.items()))
    out = run(by_month(panel, baseline, additional, settings), settings)

    (ROOT / 'results').mkdir(exist_ok=True)
    path = ROOT / 'results' / f'y_series_{source}.csv'
    out.to_csv(path, index=False)
    meta = {'source': source, 'settings': settings.to_dict(), 'baseline': baseline, 'additional': additional,
            'dropped_features': dropped}
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    # Part 0 inference: main interval, robustness intervals and the reading grid, all fixed in advance.
    report = interval_report(out.y.to_numpy(), settings)
    report.to_csv(path.with_name(f'intervals_{source}.csv'), index=False)
    print(f'Saved {path.relative_to(ROOT.parent)} and intervals_{source}.csv: n = {len(out)} evaluation months',
          flush=True)
    print(f'Mean net return: Q0 {out.q0.mean():.4f}, Q1 {out.q1.mean():.4f} per month')
    print(f'Mean utility difference Y = {out.y.mean():.5f}, sd {out.y.std(ddof=1):.5f}')
    kind = 'one-sided lower bound' if settings.sided == 'lower' else 'CI'
    for row in report.itertuples():
        print(f'  {settings.confidence:.1%} {kind} {row.method:16s} ({row.role:10s}): '
              f'[{row.low:.5f}, {row.high:.5f}], width {row.width:.5f}, {row.sign}')
    print(f'Conclusion (Part 0 grid): {read_grid(report)}')


if __name__ == '__main__':
    main()
