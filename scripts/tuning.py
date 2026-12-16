"""Checks of the setup on real data: why does Z not help? (plan and results in report/tuning.md)

Run: pixi run python scripts/tuning.py            (every experiment, data/results/tuning/)
     pixi run python scripts/tuning.py E1 E4      (only some)

E1 positive control   B = Size, Z = next month's excess return + noise, correlation c in LEAK_CORRS
E2 known signals      B = Size, Z = KNOWN (7 classic price signals)
E3 negative control   B = Price (final run), Z = as many pure-noise features as the real Z
E4 information        monthly rank IC of every B and Z feature with next month's excess return
E5 to E11             follow-ups planned in report/tuning.md: earlier periods (E5, E6), costs and weighting
                      (E7), a grid of 6 books x 3 periods (E8), and larger universes (E10, E11)

Never touches data/results/final/: the official conclusion stays that of the final run.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pipeline
from config import Settings
from inference import ewc_ci
from pipeline import by_month, load_data, run, select_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'tuning'
LEAK_CORRS = (0.01, 0.02, 0.05)
KNOWN = ['Mom12m', 'STreversal', 'LRreversal', 'IdioVol3F', 'Beta', 'MaxRet', 'High52']
SEED = 0


def excess_return(panel):
    """Next month's return minus the month's cross-sectional mean (the ridge's training target)."""
    return panel.target_ret_1m - panel.groupby('yyyymm').target_ret_1m.transform('mean')


def leak_feature(panel, corr, rng):
    """Excess return scaled to unit variance per month plus noise, so that corr(feature, return) = corr."""
    r = excess_return(panel)
    r = r / r.groupby(panel.yyyymm).transform('std')
    noise = np.sqrt(1 / corr ** 2 - 1)
    return r + noise * rng.standard_normal(len(panel))   # missing return -> missing feature


def summary(out, settings):
    """One row: mean Y_t, one-sided 90% EWC lower bound, both books and the ridge penalty at the grid's top."""
    y = out.y.to_numpy()
    ci = ewc_ci(y, df=settings.ewc_terms, level=settings.confidence, sided=settings.sided)
    top = max(settings.alphas)
    sharpe = lambda q: float(np.sqrt(12) * q.mean() / q.std())
    return {'n': len(y), 'mean_y': float(y.mean()), 'sd_y': float(y.std(ddof=1)), 'ewc_low': float(ci.low),
            'bound_above_0': bool(ci.low > 0), 'q0': float(out.q0.mean()), 'q1': float(out.q1.mean()),
            'sharpe0': sharpe(out.q0), 'sharpe1': sharpe(out.q1), 'turnover0': float(out.turnover0.mean()),
            'turnover1': float(out.turnover1.mean()), 'alpha0_at_top': float((out.alpha0 == top).mean()),
            'alpha1_at_top': float((out.alpha1 == top).mean())}


def experiment(panel, baseline, additional, settings, name):
    """Y_t of B vs B + Z through the final-run pipeline (coverage rule included); saves the series."""
    b, z, dropped = select_features(panel, baseline, additional, settings)
    started = time.time()
    out = run(by_month(panel[['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + b + z], b, z), settings)
    out.to_csv(OUT / f'{name}.csv', index=False)
    row = {'experiment': name, 'n_b': len(b), 'n_z': len(z), 'dropped': len(dropped)} | summary(out, settings)
    print(f'{name:12s} B {len(b):2d}, Z {len(z):2d}: mean Y {row["mean_y"]:+.5f}, EWC bound {row["ewc_low"]:+.5f}'
          f' ({time.time() - started:.0f} s)', flush=True)
    return row


def information(panel, features, settings, start=200501, end=None):
    """Monthly Spearman IC of each feature with the excess return, formation months start..end
    (default: the evaluation months of the final run)."""
    end = settings.preview_end if end is None else end
    sub = panel[(panel.yyyymm >= start) & (panel.yyyymm <= end)].copy()
    sub['excess'] = excess_return(sub)
    rows = []
    for f in features:
        # Spearman = Pearson correlation of the within-month ranks (no scipy in the environment).
        d = sub[['yyyymm', f, 'excess']].dropna()
        d = d[d.groupby('yyyymm').yyyymm.transform('size') >= 20]
        ranks = d.groupby('yyyymm')[[f, 'excess']].rank()
        ranks['yyyymm'] = d.yyyymm
        if ranks.empty:   # feature never present in 20 stocks of a month (e.g. ChNAnalyst)
            rows.append({'feature': f, 'months': 0, 'coverage': float(sub[f].notna().mean()),
                         'mean_ic': np.nan, 't_naive': np.nan})
            continue
        ic =ranks.groupby('yyyymm').apply(lambda m, f=f: m[f].corr(m.excess)).dropna()
        rows.append({'feature': f, 'months': len(ic), 'coverage': float(sub[f].notna().mean()),
                     'mean_ic': float(ic.mean()), 't_naive': float(ic.mean() / ic.std() * np.sqrt(len(ic)))})
    return pd.DataFrame(rows)


def main():
    chosen = set(sys.argv[1:]) or {'E1', 'E2', 'E3', 'E4'}
    settings = Settings()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = json.loads((ROOT / 'data' / 'monthly' / 'feature_groups.json').read_text())
    panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
    rng = np.random.default_rng(SEED)
    rows = []
    if 'E1' in chosen:
        for c in LEAK_CORRS:
            col = f'leak_{c}'
            panel[col] = leak_feature(panel, c, rng)
            rows.append(experiment(panel, ['Size'], [col], settings, f'E1_c{c}'))
    if 'E2' in chosen:
        rows.append(experiment(panel, ['Size'], KNOWN, settings, 'E2_known'))
    if 'E3' in chosen:
        noise = [f'noise_{i}' for i in range(len(additional))]
        panel[noise] = rng.standard_normal((len(panel), len(noise)))
        rows.append(experiment(panel, baseline, noise, settings, 'E3_noise'))
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / 'summary.csv', index=False)
        print(table[['experiment', 'n_b', 'n_z', 'mean_y', 'ewc_low', 'q0', 'q1', 'turnover1',
                     'alpha1_at_top']].round(5).to_string(index=False))
    if 'E4' in chosen:
        group_of = {f: 'B' for f in baseline} | {f: f'Z {g}' for g, fs in groups['additional_by_group'].items()
                                                  for f in fs}
        ic = information(panel, baseline + additional, settings)
        ic.insert(1, 'group', ic.feature.map(group_of))
        ic.to_csv(OUT / 'information.csv', index=False)
        print('\nMean rank IC by group (|t| > 2 counted):')
        print(ic.groupby('group').agg(features=('feature', 'size'), mean_ic=('mean_ic', 'mean'),
                                      mean_abs_ic=('mean_ic', lambda s: s.abs().mean()),
                                      significant=('t_naive', lambda s: int((s.abs() > 2).sum()))).round(4))
    if 'E5' in chosen:
        signals = ['Size'] + KNOWN
        early = information(panel, signals, settings, start=197501, end=200412).set_index('feature')
        late = information(panel, signals, settings).set_index('feature')
        both = pd.DataFrame({'ic_1975_2004': early.mean_ic, 't_1975_2004': early.t_naive,
                             'ic_2005_2019': late.mean_ic, 't_2005_2019': late.t_naive})
        both.to_csv(OUT / 'E5a_information.csv')
        print('\nE5a: rank IC of the classic signals, before and after 2005:')
        print(both.round(4).to_string())
        early_settings = replace(settings, preview_start=198001, preview_end=199912)
        table = pd.DataFrame([experiment(panel, ['Size'], KNOWN, early_settings, 'E5b_known_1980_1999')])
        table.to_csv(OUT / 'E5b_summary.csv', index=False)
        print(table[['experiment', 'mean_y', 'ewc_low', 'q0', 'q1', 'sharpe0', 'sharpe1']].round(5).to_string(index=False))
    if 'E6' in chosen:
        early_settings = replace(settings, preview_start=198501, preview_end=200412)
        _, _, dropped = select_features(panel, baseline, additional, early_settings)
        print(f'E6 coverage rule on 1985-2004 drops: {dropped}')
        row = experiment(panel, baseline, additional, early_settings, 'E6_main_1990_2004')
        y = pd.read_csv(OUT / 'E6_main_1990_2004.csv').y.to_numpy()
        half = len(y) // 2
        for name, part in (('earlier', y[:half]), ('later', y[half:])):
            row[f'mean_y_{name}'] = float(part.mean())
        pd.DataFrame([row]).to_csv(OUT / 'E6_summary.csv', index=False)
        print(pd.Series(row).to_string())
    if 'E7' in chosen:
        rows = []
        # E7a: no costs, from the saved series (gross return = net + cost * turnover).
        saved = {'2005-2019': ROOT / 'data' / 'results' / 'final' / 'y_series.csv',
                 '1990-2004': OUT / 'E6_main_1990_2004.csv'}
        for period, path in saved.items():
            out = pd.read_csv(path)
            for j in (0, 1):
                out[f'q{j}'] = out[f'q{j}'] + settings.cost_bps / 1e4 * out[f'turnover{j}']
            out['y'] = np.log1p(out.q1) - np.log1p(out.q0)
            rows.append({'experiment': f'E7a_rank_nocost_{period}'} | summary(out, settings))
        # E7b: decile long-short, with and without costs, both periods.
        pipeline.portfolio = decile_portfolio
        periods = {'2005-2019': settings, '1990-2004': replace(settings, preview_start=198501, preview_end=200412)}
        for period, s in periods.items():
            for cost in (s.cost_bps, 0.0):
                name = f'E7b_decile_{"cost" if cost else "nocost"}_{period}'
                rows.append(experiment(panel, baseline, additional, replace(s, cost_bps=cost), name))
        pipeline.portfolio = rank_portfolio
        table = pd.DataFrame(rows)
        table.to_csv(OUT / 'E7_summary.csv', index=False)
        print(table[['experiment', 'mean_y', 'sd_y', 'ewc_low', 'q0', 'q1', 'sharpe0', 'sharpe1',
                     'turnover0', 'turnover1']].round(5).to_string(index=False))
    if 'E8' in chosen:
        grid(panel, baseline, additional, settings)
    if 'E10' in chosen:
        universe(settings)
    if 'E11' in chosen:
        universe(settings, nyse20=True)
        print('Market (French Mkt-RF) annualised Sharpe ratio:', market_sharpe())
    print(f'Saved in {OUT}')


PERIODS = {'1990-2004': (198501, 200412), '2005-2019': (200001, 201912), '1990-2019': (198501, 201912)}
WEIGHTINGS = {'rank': None, 'ew10': (0.10, False), 'ew20': (0.20, False), 'ew30': (0.30, False),
              'vw10': (0.10, True), 'vw30': (0.30, True)}
MCAP = {}   # id(permno array of a month) -> market caps, for the value-weighted portfolios


def sorted_portfolio(share, value):
    """Long-short on the top / bottom `share` of predictions, equal or market-cap weighted, +1 / -1 a side."""
    def weights(prediction, permno):
        n = len(prediction)
        k = max(1, round(share * n))
        order = np.argsort(prediction)
        cap = MCAP[id(permno)] if value else np.ones(n)
        w = np.zeros(n)
        long, short = order[-k:], order[:k]
        w[long] = cap[long] / cap[long].sum()
        w[short] = -cap[short] / cap[short].sum()
        return pd.Series(w, index=permno)
    return weights


def grid(panel, baseline, additional, settings):
    """E8: every weighting x period; each cell saved as soon as it is done (rerun skips finished cells)."""
    from feature_splits import holm, one_sided_p_value
    size = panel.Size.astype(float)
    panel = panel.assign(mcap=np.exp(size.fillna(size.groupby(panel.yyyymm).transform('median'))))
    rows = []
    for period, (start, end) in PERIODS.items():
        s = replace(settings, preview_start=start, preview_end=end)
        b, z, _ = select_features(panel, baseline, additional, s)
        months = None
        for weighting, spec in WEIGHTINGS.items():
            name = f'E8_{weighting}_{period}'
            path = OUT / f'{name}.csv'
            if not path.exists():
                if months is None:
                    keep = panel[(panel.yyyymm >= start) & (panel.yyyymm <= end)]
                    months = by_month(keep[['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + b + z], b, z)
                    caps = keep.groupby('yyyymm').mcap
                    MCAP.clear()
                    MCAP.update({id(months[m]['permno']): caps.get_group(m).to_numpy() for m in months})
                pipeline.portfolio = rank_portfolio if spec is None else sorted_portfolio(*spec)
                started = time.time()
                run(months, s).to_csv(path, index=False)
                pipeline.portfolio = rank_portfolio
                print(f'{name}: {time.time() - started:.0f} s', flush=True)
            out = pd.read_csv(path)
            rows.append({'weighting': weighting, 'period': period, 'p_value': one_sided_p_value(out.y.to_numpy(), s.ewc_terms)}
                        | summary(out, s))
    table = pd.DataFrame(rows)
    rejected = holm(dict(zip(table.weighting + ' ' + table.period, table.p_value)))
    table['holm_value'] = (table.weighting + ' ' + table.period).map(rejected)
    table.to_csv(OUT / 'E8_summary.csv', index=False)
    print(table[['weighting', 'period', 'n', 'mean_y', 'sd_y', 'ewc_low', 'p_value', 'holm_value', 'q0', 'q1',
                 'sharpe0', 'sharpe1']].round(5).to_string(index=False))


FRENCH = ROOT / 'data' / 'external' / 'french'


def nyse_cutoff(percentile=20):
    """Monthly NYSE market-cap percentile in $ million (Kenneth French, ME_Breakpoints.csv), by yyyymm."""
    rows = []
    for line in (FRENCH / 'ME_Breakpoints.csv').read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if parts and parts[0].isdigit() and len(parts[0]) == 6:
            rows.append((int(parts[0]), float(parts[1 + percentile // 5])))   # date, count, 5%, 10%, ...
    return pd.Series(dict(rows))


def market_sharpe():
    """Annualised Sharpe ratio of the market excess return (French Mkt-RF) over each evaluation period."""
    table = pd.read_csv(FRENCH / 'F-F_Research_Data_Factors.csv', skiprows=3, index_col=0)
    table.index = table.index.astype(str).str.strip()
    monthly = table[table.index.str.len() == 6].astype(float)
    monthly.index = monthly.index.astype(int)
    out = {}
    for period, (start, end) in {'2005-2019': (200502, 202001), '1990-2019': (199002, 202001)}.items():
        m = monthly.loc[start:end, 'Mkt-RF'] / 100      # returns of the target months t+1
        out[period] = float(np.sqrt(12) * m.mean() / m.std())
    return out


def universe(settings, nyse20=False):
    """E10: the official B and Z on every US stock priced >= $5 (data/universe, download_universe.py).
    E11 (nyse20=True): only stocks above the month's NYSE 20th-percentile market cap."""
    from feature_splits import one_sided_p_value
    groups = json.loads((ROOT / 'data' / 'universe' / 'feature_groups.json').read_text())
    panel, baseline, additional = load_data(ROOT / 'data' / 'universe')
    tag = 'E11' if nyse20 else 'E10'
    if nyse20:
        cutoff = panel.yyyymm.map(nyse_cutoff(20))
        panel = panel[panel.Size.astype(float) >= np.log(cutoff)].reset_index(drop=True)
        print(f'NYSE 20th-percentile filter: {len(panel):,} stock-months left', flush=True)
    rows = []
    for name, (start, end) in {f'{tag}a_universe_2005-2019': (200001, 201912),
                               f'{tag}b_universe_1990-2019': (198501, 201912)}.items():
        s = replace(settings, preview_start=start, preview_end=end)
        keep = panel[(panel.yyyymm >= start) & (panel.yyyymm <= end)]
        row = experiment(keep, baseline, additional, s, name)
        out = pd.read_csv(OUT / f'{name}.csv')
        rows.append(row | {'p_value': one_sided_p_value(out.y.to_numpy(), s.ewc_terms),
                           'stocks_per_month': float(out.n_stocks.mean())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f'{tag}_summary.csv', index=False)
    print(table[['experiment', 'n_b', 'n_z', 'stocks_per_month', 'mean_y', 'sd_y', 'ewc_low', 'p_value', 'q0', 'q1',
                 'sharpe0', 'sharpe1', 'turnover0', 'turnover1', 'alpha1_at_top']].round(5).to_string(index=False))
    group_of = {f: 'B' for f in baseline} | {f: f'Z {g}' for g, fs in groups['additional_by_group'].items()
                                              for f in fs}
    ic = information(panel, baseline + additional, settings)
    ic.insert(1, 'group', ic.feature.map(group_of))
    ic.to_csv(OUT / f'{tag}c_information.csv', index=False)
    print(f'\n{tag}c: mean rank IC by group (|t| > 2 counted):')
    print(ic.groupby('group').agg(features=('feature', 'size'), mean_ic=('mean_ic', 'mean'),
                                  mean_abs_ic=('mean_ic', lambda s: s.abs().mean()),
                                  significant=('t_naive', lambda s: int((s.abs() > 2).sum()))).round(4))
    print(ic[ic.group != 'B'].sort_values('t_naive').round(4).to_string(index=False))


rank_portfolio = pipeline.portfolio


def decile_portfolio(prediction, permno, share=0.10):
    """Equal-weighted long-short: +1 spread over the top `share` of predictions, -1 over the bottom."""
    n = len(prediction)
    k = max(1, round(share * n))
    order = np.argsort(prediction)
    w = np.zeros(n)
    w[order[-k:]] = 1 / k
    w[order[:k]] = -1 / k
    return pd.Series(w, index=permno)


if __name__ == '__main__':
    main()
