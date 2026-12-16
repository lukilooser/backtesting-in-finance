"""Ready-made Chen–Zimmermann monthly predictors for historical S&P 500 stocks.

Run: pixi run python scripts/download_monthly.py. Public features plus three CRSP-only predictors.
Choose baseline/additional lists of the authors' Cat.Data groups below.
"""
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

START, END = '1963-01-01', '2025-12-31'
BASELINE_GROUPS = ['Price']
ADDITIONAL_GROUPS = ['Analyst', 'Event']
# Pinned to an exact public revision of the October 2026 release, for reproducibility.
REVISION = 'dd1054254c4501776432caa6d7ce5ecd9586f6a9'
SOURCE = f'https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/{REVISION}/'
DATA = Path(__file__).resolve().parents[1] / 'data' / 'monthly'
RAW = DATA / 'raw'
KEY = ['permno', 'yyyymm']


def download(name, filename):
    """Reuse downloads; an interrupted transfer never replaces a complete file."""
    path = RAW / filename
    if not path.exists():
        with requests.get(SOURCE + quote(name, safe='/'), stream=True, timeout=(30, 180)) as r:
            r.raise_for_status()
            with path.with_suffix('.part').open('wb') as f:
                for chunk in r.iter_content(2**20):
                    f.write(chunk)
        path.with_suffix('.part').replace(path)
    return path


def fetch_wrds():
    """Fetch dated index membership and original monthly CRSP total returns."""
    returns_path = RAW / 'returns.parquet'
    required = {'price', 'shrout', 'signal_eligible'}
    if ((RAW / 'members.parquet').exists() and returns_path.exists()
            and required.issubset(pq.read_schema(returns_path).names)):
        return
    from getpass import getpass

    import wrds
    wrds_user = input('WRDS username: ').strip()
    wrds_pass = getpass('WRDS password: ') if wrds_user else ''
    if not wrds_user or not wrds_pass:
        raise SystemExit('A WRDS username and password are required.')
    db = wrds.Connection(autoconnect=False, wrds_username=wrds_user, wrds_password=wrds_pass)
    db.connect()
    db.load_library_list()
    params = {'start': START, 'end': END,
              'target_end': str((pd.Timestamp(END) + pd.offsets.MonthEnd(1)).date())}
    try:
        members = db.raw_sql('''SELECT permno,mbrstartdt AS start,mbrenddt AS end
            FROM crsp.dsp500list_v2 WHERE mbrstartdt<=%(end)s AND mbrenddt>=%(start)s''', params=params)
        params['ids'] = members.permno.astype(int).unique().tolist()
        returns = db.raw_sql('''SELECT permno,yyyymm,mthcaldt AS date,mthret AS ret,
            mthprc AS price,shrout,
            (sharetype='NS' AND securitytype='EQTY' AND securitysubtype='COM'
             AND ((usincflg='Y' AND issuertype IN ('ACOR','CORP'))
                  OR (usincflg='N' AND issuertype='CORP'))
             AND primaryexch IN ('N','A','Q') AND conditionaltype='RW'
             AND tradingstatusflg='A') AS signal_eligible
            FROM crsp.msf_v2 WHERE permno=ANY(%(ids)s)
            AND mthcaldt BETWEEN %(start)s AND %(target_end)s''', params=params)
        for name, frame in [('members', members), ('returns', returns)]:
            frame.to_parquet(RAW / f'{name}.part', index=False)
            (RAW / f'{name}.part').replace(RAW / f'{name}.parquet')
    finally:
        db.close()


def crsp_predictors(stock):
    """Authors' v2.1.0 Price/Size/STreversal formulas and share/exchange screen.

    CRSP shrout is thousands of shares; Size uses market equity in millions USD.
    Their STreversal code replaces missing current-month returns with zero.
    This convention affects this predictor only, never the outcome.
    """
    s = stock.loc[stock.signal_eligible.fillna(False)].copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        s['Price'] = np.log(s.price.abs())
        s['Size'] = np.log(s.price.abs() * s.shrout / 1000)
    s['STreversal'] = s.ret.fillna(0)
    return s[KEY + ['Price', 'Size', 'STreversal']]


def characteristics(cohort):
    """Keep only eligible stock/month keys while reading the public file in batches.

    This bounds memory use: the full US predictor file is about 1.93 GB.
    Features are copied as supplied, without applying literature-based signs.
    """
    path = RAW / 'sp500_characteristics.parquet'
    if not path.exists():
        source = pq.ParquetFile(download('Firm Level Characteristics/Predictors.parquet', 'predictors.parquet'))
        eligible = pd.MultiIndex.from_frame(cohort[KEY])
        writer = pq.ParquetWriter(path.with_suffix('.part'), source.schema_arrow)
        try:
            for batch in source.iter_batches(batch_size=100000):
                keys = pd.MultiIndex.from_arrays([batch.column(batch.schema.get_field_index(c)).to_numpy()
                                                  for c in KEY])
                table = pa.Table.from_batches([batch]).filter(pa.array(keys.isin(eligible)))
                if table.num_rows:
                    writer.write_table(table)
        finally:
            writer.close()
            source.close()
        path.with_suffix('.part').replace(path)
    # Arrow-backed columns avoid pandas copying a large contiguous numeric block.
    return pd.read_parquet(path, dtype_backend='pyarrow')


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    settings = {'start': START, 'end': END, 'revision': REVISION}
    stamp = RAW / 'request.json'
    if stamp.exists() and json.loads(stamp.read_text()) != settings:
        raise ValueError('Cached sample/release differs: use a fresh data/monthly folder.')
    stamp.write_text(json.dumps(settings, indent=2))
    fetch_wrds()
    members = pd.read_parquet(RAW / 'members.parquet')
    stock = pd.read_parquet(RAW / 'returns.parquet')
    for c in ['start', 'end']:
        members[c] = pd.to_datetime(members[c])
    stock['date'] = pd.to_datetime(stock.date)
    stock['ret'] = pd.to_numeric(stock.ret)
    stock[['price', 'shrout']] = stock[['price', 'shrout']].apply(pd.to_numeric)
    stock['permno'], stock['yyyymm'] = stock.permno.astype(int), stock.yyyymm.astype(int)
    if stock.duplicated(KEY).any():
        raise ValueError('Duplicate CRSP stock/month records')

    # Index membership is checked at the actual last market date of each month.
    # Form the universe independently of missing features or missing outcomes.
    calendar = stock.groupby('yyyymm', as_index=False).date.max()
    cohort = members.merge(calendar, how='cross')
    cohort = cohort[cohort.date.between(cohort.start, cohort.end) & cohort.date.between(START, END)]
    cohort = cohort[KEY + ['date']].drop_duplicates(KEY)
    cohort['permno'] = cohort.permno.astype(int)
    print(f'Historical S&P 500 universe: {len(cohort):,} stock-months', flush=True)

    # Source signals are dated at month-end; the outcome is the NEXT calendar month.
    # Match that exact month, not the next available observation for a stock.
    next_month = cohort.date.dt.to_period('M') + 1
    cohort['target_yyyymm'] = next_month.dt.year * 100 + next_month.dt.month
    target_calendar = calendar.rename(columns={'yyyymm': 'target_yyyymm', 'date': 'target_date'})
    panel = cohort.merge(target_calendar, on='target_yyyymm', how='left', validate='many_to_one')
    target = stock[['permno', 'yyyymm', 'ret']].rename(
        columns={'yyyymm': 'target_yyyymm', 'ret': 'target_ret_1m'})
    panel = panel.merge(target, on=['permno', 'target_yyyymm'], how='left', validate='one_to_one')
    panel = panel.drop(columns='target_yyyymm')
    panel = panel.merge(characteristics(cohort), on=KEY, how='left', validate='one_to_one')
    panel = panel.merge(crsp_predictors(stock), on=KEY, how='left', validate='one_to_one')

    # Keep every predictor in the table; selected groups define X and Z only.
    doc = pd.read_csv(download('SignalDoc.csv', 'SignalDoc.csv'))
    features = [c for c in panel if c not in KEY + ['date', 'target_date', 'target_ret_1m']]
    info = doc[doc['Cat.Signal'].eq('Predictor')].set_index('Acronym').loc[features].reset_index()
    groups = info.groupby('Cat.Data').Acronym.agg(list).to_dict()
    selected = BASELINE_GROUPS + ADDITIONAL_GROUPS
    if not BASELINE_GROUPS or not ADDITIONAL_GROUPS or not set(selected).issubset(groups):
        raise ValueError(f'Choose nonempty baseline/additional lists from {sorted(groups)}')
    if len(selected) != len(set(selected)):
        raise ValueError('Baseline/additional groups must be disjoint, without duplicates')
    baseline = [c for g in BASELINE_GROUPS for c in groups[g]]
    additional = [c for g in ADDITIONAL_GROUPS for c in groups[g]]
    partition = {'baseline_groups': BASELINE_GROUPS, 'additional_groups': ADDITIONAL_GROUPS,
                 'groups': groups, 'baseline': baseline, 'additional': additional,
                 'additional_by_group': {g: groups[g] for g in ADDITIONAL_GROUPS},
                 'unused': [c for c in features if c not in baseline + additional],
                 'keys': KEY + ['date'], 'outcomes': ['target_date', 'target_ret_1m']}
    info['fraction_available'] = [float(panel[c].notna().mean()) for c in info.Acronym]
    info.to_csv(DATA / 'features.csv', index=False)
    (DATA / 'feature_groups.json').write_text(json.dumps(partition, indent=2))
    panel = panel.sort_values(['date', 'permno']).reset_index(drop=True)
    assert not panel.duplicated(KEY).any()
    assert panel.target_date.dropna().gt(panel.loc[panel.target_date.notna(), 'date']).all()
    panel.to_parquet(DATA / 'panel.part', index=False)
    (DATA / 'panel.part').replace(DATA / 'panel.parquet')
    print(f'Saved data/monthly/panel.parquet: {len(panel):,} rows, {len(features)} predictors; '
          f'{len(baseline)} baseline, {len(additional)} additional', flush=True)
    print(f'Unobserved next-month returns retained as missing: {panel.target_ret_1m.isna().sum():,}', flush=True)


if __name__ == '__main__':
    main()
