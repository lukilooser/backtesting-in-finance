"""The whole US stock universe instead of the historical S&P 500 (tutors' suggestion after the final run).

Run: pixi run python scripts/download_universe.py [--min-price 5]
     (needs a WRDS login with CRSP access once; writes data/universe/, a folder like data/monthly/)

Why new data: data/monthly/raw/returns.parquet holds CRSP returns for the 1,869 stocks that were ever in the
S&P 500 only (its WRDS query filters on crsp.dsp500list_v2). The public Chen-Zimmermann predictors
(predictors.parquet, about 1.9 GB) already cover every US stock and are reused as they are.

Universe of month t: every CRSP common stock that passes the authors' share and exchange screen
(signal_eligible, the same SQL expression as download_monthly.py) with a price of at least min_price
dollars at the end of month t. The default of 5 dollars removes the penny stocks, whose quoted returns and
trading costs are far from the 10 basis points of the pipeline; --min-price 0 keeps every stock. The outcome
is the stock's CRSP total return of the next calendar month (missing if unobserved, as in data/monthly), and
the features are the same 'Price' (B) and 'Analyst' and 'Event' (Z) predictors as the final run; only those
columns are kept, to bound memory.

data/ is licensed (WRDS/CRSP): never commit it.
"""
import argparse
import json
from getpass import getpass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from download_monthly import (
    ADDITIONAL_GROUPS,
    BASELINE_GROUPS,
    END,
    KEY,
    REVISION,
    START,
    crsp_predictors,
    download,
)

ROOT = Path(__file__).resolve().parents[1] / 'data'
DATA = ROOT / 'universe'
RAW = DATA / 'raw'
SP500_RAW = ROOT / 'monthly' / 'raw'      # reuse its public files instead of downloading them again
ELIGIBLE = '''(sharetype='NS' AND securitytype='EQTY' AND securitysubtype='COM'
             AND ((usincflg='Y' AND issuertype IN ('ACOR','CORP'))
                  OR (usincflg='N' AND issuertype='CORP'))
             AND primaryexch IN ('N','A','Q') AND conditionaltype='RW'
             AND tradingstatusflg='A')'''


def fetch_all_returns(path):
    """Monthly CRSP returns, prices and shares of EVERY stock (no index filter), once."""
    if path.exists():
        return
    import wrds
    user = input('WRDS username: ').strip()
    password = getpass('WRDS password: ') if user else ''
    if not user or not password:
        raise SystemExit('A WRDS username and password are required.')
    db = wrds.Connection(autoconnect=False, wrds_username=user, wrds_password=password)
    db.connect()
    db.load_library_list()
    params = {'start': START, 'target_end': str((pd.Timestamp(END) + pd.offsets.MonthEnd(1)).date())}
    try:
        returns = db.raw_sql(f'''SELECT permno,yyyymm,mthcaldt AS date,mthret AS ret,mthprc AS price,shrout,
            {ELIGIBLE} AS signal_eligible
            FROM crsp.msf_v2 WHERE mthcaldt BETWEEN %(start)s AND %(target_end)s''', params=params)
        returns.to_parquet(path.with_suffix('.part'), index=False)
        path.with_suffix('.part').replace(path)
    finally:
        db.close()


def clean_returns(stock):
    stock = stock.copy()
    stock['date'] = pd.to_datetime(stock.date)
    stock['ret'] = pd.to_numeric(stock.ret)
    stock[['price', 'shrout']] = stock[['price', 'shrout']].apply(pd.to_numeric)
    stock['permno'], stock['yyyymm'] = stock.permno.astype(int), stock.yyyymm.astype(int)
    stock['signal_eligible'] = stock.signal_eligible.fillna(False).astype(bool)
    if stock.duplicated(KEY).any():
        raise ValueError('Duplicate CRSP stock/month records')
    return stock


def cohort_of(stock, min_price, start=START, end=END):
    """Stock-months of the universe: eligible common stocks priced at least min_price at the month end."""
    keep = stock.signal_eligible & (stock.price.abs() >= min_price) & stock.date.between(start, end)
    return stock.loc[keep, KEY + ['date']].reset_index(drop=True)


def attach_outcome(cohort, stock):
    """Next CALENDAR month's return of the same stock (missing if CRSP has none), and that month's last
    market date, exactly as download_monthly.main builds the S&P 500 panel."""
    calendar = stock.groupby('yyyymm', as_index=False).date.max()
    next_month = cohort.date.dt.to_period('M') + 1
    panel = cohort.assign(target_yyyymm=next_month.dt.year * 100 + next_month.dt.month)
    target_calendar = calendar.rename(columns={'yyyymm': 'target_yyyymm', 'date': 'target_date'})
    panel = panel.merge(target_calendar, on='target_yyyymm', how='left', validate='many_to_one')
    target = stock[['permno', 'yyyymm', 'ret']].rename(columns={'yyyymm': 'target_yyyymm', 'ret': 'target_ret_1m'})
    panel = panel.merge(target, on=['permno', 'target_yyyymm'], how='left', validate='one_to_one')
    return panel.drop(columns='target_yyyymm')


def feature_groups(doc, available):
    """{'baseline': [...], 'additional': [...], ...} from the authors' SignalDoc, as download_monthly does:
    `available` lists the columns in panel order (public predictors, then the CRSP ones), which sets the order."""
    predictors = doc[doc['Cat.Signal'].eq('Predictor')].set_index('Acronym')
    info = predictors.loc[[c for c in available if c in predictors.index]].reset_index()
    groups = info.groupby('Cat.Data').Acronym.agg(list).to_dict()
    baseline = [c for g in BASELINE_GROUPS for c in groups[g]]
    additional = [c for g in ADDITIONAL_GROUPS for c in groups[g]]
    return {'baseline_groups': BASELINE_GROUPS, 'additional_groups': ADDITIONAL_GROUPS, 'groups': groups,
            'baseline': baseline, 'additional': additional,
            'additional_by_group': {g: groups[g] for g in ADDITIONAL_GROUPS},
            'keys': KEY + ['date'], 'outcomes': ['target_date', 'target_ret_1m']}


def read_predictors(path, cohort, columns):
    """The chosen predictor columns of the cohort's stock-months, read in batches (the file is ~1.9 GB)."""
    wanted = cohort.permno.to_numpy(np.int64) * 1_000_000 + cohort.yyyymm.to_numpy(np.int64)
    source = pq.ParquetFile(path)
    names = [c for c in KEY + columns if c in source.schema_arrow.names]
    parts = []
    for batch in source.iter_batches(batch_size=200_000, columns=names):
        keys = (batch.column(0).to_numpy().astype(np.int64) * 1_000_000 + batch.column(1).to_numpy().astype(np.int64))
        table = pa.Table.from_batches([batch]).filter(pa.array(np.isin(keys, wanted)))
        if table.num_rows:
            parts.append(table.to_pandas())
    frame = pd.concat(parts, ignore_index=True)
    frame[KEY] = frame[KEY].astype(int)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--min-price', type=float, default=5.0, help='dollars at the month end (0 keeps all)')
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    settings = {'start': START, 'end': END, 'revision': REVISION, 'min_price': args.min_price}
    stamp = RAW / 'request.json'
    if stamp.exists() and json.loads(stamp.read_text()) != settings:
        raise ValueError('Cached sample differs: use a fresh data/universe folder.')
    stamp.write_text(json.dumps(settings, indent=2))

    fetch_all_returns(RAW / 'returns.parquet')
    stock = clean_returns(pd.read_parquet(RAW / 'returns.parquet'))
    cohort = cohort_of(stock, args.min_price)
    print(f'Whole universe (price >= {args.min_price:g} USD): {len(cohort):,} stock-months, '
          f'{cohort.permno.nunique():,} stocks', flush=True)
    panel = attach_outcome(cohort, stock)

    predictors = SP500_RAW / 'predictors.parquet'
    if not predictors.exists():
        import download_monthly
        download_monthly.RAW = RAW
        predictors = download('Firm Level Characteristics/Predictors.parquet', 'predictors.parquet')
    doc_path = SP500_RAW / 'SignalDoc.csv'
    doc = pd.read_csv(doc_path if doc_path.exists() else download('SignalDoc.csv', 'SignalDoc.csv'))
    crsp = crsp_predictors(stock)
    available = [c for c in pq.read_schema(predictors).names if c not in KEY] + [c for c in crsp if c not in KEY]
    groups = feature_groups(doc, available)
    columns = groups['baseline'] + groups['additional']
    public = [c for c in columns if c not in crsp.columns]
    panel = panel.merge(read_predictors(predictors, cohort, public), on=KEY, how='left', validate='one_to_one')
    panel = panel.merge(crsp, on=KEY, how='left', validate='one_to_one')
    panel[columns] = panel[columns].astype('float32')
    panel = panel[KEY + ['date', 'target_date', 'target_ret_1m'] + columns]
    panel = panel.sort_values(['date', 'permno']).reset_index(drop=True)
    assert not panel.duplicated(KEY).any()

    (DATA / 'feature_groups.json').write_text(json.dumps(groups, indent=2))
    panel.to_parquet(DATA / 'panel.part', index=False)
    (DATA / 'panel.part').replace(DATA / 'panel.parquet')
    print(f'Saved data/universe/panel.parquet: {len(panel):,} rows; {len(groups["baseline"])} baseline and '
          f'{len(groups["additional"])} additional features; {panel.target_ret_1m.isna().sum():,} '
          'unobserved next-month returns kept as missing', flush=True)


if __name__ == '__main__':
    main()
