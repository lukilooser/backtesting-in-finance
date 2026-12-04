"""Whole-universe panel builder (scripts/download_universe.py), on tiny made-up CRSP frames (no WRDS)."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from download_universe import (
    attach_outcome,
    clean_returns,
    cohort_of,
    feature_groups,
    read_predictors,
)


def stock_frame():
    rows = []
    for permno, price, eligible in [(1, 20.0, True), (2, -3.0, True), (3, 50.0, False)]:
        for yyyymm, date, ret in [(200001, '2000-01-31', 0.01), (200002, '2000-02-29', 0.02), (200003, '2000-03-31', None)]:
            rows.append({'permno': permno, 'yyyymm': yyyymm, 'date': date, 'ret': ret, 'price': price, 'shrout': 100,
                         'signal_eligible': eligible})
    return clean_returns(pd.DataFrame(rows))


def test_cohort_keeps_eligible_stocks_above_the_price_floor():
    stock = stock_frame()
    assert set(cohort_of(stock, 5.0).permno) == {1}               # 2 is a penny stock (|-3| < 5), 3 not eligible
    assert set(cohort_of(stock, 0.0).permno) == {1, 2}
    assert set(cohort_of(stock, 5.0, end='2000-02-29').yyyymm) == {200001, 200002}


def test_outcome_is_the_next_calendar_month_return():
    stock = stock_frame()
    panel = attach_outcome(cohort_of(stock, 0.0), stock).set_index(['permno', 'yyyymm'])
    assert panel.loc[(1, 200001), 'target_ret_1m'] == 0.02
    assert np.isnan(panel.loc[(1, 200002), 'target_ret_1m'])     # March return unobserved: kept as missing
    assert panel.loc[(1, 200001), 'target_date'] == pd.Timestamp('2000-02-29')
    assert np.isnan(panel.loc[(1, 200003), 'target_ret_1m'])     # April not in CRSP: missing, not dropped


def test_feature_groups_follow_the_panel_order_and_the_authors_groups():
    doc = pd.DataFrame({'Acronym': ['Mom12m', 'FEPS', 'Size', 'Spinoff', 'Junk'],
                        'Cat.Signal': ['Predictor', 'Predictor', 'Predictor', 'Predictor', 'Placebo'],
                        'Cat.Data': ['Price', 'Analyst', 'Price', 'Event', 'Price']})
    groups = feature_groups(doc, ['FEPS', 'Spinoff', 'Junk', 'Mom12m', 'Size'])
    assert groups['baseline'] == ['Mom12m', 'Size'] and groups['additional'] == ['FEPS', 'Spinoff']
    assert groups['additional_by_group'] == {'Analyst': ['FEPS'], 'Event': ['Spinoff']}


def test_read_predictors_keeps_the_cohort_rows_and_columns(tmp_path):
    frame = pd.DataFrame({'permno': [1, 1, 2, 3], 'yyyymm': [200001, 200002, 200001, 200001],
                          'FEPS': [0.1, 0.2, 0.3, 0.4], 'Other': [9.0, 9.0, 9.0, 9.0]})
    path = tmp_path / 'predictors.parquet'
    pq.write_table(pa.Table.from_pandas(frame), path, row_group_size=2)
    cohort = pd.DataFrame({'permno': [1, 3], 'yyyymm': [200002, 200001]})
    out = read_predictors(path, cohort, ['FEPS', 'NotInFile'])
    assert out.sort_values('permno').FEPS.tolist() == [0.2, 0.4] and list(out.columns) == ['permno', 'yyyymm', 'FEPS']
