"""Synthetic stock panel with the same columns as data/monthly, where the value of Z is controlled.

Run: pixi run python scripts/synthetic.py [--seed 0]   ->  data/synthetic/ (then pipeline.py --synthetic)
In code: panel, baseline, additional = simulate_panel(PanelParams(signal_scale=0.0), seed=3)

Model (row yyyymm = t holds features known at the end of t and the return of t+1):
    x_{i,t,k}   = rho x_{i,t-1,k} + sqrt(1 - rho^2) e_{i,t,k}        features, stationary N(0, 1)
    m_{t+1}     = mu + phi (m_t - mu) + sigma_{t+1} eta_{t+1}         market return, two volatility regimes
    r_{i,t+1}   = beta_i m_{t+1} + sum_k lambda_{k,t} x_{i,t,k} + s_idio xi_{i,t+1}
    lambda_{k,t} = lambda_k for baseline features and lambda_k (1 + s u_t + g v_t) for additional ones, where
    u_t = rho_s u_{t-1} + sqrt(1 - rho_s^2) nu_t is stationary N(0, 1): the payoff of Z varies over time
    with persistence rho_s = signal_ar and relative sd s = signal_vol (0: constant loadings), and
    v_t = (1{volatile in t+1} - p_volatile) / sqrt(p_volatile (1 - p_volatile)) is the standardised
    regime of the market: with g = signal_regime > 0, Z pays more in volatile months. Unlike u_t, the
    regime can be seen in baseline data (the size of market moves), so outside data can predict Y_t.
Additional feature k is correlated with baseline feature (k mod n_baseline) with correlation corr_zb.
With corr_zb_nonlinear = c, it is then replaced by c h(b) + sqrt(1 - c^2) z, where b is that baseline
feature and h(b) = (b^2 - 1) / sqrt(2): z keeps mean 0 and variance 1 and stays uncorrelated with b,
so B predicts Z only through a non-linear model (Part 4: imputing Z from B with a neural network).
The defaults reproduce the design in report/notes.tex (Section "Synthetic panel").
"""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data' / 'synthetic'
# Simple returns cannot fall below -100%; heavy-tailed shocks are floored here.
RETURN_FLOOR = -0.99


@dataclass(frozen=True)
class PanelParams:
    # Size of the panel: formation months start..end (yyyymm, inclusive).
    n_stocks: int = 300
    start: int = 199501
    end: int = 202412
    n_baseline: int = 5
    n_additional: int = 8

    # Features: AR(1) persistence; corr(z_k, b_{k mod n_baseline}); share of missing additional values.
    feature_ar: float = 0.9
    corr_zb: float = 0.0
    # Non-linear link (see the model above): 0 leaves every panel unchanged bit for bit.
    corr_zb_nonlinear: float = 0.0
    missing_additional: float = 0.15

    # Return loadings of the first features (the remaining ones are zero, i.e. pure noise).
    # signal_scale multiplies the additional loadings: 0 gives the "useless data" null.
    baseline_loadings: tuple = (0.003, -0.002)
    additional_loadings: tuple = (0.004, 0.003)
    signal_scale: float = 1.0
    # Time-varying payoff of Z (see the model above). It is what makes Y_t autocorrelated: the
    # market and its regimes are hedged by the long-short books. signal_vol > 1 lets the sign flip.
    signal_vol: float = 0.0
    signal_ar: float = 0.9
    # Regime-dependent payoff of Z (g above): observable through market volatility, which is what
    # Part 4's outside-data methods can use. 0 leaves every panel unchanged bit for bit.
    signal_regime: float = 0.0

    # Market return: mean, AR(1) coefficient, and a two-state volatility regime chain.
    # The volatile state has stationary probability p_volatile and stays with probability
    # volatile_stay; volatile_stay = p_volatile makes the regimes i.i.d. (the notes' design).
    market_mean: float = 0.006
    market_ar: float = 0.0
    calm_vol: float = 0.035
    volatile_vol: float = 0.07
    p_volatile: float = 0.2
    volatile_stay: float = 0.2

    # Stocks: market betas ~ U(beta_low, beta_high); idiosyncratic volatility.
    beta_low: float = 0.6
    beta_high: float = 1.4
    idio_vol: float = 0.07

    # Student-t degrees of freedom for market and idiosyncratic shocks (scaled to unit variance);
    # None gives normal shocks. Finite 4 + delta moments need tail_df > 4.
    tail_df: float | None = None

    def __post_init__(self):
        for name in ('start', 'end'):
            if not 1 <= getattr(self, name) % 100 <= 12:
                raise ValueError(f'{name} must be yyyymm, got {getattr(self, name)}')
        if self.end < self.start:
            raise ValueError('end is before start')
        if min(self.n_stocks, self.n_baseline, self.n_additional) < 1:
            raise ValueError('n_stocks, n_baseline and n_additional must be at least 1')
        if len(self.baseline_loadings) > self.n_baseline:
            raise ValueError('more baseline loadings than baseline features')
        if len(self.additional_loadings) > self.n_additional:
            raise ValueError('more additional loadings than additional features')
        if not all(-1 < a < 1 for a in (self.feature_ar, self.market_ar, self.signal_ar)):
            raise ValueError('AR coefficients must lie in (-1, 1)')
        if not -1 <= self.corr_zb <= 1:
            raise ValueError('corr_zb must lie in [-1, 1]')
        if not -1 <= self.corr_zb_nonlinear <= 1:
            raise ValueError('corr_zb_nonlinear must lie in [-1, 1]')
        if not 0 <= self.missing_additional < 1:
            raise ValueError('missing_additional must lie in [0, 1)')
        if not 0 < self.p_volatile < 1 or not 0 <= self.volatile_stay <= 1:
            raise ValueError('p_volatile must lie in (0, 1) and volatile_stay in [0, 1]')
        if self.calm_to_volatile > 1:
            raise ValueError('volatile_stay too low for this p_volatile (calm -> volatile probability > 1)')
        if min(self.calm_vol, self.volatile_vol, self.idio_vol, self.signal_vol) < 0:
            raise ValueError('volatilities (incl. signal_vol) must be non-negative')
        if not np.isfinite(self.signal_regime):
            raise ValueError('signal_regime must be finite')
        if self.beta_low > self.beta_high:
            raise ValueError('beta_low must not exceed beta_high')
        if self.tail_df is not None and self.tail_df <= 2:
            raise ValueError('tail_df must exceed 2 for finite variance')
        for name in ('baseline_loadings', 'additional_loadings'):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))

    @property
    def calm_to_volatile(self):
        """Transition probability that keeps P(volatile) = p_volatile in the stationary law."""
        return self.p_volatile * (1 - self.volatile_stay) / (1 - self.p_volatile)

    @property
    def baseline(self):
        return [f'b{k + 1}' for k in range(self.n_baseline)]

    @property
    def additional(self):
        return [f'z{k + 1}' for k in range(self.n_additional)]

    def loadings(self):
        """Full vector lambda over (baseline, additional), zero-padded, signal_scale applied."""
        lam = np.zeros(self.n_baseline + self.n_additional)
        lam[:len(self.baseline_loadings)] = self.baseline_loadings
        z = np.array(self.additional_loadings) * self.signal_scale
        lam[self.n_baseline:self.n_baseline + len(z)] = z
        return lam

    def to_dict(self):
        return asdict(self)


def unit_shocks(rng, shape, df):
    """Mean-zero, unit-variance shocks: normal, or Student-t with df degrees of freedom."""
    if df is None:
        return rng.standard_normal(shape)
    return rng.standard_t(df, shape) * np.sqrt((df - 2) / df)


def simulate_panel(params=None, seed=0):
    """Return (panel, baseline, additional) with the columns that pipeline.load_data produces.

    `params` defaults to PanelParams(). Each model component draws from its own random stream,
    so two calls with the same seed share the same shocks: e.g. signal_scale=0 and
    signal_scale=1 differ only in the loadings.
    """
    p = PanelParams() if params is None else params
    # The first six streams are those of earlier versions, so old seeds give the same panels.
    feat_rng, regime_rng, market_rng, idio_rng, beta_rng, missing_rng, signal_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7))
    months = pd.period_range(pd.Period(str(p.start), 'M'), pd.Period(str(p.end), 'M'), freq='M')
    n_t, n_s, n_b, n_z = len(months), p.n_stocks, p.n_baseline, p.n_additional

    # Features: stationary AR(1) per stock; z_k shares a fraction of the shocks of b_{k mod n_b}.
    e_b = feat_rng.standard_normal((n_t, n_s, n_b))
    e_z = feat_rng.standard_normal((n_t, n_s, n_z))
    e_z = p.corr_zb * e_b[:, :, np.arange(n_z) % n_b] + np.sqrt(1 - p.corr_zb ** 2) * e_z
    shocks = np.concatenate([e_b, e_z], axis=2)
    x = np.empty_like(shocks)
    x[0] = shocks[0]  # start from the stationary law
    for t in range(1, n_t):
        x[t] = p.feature_ar * x[t - 1] + np.sqrt(1 - p.feature_ar ** 2) * shocks[t]
    if p.corr_zb_nonlinear != 0:
        # Each x is stationary N(0, 1), so h(b) = (b^2 - 1) / sqrt(2) has mean 0, variance 1, corr(h(b), b) = 0.
        linked = (x[:, :, np.arange(n_z) % n_b] ** 2 - 1) / np.sqrt(2)
        c = p.corr_zb_nonlinear
        x[:, :, n_b:] = c * linked + np.sqrt(1 - c ** 2) * x[:, :, n_b:]

    # Market return of each target month t+1, under a stationary two-state volatility chain.
    u = regime_rng.random(n_t)
    volatile = np.empty(n_t, dtype=bool)
    volatile[0] = u[0] < p.p_volatile
    for t in range(1, n_t):
        volatile[t] = u[t] < (p.volatile_stay if volatile[t - 1] else p.calm_to_volatile)
    sigma = np.where(volatile, p.volatile_vol, p.calm_vol)
    eta = unit_shocks(market_rng, n_t, p.tail_df)
    market = np.empty(n_t)
    market[0] = p.market_mean + sigma[0] * eta[0] / np.sqrt(1 - p.market_ar ** 2)
    for t in range(1, n_t):
        market[t] = p.market_mean + p.market_ar * (market[t - 1] - p.market_mean) + sigma[t] * eta[t]

    # Payoff state u_t of the additional features: stationary AR(1) with unit variance.
    nu = signal_rng.standard_normal(n_t)
    u_signal = np.empty(n_t)
    u_signal[0] = nu[0]
    for t in range(1, n_t):
        u_signal[t] = p.signal_ar * u_signal[t - 1] + np.sqrt(1 - p.signal_ar ** 2) * nu[t]
    lam = p.loadings()
    lam_z = np.where(np.arange(n_b + n_z) >= n_b, lam, 0.0)
    # Standardised volatile-regime indicator v_t (mean 0, variance 1 under the stationary law).
    regime = (volatile - p.p_volatile) / np.sqrt(p.p_volatile * (1 - p.p_volatile))

    beta = beta_rng.uniform(p.beta_low, p.beta_high, n_s)
    ret = (beta[None, :] * market[:, None] + x @ lam
           + p.signal_vol * u_signal[:, None] * (x @ lam_z)
           + p.signal_regime * regime[:, None] * (x @ lam_z)
           + p.idio_vol * unit_shocks(idio_rng, (n_t, n_s), p.tail_df))
    ret = np.maximum(ret, RETURN_FLOOR)

    # Sparse coverage of the additional features (missing at random).
    x[:, :, n_b:][missing_rng.random((n_t, n_s, n_z)) < p.missing_additional] = np.nan

    features = p.baseline + p.additional
    panel = pd.DataFrame(x.reshape(n_t * n_s, n_b + n_z), columns=features)
    panel.insert(0, 'permno', np.tile(10001 + np.arange(n_s), n_t))
    panel.insert(1, 'yyyymm', np.repeat(months.year * 100 + months.month, n_s))
    panel.insert(2, 'date', np.repeat(months.to_timestamp(how='end').normalize(), n_s))
    panel['target_date'] = np.repeat((months + 1).to_timestamp(how='end').normalize(), n_s)
    panel['target_ret_1m'] = ret.reshape(-1)
    return panel, p.baseline, p.additional


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=0)
    seed = parser.parse_args().seed
    params = PanelParams()

    panel, baseline, additional = simulate_panel(params, seed)
    DATA.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(DATA / 'panel.parquet', index=False)
    groups = {'baseline': baseline, 'additional': additional, 'keys': ['permno', 'yyyymm', 'date'],
              'outcomes': ['target_date', 'target_ret_1m'], 'seed': seed, 'params': params.to_dict()}
    (DATA / 'feature_groups.json').write_text(json.dumps(groups, indent=2))
    print(f'Saved data/synthetic/panel.parquet: {len(panel):,} stock-months, '
          f'{len(baseline)} baseline and {len(additional)} additional features (seed {seed})')


if __name__ == '__main__':
    main()
