"""Two diagnostics of the final run, with reading rules fixed before it. They never change the conclusion.

In code: dependence_report(y, settings)                          ->  autocorrelations, ratio and regime
         overlap_report(panel, baseline, additional, settings)   ->  one row per additional feature

Dependence of Y_t decides which interval can be trusted. We estimate R = Omega_hat / gamma_0_hat with the
EWC variance: it sees slow dependence better than a HAC ratio, but with 8 terms it is only known within
about 50%. Reading, from the simulations:
    R <= 2      weak: every robust interval is reliable;
    2 < R <= 4  moderate: EWC is reliable, but a positive naive, HAC or bootstrap bound alone is not evidence;
    R > 4       strong: EWC itself may be too narrow, so give more weight to the self-normalised bound.

Overlap of Z with B: Z is worth less when it duplicates the baseline features. For each additional
feature we compute its multiple correlation with all baseline features over the preview (features only).
A median above 0.8 means Z largely duplicates B, which could explain a "do not buy".
"""
import numpy as np
import pandas as pd
from inference import (
    _series,
    andrews_lag,
    autocovariance,
    ewc_long_run_variance,
    long_run_variance,
)
from pipeline import rank_normalise

WEAK, STRONG = 2.0, 4.0          # thresholds of the dependence rule, on R = Omega_hat_EWC / gamma_0_hat (7 before 2 Dec.)
REDUNDANT = 0.8                  # threshold of the overlap rule, on the median multiple correlation
LAGS = 6


def dependence_regime(ratio):
    """'weak', 'moderate' or 'strong' for an estimated Omega / gamma_0, with the thresholds fixed before the final run."""
    return 'weak' if ratio <= WEAK else 'moderate' if ratio <= STRONG else 'strong'


def dependence_report(y, settings, lags=LAGS):
    """Autocorrelations at lags 1..lags, Omega / gamma_0 estimated by EWC (the rule's estimate) and by HAC
    with the Andrews bandwidth (for comparison), and the regime of the rule."""
    y = _series(y)
    if np.ptp(y) == 0:
        raise ValueError('constant series: dependence is undefined')
    gamma_0 = autocovariance(y, 0)
    ratio_ewc = ewc_long_run_variance(y, settings.ewc_terms) * (len(y) - 1) / len(y) / gamma_0
    ratio_hac = long_run_variance(y, andrews_lag(y)) / gamma_0
    out = {f'acf_{h}': autocovariance(y, h) / gamma_0 for h in range(1, lags + 1)}
    out |= {'ratio_ewc': float(ratio_ewc), 'ratio_hac_andrews': float(ratio_hac),
            'regime': dependence_regime(ratio_ewc)}
    out['reading'] = {
        'weak': 'every robust interval is reliable',
        'moderate': 'EWC reliable; positive naive, HAC or bootstrap bounds alone are not evidence',
        'strong': 'EWC may be too narrow; give more weight to the self-normalised bound',
    }[out['regime']]
    return out


def overlap_report(panel, baseline, additional, settings):
    """One row per additional feature: its multiple correlation with all baseline features over the
    preview stock-months where it is present (rank-normalised as in the pipeline), and that share."""
    preview = panel[(panel.yyyymm >= settings.preview_start) & (panel.yyyymm <= settings.preview_end)]
    if preview.empty:
        raise ValueError('the panel has no row inside the preview window')
    x = rank_normalise(preview, baseline + additional)
    b = np.column_stack([np.ones(len(x)), x[baseline].to_numpy()])
    rows = []
    for z in additional:
        present = preview[z].notna().to_numpy()
        if present.sum() <= len(baseline) + 1:
            rows.append({'feature': z, 'present': float(present.mean()), 'multiple_corr': np.nan})
            continue
        target = x[z].to_numpy()[present]
        fit = b[present] @ np.linalg.lstsq(b[present], target, rcond=None)[0]
        r2 = 1 - ((target - fit) ** 2).sum() / ((target - target.mean()) ** 2).sum()
        rows.append({'feature': z, 'present': float(present.mean()), 'multiple_corr': float(np.sqrt(max(r2, 0.0)))})
    return pd.DataFrame(rows)


def overlap_summary(table):
    """Median and maximum multiple correlation, the share above REDUNDANT, and the rule's reading."""
    corr = table.multiple_corr.dropna()
    median = float(corr.median()) if len(corr) else float('nan')
    return {'median_multiple_corr': median, 'max_multiple_corr': float(corr.max()) if len(corr) else float('nan'),
            'share_above_threshold': float((corr > REDUNDANT).mean()) if len(corr) else float('nan'),
            'redundant': bool(median > REDUNDANT),
            'reading': ('Z largely duplicates B: can explain a "do not buy"' if median > REDUNDANT
                        else 'Z mostly adds features that B does not contain')}
