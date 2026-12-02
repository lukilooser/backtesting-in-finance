"""Part 0 diagnostics of the final run, with reading rules fixed before it (notes, Part 0 points 19-20).

In code: dependence_report(y, settings)                          ->  dict (autocorrelations, ratio, regime)
         overlap_report(panel, baseline, additional, settings)   ->  table, one row per additional feature

Neither changes the conclusion of the reading grid (decision.read_grid); they say how far to trust it.

Dependence of Y_t (Brandon's boundary study S2, notes): how much the months depend on each other decides
which interval can be trusted. The estimate is the EWC ratio R = Omega_hat_EWC / gamma_0_hat with the
Part 0 number of cosine terms: EWC uses the lowest frequencies, so it under-states long memory less than a
HAC ratio, but with 8 terms it is only known within about +/- 50%. Rule (thresholds from study S6):
    R <= 2      weak dependence: every robust interval is reliable;
    2 < R <= 4  moderate: EWC reliable; naive, HAC and bootstrap may be too narrow, so their positive
                bounds alone are not evidence;
    R > 4       strong: EWC itself may be too narrow (its one-sided 90% bound holds up to about 4 with long
                memory: 86% at 7); give more weight to the self-normalised bound.
The strong threshold was 7 until 2 December 2026, from the two-sided 95% study; the one-sided rerun moved it
to 4 (Part 0 point 19, amended before the final run).

Overlap of Z with B (study S5): the value of Z falls quickly when it duplicates the baseline features
(half gone at a correlation of 0.6, almost all at 0.9). For each additional feature, the multiple
correlation with all baseline features, on the rank-normalised preview stock-months where it is present.
Features only: no return and no Y_t. Rule: a median multiple correlation above 0.8 means Z largely
duplicates B, which can explain a "do not buy".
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
    """'weak', 'moderate' or 'strong' for an estimated Omega / gamma_0, with the Part 0 thresholds."""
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
