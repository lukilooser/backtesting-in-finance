"""Part 4: intervals for theta* = E[Y_t] that also use the dates outside the preview (statement, 3.2).

Inputs live on the whole timeline of N = n + m dates, in chronological order:
    y : Y_t on the n preview dates, NaN on the m outside dates (the preview is where y is finite,
        one contiguous block)
    x : baseline summaries X_t, array (N, p) or (N,), observed on every date
    f : predictions f_t of Y_t on every date, e.g. from cross_fit
In code: lynch_wachter_ci(y, x);  ppi_ci(y, f, lam=1.0);  ppi_plus_ci(y, f)
         ppi_plus_ci(y, f, self_normalised=True)   (no long-run variance estimate, see below)
         f = cross_fit(y, x, polynomial_fit(degree=3))
Every method returns an inference.Interval, like the Part 2-3 methods.

Variance under dependence: to first order, each estimator equals theta + (1/N) sum_t psi_t for an
influence series psi_t defined on every date (preview and outside terms together). Its variance is
the Bartlett-weighted sum of cross-products of psi over the timeline: the HAC estimator of Part 2
applied to the joint series, so dependence within the preview, within the outside dates and across
their boundary all count. With lam = 0, ppi_ci is exactly hac_ci on the preview.

Self-normalised version (self_normalised=True): Newey-West with a small bandwidth misses most of the
long-run variance when Y_t has long memory. Following Shao (2010), the interval can instead divide by
a functional of the partial sums of psi. Preview and outside dates are put on their own clocks: at
fraction r, S(r) adds psi over the first r n preview dates and the first r m outside dates (each in
chronological order). Each group's partial sums tend to a Brownian motion, so their sum does too,
with variance the total long-run variance, and N^2 (theta_hat - theta)^2 / int_0^1 S(r)^2 dr has the
same Omega-free limit U as inference.self_normalised_ci (on the timeline's own clock instead, the
outside part, which barely moves, would flatten S over most of [0, 1] and break the limit). With
lam = 0 it is exactly self_normalised_ci on the preview.

EWC version (ewc_terms=df): on the same two clocks, the increments of S(r) are projected on the first
df cosines of [0, 1]: Lambda_j = sqrt(2) [sum_i cos(pi j (i - 1/2) / n) psi_in_i + sum_k cos(pi j
(k - 1/2) / m) psi_out_k]. Each sum is a low-frequency component of its group, so the Lambda_j tend to
independent N(0, Omega_total) variables, independent of N (theta_hat - theta), and the interval is
estimate +/- t_df sqrt(mean_j Lambda_j^2) / N, as in inference.ewc_ci (Lazarus et al. 2018). With
lam = 0 it is exactly ewc_ci on the preview.
"""
import numpy as np
from inference import (
    SELF_NORMALISED_CRITICAL,
    _interval,
    _normal_interval,
    newey_west_lag,
    t_critical_value,
    two_sided_level,
)

# Cross-fitting folds for the self-normalised intervals. With a few long folds, the differences between
# the fold models are level shifts of f over long stretches of the preview, which the self-normaliser
# reads as persistence: the interval stays valid but gets wider (5 folds: up to 13% wider at Level 1).
# With 20 short folds it is within 3% of the width obtained with the true predictor (notes, Part 4).
SELF_NORMALISED_FOLDS = 20


def _split(y):
    """Check y and return it with the preview mask, n and m."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError(f'expected a 1-D timeline, got shape {y.shape}')
    preview = np.isfinite(y)
    n, m = int(preview.sum()), int((~preview).sum())
    if n < 2 or m < 1:
        raise ValueError(f'need at least 2 preview dates and 1 outside date, got n = {n}, m = {m}')
    dates = np.flatnonzero(preview)
    if dates[-1] - dates[0] + 1 != n:
        raise ValueError('the preview (finite values of y) must be one contiguous block of dates')
    return y, preview, n, m


def _on_timeline(values, total, name):
    """Check that an input covers the whole timeline with finite values."""
    values = np.asarray(values, dtype=float)
    if len(values) != total or not np.isfinite(values).all():
        raise ValueError(f'{name} must have one finite value per date ({total}), got shape {values.shape}')
    return values


def _bandwidth(k, n, total):
    """Default HAC bandwidth: the rule of thumb for the preview length, as in hac_ci."""
    k = newey_west_lag(n) if k is None else k
    if not isinstance(k, (int, np.integer)) or not 0 <= k < total:
        raise ValueError(f'bandwidth k must be an integer with 0 <= k < N = {total}, got {k}')
    return k


def _hac_sum(a, b, k):
    """sum_{|h| <= k} (1 - |h| / (k + 1)) sum_t a_t b_{t-h}: N^2 times the HAC (co)variance of the
    means of two zero-mean series. With a = b on a series without gaps it is N times long_run_variance."""
    s = float(a @ b)
    for h in range(1, k + 1):
        s += (1 - h / (k + 1)) * float(a[h:] @ b[:-h] + b[h:] @ a[:-h])
    return s


def _ppi_parts(y, f, k):
    """Influence series of Y_bar (a) and of D = f_bar_out - f_bar_in (d), each centred in its group."""
    y, preview, n, m = _split(y)
    f = _on_timeline(f, len(y), 'f')
    total = len(y)
    a, d = np.zeros(total), np.zeros(total)
    a[preview] = total / n * (y[preview] - y[preview].mean())
    d[preview] = -total / n * (f[preview] - f[preview].mean())
    d[~preview] = total / m * (f[~preview] - f[~preview].mean())
    estimates = y[preview].mean(), f[~preview].mean() - f[preview].mean()
    return estimates, a, d, _bandwidth(k, n, total)


def _aligned_bridge_integral(psi, preview):
    """int_0^1 S(r)^2 dr, S(r) = partial sum of psi over the first floor(r n) preview dates plus the
    first floor(r m) outside dates. psi is centred (it sums to zero), so S(0) = S(1) = 0. S is a step
    function that changes only at r = i / n or j / m: the integral is exact on the integer grid 0..n m."""
    inside, outside = psi[preview], psi[~preview]
    n, m = len(inside), len(outside)
    cum_in = np.concatenate([[0.0], np.cumsum(inside)])
    cum_out = np.concatenate([[0.0], np.cumsum(outside)])
    starts = np.union1d(np.arange(n) * m, np.arange(m) * n)       # pieces [start, next start) of 0..nm
    lengths = np.diff(np.append(starts, n * m))
    partial = cum_in[starts // m] + cum_out[starts // n]
    return float(lengths @ partial ** 2) / (n * m)


def _self_normalised_interval(estimate, psi, preview, level, sided='two'):
    """estimate +/- sqrt(c int S^2) / N, c the `level` quantile of U; `se` holds sqrt(int S^2) / N,
    the self-normaliser, as in inference.self_normalised_ci. sided='lower': [low, +inf) at `level`."""
    two = round(two_sided_level(level, sided), 10)
    if two not in SELF_NORMALISED_CRITICAL:
        raise ValueError(f'level must be one of {sorted(SELF_NORMALISED_CRITICAL)}, got {two}')
    scale = np.sqrt(_aligned_bridge_integral(psi, preview)) / len(psi)
    return _interval(estimate, scale, np.sqrt(SELF_NORMALISED_CRITICAL[two]) * scale, sided)


def _ewc_interval(estimate, psi, preview, df, level, sided='two'):
    """estimate +/- t_df sqrt(mean_j Lambda_j^2) / N with the aligned cosine components of the module
    docstring; `se` holds sqrt(mean_j Lambda_j^2) / N."""
    inside, outside = psi[preview], psi[~preview]
    n, m = len(inside), len(outside)
    if not isinstance(df, (int, np.integer)) or not 1 <= df < min(n, m):
        raise ValueError(f'ewc_terms must be an integer with 1 <= df < min(n, m) = {min(n, m)}, got {df}')
    j = np.arange(1, df + 1)[:, None]
    components = np.sqrt(2) * (np.cos(np.pi * j * (np.arange(1, n + 1) - 0.5) / n) @ inside
                               + np.cos(np.pi * j * (np.arange(1, m + 1) - 0.5) / m) @ outside)
    se = np.sqrt(np.mean(components ** 2)) / len(psi)
    return _interval(estimate, se, t_critical_value(two_sided_level(level, sided), df) * se, sided)


def ppi_ci(y, f, lam=1.0, k=None, level=0.95, self_normalised=False, ewc_terms=None, sided='two'):
    """Prediction-powered interval: theta_lam = Y_bar_in + lam (f_bar_out - f_bar_in) (statement 3.2.1).

    lam = 1 is PPI, lam = 0 gives back Y_bar and exactly hac_ci on the preview. The predictions f must
    not have been fitted on the same Y_t they predict on the preview (use cross_fit), otherwise
    f_bar_in absorbs the noise of Y_bar. self_normalised=True replaces the Newey-West variance by the
    self-normaliser of the module docstring (k is then unused; lam = 0 gives self_normalised_ci).
    ewc_terms=df uses the EWC variance with df cosine terms and a Student-t critical value instead
    (lam = 0 gives ewc_ci with df); it cannot be combined with self_normalised. sided='lower' gives the
    one-sided lower bound [low, +inf) at `level`, as in inference.
    """
    if self_normalised and ewc_terms is not None:
        raise ValueError('choose either self_normalised or ewc_terms, not both')
    (y_bar, diff), a, d, k = _ppi_parts(y, f, k)
    psi = a + lam * d
    estimate = y_bar + lam * diff
    if ewc_terms is not None:
        return _ewc_interval(estimate, psi, np.isfinite(np.asarray(y, dtype=float)), ewc_terms, level, sided)
    if self_normalised:
        return _self_normalised_interval(estimate, psi, np.isfinite(np.asarray(y, dtype=float)), level, sided)
    return _normal_interval(estimate, np.sqrt(_hac_sum(psi, psi, k)) / len(psi), level, sided)


def ppi_lambda(y, f, k=None, clip=True):
    """Variance-minimising lam of PPI++ for dependent data: -Cov(Y_bar, D) / Var(D), D = f_bar_out -
    f_bar_in, with HAC (co)variances. For i.i.d. data and a calibrated f it tends to m / (n + m).

    clip=True restricts lam to [0, 1], between Y_bar alone (0) and PPI (1). Without it, a useless
    cross-fitted f gets a large negative lam: out-of-fold predictions are slightly anti-correlated
    with the block they predict (each block is predicted from the other blocks' Y_t), and exploiting
    that spurious link makes the interval too short (notes, Section "Part 4").
    """
    _, a, d, k = _ppi_parts(y, f, k)
    var_d = _hac_sum(d, d, k)
    lam = 0.0 if var_d == 0 else -_hac_sum(a, d, k) / var_d
    return float(np.clip(lam, 0.0, 1.0)) if clip else lam


def ppi_plus_ci(y, f, k=None, level=0.95, self_normalised=False, ewc_terms=None, sided='two'):
    """PPI++ interval: ppi_ci with the tuned lam of ppi_lambda (statement 3.2.1; PPI++ Example 6.1).

    The error in estimating lam is ignored, as in PPI++. lam is clipped to [0, 1] (see ppi_lambda):
    a useless f gives lam = 0, i.e. the preview-only HAC interval (or, with self_normalised=True, the
    preview-only self-normalised interval). lam is always tuned with Newey-West bandwidth k.
    """
    return ppi_ci(y, f, lam=ppi_lambda(y, f, k), k=k, level=level, self_normalised=self_normalised,
                  ewc_terms=ewc_terms, sided=sided)


def lynch_wachter_ci(y, x, k=None, level=0.95, sided='two'):
    """Unequal-history estimator of Lynch and Wachter (statement 3.2.2) with linear summaries X_t:

        theta_LW = Y_bar_in - beta' (X_bar_in - X_bar_all),

    beta the OLS slope of Y_t on X_t over the preview and X_bar_all the mean over every date. It
    corrects Y_bar for the part of the preview's luck that the long history of X_t reveals. It equals
    ppi_ci with in-sample linear predictions and lam = m / (n + m). Influence series:
    (N / n) e_t on the preview (OLS residuals) plus beta' (X_t - X_bar_all) on every date.
    """
    y, preview, n, _ = _split(y)
    total = len(y)
    x = np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    if x.shape[0] != total or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f'x must be (N, p) with N = {total} finite rows, got shape {x.shape}')
    if n <= x.shape[1] + 1:
        raise ValueError('need more preview dates than summaries + 1 to fit the slope')
    k = _bandwidth(k, n, total)

    design = np.column_stack([np.ones(n), x[preview]])
    coef = np.linalg.lstsq(design, y[preview], rcond=None)[0]
    beta, x_bar_all = coef[1:], x.mean(axis=0)
    estimate = y[preview].mean() - beta @ (x[preview].mean(axis=0) - x_bar_all)
    psi = (x - x_bar_all) @ beta
    psi[preview] += total / n * (y[preview] - design @ coef)
    return _normal_interval(estimate, np.sqrt(_hac_sum(psi, psi, k)) / total, level, sided)


def linear_fit(x, y):
    """OLS with intercept; returns the prediction function."""
    design = np.column_stack([np.ones(len(x)), x])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return lambda new: np.column_stack([np.ones(len(new)), new]) @ coef


def polynomial_fit(degree=3, alpha=1.0):
    """Learner for nonlinear relations: ridge regression on standardised powers x, x^2, ..., x^degree
    of every summary (penalty alpha on the sum of squared coefficients). Returns fit(x, y)."""
    def basis(x):
        x = np.asarray(x, dtype=float)
        x = x[:, None] if x.ndim == 1 else x
        return np.column_stack([x ** d for d in range(1, degree + 1)])

    def fit(x, y):
        b = basis(x)
        mu, sd = b.mean(axis=0), b.std(axis=0)
        sd[sd == 0] = 1.0
        z = (b - mu) / sd
        coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        return lambda new: y.mean() + ((basis(new) - mu) / sd) @ coef
    return fit


def cross_fit(y, x, fit=linear_fit, n_folds=5, gap=0):
    """Predictions f_t of Y_t on every date from a learner trained on preview dates only.

    The preview is cut into n_folds contiguous blocks. Each block is predicted by `fit` trained on the
    other blocks minus `gap` dates on each side (a buffer against serial dependence), so no preview
    prediction uses its own Y_t. Outside dates get the average prediction of the n_folds models, as in
    cross-prediction (Zrnic and Candes). `fit(x_train, y_train)` returns a function x -> predictions.
    """
    y, preview, n, _ = _split(y)
    x = np.asarray(x, dtype=float)
    if x.shape[0] != len(y) or not np.isfinite(x).all():
        raise ValueError(f'x must have one finite row per date ({len(y)}), got shape {x.shape}')
    if not 2 <= n_folds <= n or gap < 0:
        raise ValueError(f'need 2 <= n_folds <= n = {n} and gap >= 0')
    dates = np.flatnonzero(preview)
    f = np.zeros(len(y))
    for block in np.array_split(dates, n_folds):
        train = dates[(dates < block[0] - gap) | (dates > block[-1] + gap)]
        if len(train) < 2:
            raise ValueError('a fold leaves fewer than 2 training dates: lower n_folds or gap')
        predict = fit(x[train], y[train])
        f[block] = predict(x[block])
        f[~preview] += predict(x[~preview]) / n_folds
    return f
