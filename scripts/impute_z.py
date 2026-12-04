"""Part 4 predictor built at the stock level: impute Z from B, then trade the imputed Z outside the preview.

In code: f = imputed_predictor(panel, baseline, additional, settings, model=MLP(seed=0))
         f = imputed_predictor(panel, baseline, additional, settings, model=LinearImputer())

Why: the summary predictor of outside_data learns Y_t from about 180 labelled months. Here the model learns
Z from B on every stock-month of the preview (about 300 x 240 = 72 000 rows on the synthetic panel), where
a neural network has enough data. Y_t itself is never used to fit anything.

Steps:
  1. On the preview months, fit a model B_{i,t} -> Z_{i,t} (rank-normalised features as in the pipeline;
     missing Z values are left out of the loss).
  2. On every month, replace Z by its prediction Z_hat = g(B), which needs baseline data only.
  3. Run the pipeline on the whole history with (B, Z_hat) as version 1: f_t = u(Q_t^(1, imputed)) - u(Q_t^(0)).
f_t is defined from the first month after one training window to the end of the preview; PPI++ then uses
it on the outside dates and on the preview dates like any other predictor. Q^(0) is the same in Y_t and in
f_t, so f_t tracks Y_t when the imputed-Z book earns what the true-Z book earns.
"""
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pandas as pd
from pipeline import by_month, rank_normalise, run


class LinearImputer:
    """Least squares with intercept for each Z column on its observed rows."""

    def fit(self, x, z):
        design = np.column_stack([np.ones(len(x)), x])
        self.coef_ = np.zeros((design.shape[1], z.shape[1]))
        for k in range(z.shape[1]):
            seen = np.isfinite(z[:, k])
            self.coef_[:, k] = np.linalg.lstsq(design[seen], z[seen, k], rcond=None)[0]
        return self

    def predict(self, x):
        return np.column_stack([np.ones(len(x)), x]) @ self.coef_


class MLP:
    """Fully connected network with ReLU hidden layers, trained by Adam on the masked squared error.

    Inputs and outputs are standardised on the training rows. The last `validation` share of the rows
    (the latest months, as the rows are in time order) is held out; training stops when its loss has not
    improved for `patience` epochs, and the best weights are kept. `weight_decay` is an L2 penalty.
    """

    def __init__(self, hidden=(32, 32), lr=1e-3, epochs=60, batch=512, weight_decay=1e-4,
                 validation=0.2, patience=5, seed=0):
        self.hidden, self.lr, self.epochs, self.batch = tuple(hidden), lr, epochs, batch
        self.weight_decay, self.validation, self.patience, self.seed = weight_decay, validation, patience, seed

    def _forward(self, x):
        activations = [x]
        for i, (w, b) in enumerate(zip(self.w_, self.b_)):
            out = activations[-1] @ w + b
            activations.append(np.maximum(out, 0.0) if i < len(self.w_) - 1 else out)
        return activations

    def _loss(self, x, z, seen):
        error = np.where(seen, self._forward(x)[-1] - np.nan_to_num(z), 0.0)
        return (error ** 2).sum() / max(seen.sum(), 1)

    def fit(self, x, z):
        rng = np.random.default_rng(self.seed)
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        self.x_mean_, self.x_sd_ = x.mean(axis=0), x.std(axis=0) + 1e-12
        self.z_mean_, self.z_sd_ = np.nanmean(z, axis=0), np.nanstd(z, axis=0) + 1e-12
        x, z = (x - self.x_mean_) / self.x_sd_, (z - self.z_mean_) / self.z_sd_
        seen = np.isfinite(z)
        cut = round(len(x) * (1 - self.validation))
        x_fit, z_fit, seen_fit = x[:cut], z[:cut], seen[:cut]
        x_val, z_val, seen_val = x[cut:], z[cut:], seen[cut:]

        sizes = (x.shape[1], *self.hidden, z.shape[1])
        self.w_ = [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in pairwise(sizes)]
        self.b_ = [np.zeros(b) for b in sizes[1:]]
        params = self.w_ + self.b_
        moment1 = [np.zeros_like(p) for p in params]
        moment2 = [np.zeros_like(p) for p in params]
        beta1, beta2, step = 0.9, 0.999, 0
        best, best_params, waited = np.inf, [p.copy() for p in params], 0
        self.history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(x_fit))
            for start in range(0, len(order), self.batch):
                rows = order[start:start + self.batch]
                grads = self._gradients(x_fit[rows], z_fit[rows], seen_fit[rows])
                step += 1
                for p, g, m1, m2 in zip(params, grads, moment1, moment2):
                    m1 *= beta1
                    m1 += (1 - beta1) * g
                    m2 *= beta2
                    m2 += (1 - beta2) * g ** 2
                    p -= self.lr * (m1 / (1 - beta1 ** step)) / (np.sqrt(m2 / (1 - beta2 ** step)) + 1e-8)
            loss = self._loss(x_val, z_val, seen_val) if len(x_val) else self._loss(x_fit, z_fit, seen_fit)
            self.history_.append(loss)
            if loss < best - 1e-6:
                best, best_params, waited = loss, [p.copy() for p in params], 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        for p, kept in zip(params, best_params):
            p[...] = kept
        return self

    def _gradients(self, x, z, seen):
        """Gradients of the masked mean squared error (plus the L2 penalty on weights), weights then biases."""
        activations = self._forward(x)
        delta = 2.0 * np.where(seen, activations[-1] - np.nan_to_num(z), 0.0) / max(seen.sum(), 1)
        grad_w, grad_b = [None] * len(self.w_), [None] * len(self.w_)
        for i in range(len(self.w_) - 1, -1, -1):
            grad_w[i] = activations[i].T @ delta + 2 * self.weight_decay * self.w_[i]
            grad_b[i] = delta.sum(axis=0)
            if i:
                delta = (delta @ self.w_[i].T) * (activations[i] > 0)
        return grad_w + grad_b

    def predict(self, x):
        out = self._forward((np.asarray(x, dtype=float) - self.x_mean_) / self.x_sd_)[-1]
        return out * self.z_sd_ + self.z_mean_


def training_rows(panel, baseline, additional, settings):
    """Rank-normalised B (inputs) and Z (targets, NaN where Z is missing) for every stock-month,
    and the mask of the preview months on which the imputation model is fitted."""
    x = rank_normalise(panel, baseline + additional)
    z = x[additional].to_numpy().copy()
    z[panel[additional].isna().to_numpy()] = np.nan
    preview = ((panel.yyyymm >= settings.preview_start) & (panel.yyyymm <= settings.preview_end)).to_numpy()
    return x[baseline].to_numpy(), z, preview


def imputed_predictor(panel, baseline, additional, settings, model):
    """f_t = u(Q_t^(1) with Z replaced by g(B)) - u(Q_t^(0)) on the evaluation dates of the whole history.

    The panel must be in month order and start before the preview. Returns a Series indexed by the
    formation month yyyymm, from (first month + window) to settings.preview_end.
    """
    panel = panel.sort_values(['yyyymm', 'permno'], kind='stable').reset_index(drop=True)
    x_b, z, preview = training_rows(panel, baseline, additional, settings)
    model.fit(x_b[preview], z[preview])
    surrogate = panel.copy()
    surrogate[additional] = model.predict(x_b)
    history = replace(settings, preview_start=int(panel.yyyymm.min()))
    out = run(by_month(surrogate, baseline, additional, history), history)
    return pd.Series(out.y.to_numpy(), index=out.yyyymm.to_numpy(), name='f')
