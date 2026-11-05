""" constant parameters for our project that we use """
import numpy as np

# Preview window [a, b] (yyyymm, inclusive) and rolling training length l in months.
# Evaluation dates are a+l, ..., b, so n = (number of preview months) - l.
PREVIEW_START, PREVIEW_END = 200001, 201912
WINDOW = 60

# Ridge regression of next-month returns on rank-normalised features.
# Penalty: (1/N) * ||y - X b||^2 + alpha * ||b||^2, alpha tuned inside each fit on the last
# VALIDATION_MONTHS of the training window only (no information from date t or later).
ALPHAS = np.logspace(-3, 2, 11)
VALIDATION_MONTHS = 12

# Portfolio (pipeline.portfolio): rank-weighted long-short on every stock of the month,
# w_i proportional to (rank_i - mean rank), +1 long / -1 short in total.
# One-way trading cost per unit of traded weight: C_t = COST_BPS / 1e4 * sum_i |w_t,i - w_t-1,i|.
COST_BPS = 10

# Utility u applied to both net returns: 'log' -> log(1 + q), 'exp' -> -exp(-ETA * q).
UTILITY = 'log'
