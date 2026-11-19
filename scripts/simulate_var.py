"""Level 1.5 simulator: a strategy-generated Y_t whose theta and Omega are known exactly.

In code: y = simulate_var_y(VARParams(), n=180, n_series=2000, seed=0)   ->  array (2000, 180)
         VARParams().theta, VARParams().long_run_variance                 ->  exact values

Model (report/notes.tex, Section "Level 1.5"):
    x_{i,t+1} = Phi x_{i,t} + eta_{i,t+1}     features of stock i: a stationary Gaussian VAR(1), i.i.d. across
                                              stocks, stationary covariance Gamma_0 (unit variances,
                                              corr(z_k, b_{k mod n_baseline}) = corr_zb)
    r_{i,t+1} = beta' x_{i,t} + sigma e_{i,t+1}   next-month return, e i.i.d. N(0, 1)
Two investors know beta (no estimation) and the current features: investor 1 predicts m1 = beta' x,
investor 0 sees the baseline only and predicts m0 = E[beta' x | b], the projection of m1 on b. Each holds
the pipeline's long-short book with values in place of ranks, w_i = g (m_i - mean_j m_j), where the
constant g gives an expected gross exposure sum_i |w_i| = gross (2: long side +1, short side -1).
Each month is scored with the mean-variance utility U = q - gamma/2 Var_t(q), q = w' r and
Var_t(q) = sigma^2 |w|^2 (log(1 + q) to second order for gamma = 1), and Y_t = U^1 - U^0.
Y_t is a quadratic form in Gaussians, hence (Section "Level 1.5", with S_t = sum_i (x_i - xbar)(x_i - xbar)'):
    Y_t = tr(A S_t) + sigma h' X_t' M e_{t+1},      theta = (N - 1) tr(A Gamma_0),
    gamma_0 = 2 (N - 1) tr(A Gamma_0 A Gamma_0) + sigma^2 (N - 1) h' Gamma_0 h,
    gamma_k = 2 (N - 1) tr(A Gamma_k A Gamma_k'),  Gamma_k = Phi^k Gamma_0,   k >= 1.
utility='log' scores the same paths with log(1 + q) instead, a check that the substitution is harmless;
the exact values refer to the mean-variance score.
"""
from dataclasses import asdict, dataclass

import numpy as np

UTILITIES = ('mean_variance', 'log')


@dataclass(frozen=True)
class VARParams:
    # Cross-section and features (defaults as in synthetic.PanelParams, one feature per group).
    n_stocks: int = 300
    n_baseline: int = 1
    n_additional: int = 1

    # Dynamics: Phi = feature_ar * I, unless `transition` gives the full K x K matrix (rows of tuples),
    # K = n_baseline + n_additional, baseline features first.
    feature_ar: float = 0.9
    transition: tuple | None = None
    corr_zb: float = 0.0

    # Return loadings beta (baseline, then additional); signal_scale multiplies the additional ones.
    baseline_loadings: tuple = (0.003,)
    additional_loadings: tuple = (0.004,)
    signal_scale: float = 1.0
    idio_vol: float = 0.07

    # Book and score.
    gross: float = 2.0
    risk_aversion: float = 1.0

    def __post_init__(self):
        if min(self.n_stocks - 1, self.n_baseline, self.n_additional) < 1:
            raise ValueError('need at least 2 stocks and 1 feature in each group')
        for name, size in (('baseline_loadings', self.n_baseline), ('additional_loadings', self.n_additional)):
            if len(getattr(self, name)) != size:
                raise ValueError(f'{name} must have one entry per feature ({size})')
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        if self.transition is not None:
            object.__setattr__(self, 'transition', tuple(tuple(float(v) for v in row) for row in self.transition))
            if np.shape(self.transition) != (self.n_features, self.n_features):
                raise ValueError(f'transition must be {self.n_features} x {self.n_features}')
        if min(self.idio_vol, self.gross, self.risk_aversion) <= 0:
            raise ValueError('idio_vol, gross and risk_aversion must be positive')
        if np.linalg.eigvalsh(self.gamma_0).min() <= 0:
            raise ValueError('corr_zb gives a feature correlation matrix that is not positive definite')
        if np.abs(np.linalg.eigvals(self.phi)).max() >= 1:
            raise ValueError('the VAR must be stationary (eigenvalues of Phi inside the unit circle)')
        if np.linalg.eigvalsh(self.innovation_cov).min() < -1e-12:
            raise ValueError('Phi and Gamma_0 imply a non-positive innovation covariance Gamma_0 - Phi Gamma_0 Phi\'')

    @property
    def n_features(self):
        return self.n_baseline + self.n_additional

    @property
    def gamma_0(self):
        """Stationary covariance of x: unit variances, corr(z_k, b_{k mod n_baseline}) = corr_zb."""
        g = np.eye(self.n_features)
        for k in range(self.n_additional):
            g[self.n_baseline + k, k % self.n_baseline] = g[k % self.n_baseline, self.n_baseline + k] = self.corr_zb
        return g

    @property
    def phi(self):
        if self.transition is None:
            return self.feature_ar * np.eye(self.n_features)
        return np.array(self.transition)

    @property
    def innovation_cov(self):
        """Var(eta) = Gamma_0 - Phi Gamma_0 Phi', so that x stays at its stationary law."""
        return self.gamma_0 - self.phi @ self.gamma_0 @ self.phi.T

    @property
    def beta(self):
        return np.array(self.baseline_loadings + tuple(self.signal_scale * v for v in self.additional_loadings))

    @property
    def predictors(self):
        """Rows a_0, a_1 with m0 = a_0' x and m1 = a_1' x: a_0 projects beta' x on the baseline features."""
        nb, g = self.n_baseline, self.gamma_0
        a0 = np.zeros(self.n_features)
        a0[:nb] = np.linalg.solve(g[:nb, :nb], g[:nb] @ self.beta)
        return np.vstack([a0, self.beta])

    @property
    def scales(self):
        """g_0, g_1: m - mean(m) has sd sd_k sqrt(1 - 1/N) per stock, and E|N(0, s^2)| = s sqrt(2/pi), so
        g = gross / (N sd_k sqrt(1 - 1/N) sqrt(2/pi)) gives E sum_i |w_i| = gross. A book with no signal is empty."""
        n = self.n_stocks
        sd = np.sqrt(np.einsum('kf,fg,kg->k', self.predictors, self.gamma_0, self.predictors))
        safe = np.where(sd > 0, sd, 1.0)
        return np.where(sd > 0, self.gross / (n * safe * np.sqrt((1 - 1 / n) * 2 / np.pi)), 0.0)

    @property
    def quadratic_form(self):
        """(A, h): Y_t = tr(A S_t) + sigma h' X_t' M e_{t+1} under the mean-variance score."""
        (a0, a1), (g0, g1), beta = self.predictors, self.scales, self.beta
        mean = 0.5 * (g1 * (np.outer(a1, beta) + np.outer(beta, a1)) - g0 * (np.outer(a0, beta) + np.outer(beta, a0)))
        penalty = 0.5 * self.risk_aversion * self.idio_vol ** 2 * (g1 ** 2 * np.outer(a1, a1) - g0 ** 2 * np.outer(a0, a0))
        return mean - penalty, g1 * a1 - g0 * a0

    @property
    def theta(self):
        """theta = E[Y_t] = (N - 1) tr(A Gamma_0), since E[S_t] = (N - 1) Gamma_0."""
        a, _ = self.quadratic_form
        return (self.n_stocks - 1) * float(np.trace(a @ self.gamma_0))

    def autocovariance(self, k):
        """gamma_k = Cov(Y_t, Y_{t+k}), exact. For Gaussian x and symmetric A,
        Cov(x_t' A x_t, x_s' A x_s) = 2 tr(A Cov(x_t, x_s) A Cov(x_s, x_t)); the noise term only counts at lag 0."""
        a, h = self.quadratic_form
        gamma_k = np.linalg.matrix_power(self.phi, abs(k)) @ self.gamma_0
        out = 2 * (self.n_stocks - 1) * float(np.trace(a @ gamma_k @ a @ gamma_k.T))
        if k == 0:
            out += self.idio_vol ** 2 * (self.n_stocks - 1) * float(h @ self.gamma_0 @ h)
        return out

    @property
    def long_run_variance(self):
        """Omega = gamma_0 + 2 sum_{k>=1} gamma_k, with the infinite sum in closed form: gamma_k =
        2 (N - 1) tr(A D_k), D_k = Phi^k G Phi'^k, G = Gamma_0 A Gamma_0, and D = sum_{k>=1} D_k solves the
        Lyapunov equation D = Phi (G + D) Phi', i.e. vec D = (I - Phi kron Phi)^{-1} vec(Phi G Phi')."""
        a, _ = self.quadratic_form
        phi, k = self.phi, self.n_features
        g = self.gamma_0 @ a @ self.gamma_0
        d = np.linalg.solve(np.eye(k * k) - np.kron(phi, phi), (phi @ g @ phi.T).ravel()).reshape(k, k)
        return self.autocovariance(0) + 4 * (self.n_stocks - 1) * float(np.trace(a @ d))

    def to_dict(self):
        return asdict(self)


def _sqrt_psd(cov):
    """Symmetric square root of a positive semi-definite matrix (Cholesky fails when it is singular)."""
    values, vectors = np.linalg.eigh(cov)
    return vectors * np.sqrt(np.clip(values, 0, None))


def simulate_var_y(params=None, n=180, n_series=1, seed=0, utility='mean_variance'):
    """n_series independent series Y_1..Y_n (array n_series x n). The draws do not depend on `utility`,
    so the same seed gives the same features and returns under both scores."""
    p = VARParams() if params is None else params
    if utility not in UTILITIES:
        raise ValueError(f'utility must be one of {UTILITIES}, got {utility!r}')
    if n < 1 or n_series < 1:
        raise ValueError('n and n_series must be positive')
    rng = np.random.default_rng(seed)
    root_0, root_eta = _sqrt_psd(p.gamma_0), _sqrt_psd(p.innovation_cov)
    a, g, beta, phi = p.predictors, p.scales, p.beta, p.phi
    shape = (n_series, p.n_stocks, p.n_features)
    x = rng.standard_normal(shape) @ root_0.T            # stationary start: no burn-in needed
    y = np.empty((n_series, n))
    for t in range(n):
        r = x @ beta + p.idio_vol * rng.standard_normal(shape[:2])     # returns over month t+1
        m = x @ a.T                                                    # predictions m0, m1
        w = g * (m - m.mean(axis=1, keepdims=True))                    # long-short books
        q = np.einsum('snk,sn->sk', w, r)
        if utility == 'mean_variance':
            u = q - 0.5 * p.risk_aversion * p.idio_vol ** 2 * (w ** 2).sum(axis=1)
        else:
            if (q <= -1).any():
                raise ValueError('a book lost 100% or more: log utility undefined')
            u = np.log1p(q)
        y[:, t] = u[:, 1] - u[:, 0]
        x = x @ phi.T + rng.standard_normal(shape) @ root_eta.T
    return y
