"""
statkit.py - small, dependency-light statistical toolkit (NumPy + SciPy only).

Implements what the project needs from a regression package:
  * OLS with classical, HC1 or cluster-robust standard errors
  * Gamma GLM with log link (IRLS), with model-based or cluster-robust standard errors
  * Diagnostics: VIF, RESET, Breusch-Pagan, Durbin-Watson, within-panel AR(1),
    leverage and Cook's distance, Pearson/deviance residuals
  * Prediction intervals and a cluster (country) bootstrap
  * StatModel: a picklable wrapper (imputation + design matrix + fitted GLM) for deployment

Results are cross-checked against scikit-learn in the Part B notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- helpers
def add_const(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.insert(0, "const", 1.0)
    return X


def _cluster_meat(X, u, groups):
    """Sum over clusters of (X_g' u_g)(X_g' u_g)'."""
    Xu = X * u[:, None]
    df = pd.DataFrame(Xu)
    S = df.groupby(np.asarray(groups)).sum().values
    return S.T @ S, S.shape[0]


class _Result:
    """Shared result container: params, bse, t/z, p-values, confidence intervals."""

    def _finish(self, cov, dist_df=None):
        self.cov = cov
        self.bse = np.sqrt(np.diag(cov))
        self.tvalues = self.params / self.bse
        if dist_df is None:   # normal reference distribution
            self.pvalues = 2 * stats.norm.sf(np.abs(self.tvalues))
            self._crit = stats.norm.ppf(0.975)
        else:
            self.pvalues = 2 * stats.t.sf(np.abs(self.tvalues), dist_df)
            self._crit = stats.t.ppf(0.975, dist_df)

    def conf_int(self, alpha=0.05):
        crit = self._crit if alpha == 0.05 else stats.norm.ppf(1 - alpha / 2)
        return pd.DataFrame({"lower": self.params - crit * self.bse,
                             "upper": self.params + crit * self.bse}, index=self.names)

    def summary_frame(self, exponentiate=False):
        ci = self.conf_int()
        df = pd.DataFrame({"coef": self.params, "std_err": self.bse, "stat": self.tvalues,
                           "p_value": self.pvalues, "ci_lower": ci["lower"], "ci_upper": ci["upper"]},
                          index=self.names)
        if exponentiate:
            df["exp(coef)"] = np.exp(df["coef"])
            df["exp_ci_lower"] = np.exp(df["ci_lower"])
            df["exp_ci_upper"] = np.exp(df["ci_upper"])
        return df


# ----------------------------------------------------------------------------- OLS
class OLS(_Result):
    def __init__(self, y, X: pd.DataFrame):
        self.y = np.asarray(y, float)
        self.X = np.asarray(X, float)
        self.names = list(X.columns)

    def fit(self, cov_type="nonrobust", groups=None):
        X, y = self.X, self.y
        n, p = X.shape
        self.nobs, self.k = n, p
        XtX_inv = np.linalg.pinv(X.T @ X)
        self.params = XtX_inv @ X.T @ y
        self.fittedvalues = X @ self.params
        self.resid = y - self.fittedvalues
        self.ssr = float(self.resid @ self.resid)
        self.df_resid = n - p
        self.scale = self.ssr / self.df_resid
        tss = float(((y - y.mean()) ** 2).sum())
        self.rsquared = 1 - self.ssr / tss
        self.rsquared_adj = 1 - (1 - self.rsquared) * (n - 1) / self.df_resid
        self.llf = -n / 2 * (np.log(2 * np.pi) + np.log(self.ssr / n) + 1)
        self.aic = -2 * self.llf + 2 * p
        self.bic = -2 * self.llf + np.log(n) * p
        self.XtX_inv = XtX_inv
        self.cov_type = cov_type
        if cov_type == "nonrobust":
            self._finish(self.scale * XtX_inv, dist_df=self.df_resid)
        elif cov_type == "HC1":
            meat = (X * self.resid[:, None] ** 2).T @ X
            self._finish(n / (n - p) * XtX_inv @ meat @ XtX_inv, dist_df=self.df_resid)
        elif cov_type == "cluster":
            meat, G = _cluster_meat(X, self.resid, groups)
            c = G / (G - 1) * (n - 1) / (n - p)
            self._finish(c * XtX_inv @ meat @ XtX_inv, dist_df=G - 1)
            self.n_groups = G
        return self

    def predict(self, Xnew):
        return np.asarray(Xnew, float) @ self.params

    def prediction_interval(self, Xnew, alpha=0.05):
        Xn = np.asarray(Xnew, float)
        mean = Xn @ self.params
        se_mean2 = np.einsum("ij,jk,ik->i", Xn, self.scale * self.XtX_inv, Xn)
        se = np.sqrt(se_mean2 + self.scale)
        t = stats.t.ppf(1 - alpha / 2, self.df_resid)
        return mean, mean - t * se, mean + t * se

    @property
    def leverage(self):
        return np.einsum("ij,jk,ik->i", self.X, self.XtX_inv, self.X)

    def cooks_distance(self):
        h = self.leverage
        r = self.resid / np.sqrt(self.scale * (1 - h))
        return r ** 2 / self.k * h / (1 - h)


# ----------------------------------------------------------------------------- Gamma GLM (log link)
class GammaGLM(_Result):
    """Gamma GLM, log link, fitted by IRLS. For the log link the IRLS weights are constant,
    so each iteration is an OLS fit of the working response on X."""

    def __init__(self, y, X: pd.DataFrame):
        self.y = np.asarray(y, float)
        if (self.y <= 0).any():
            raise ValueError("Gamma GLM needs a strictly positive outcome")
        self.X = np.asarray(X, float)
        self.names = list(X.columns)

    def fit(self, cov_type="cluster", groups=None, maxiter=100, tol=1e-10):
        X, y = self.X, self.y
        n, p = X.shape
        beta = np.linalg.lstsq(X, np.log(y), rcond=None)[0]       # start from OLS on log(y)
        XtX_inv = np.linalg.pinv(X.T @ X)
        for it in range(maxiter):
            eta = X @ beta
            mu = np.exp(eta)
            z = eta + (y - mu) / mu
            new = XtX_inv @ X.T @ z
            if np.max(np.abs(new - beta)) < tol:
                beta = new
                break
            beta = new
        self.n_iter = it + 1
        self.params = beta
        self.nobs, self.k = n, p
        self.mu = np.exp(X @ beta)
        self.fittedvalues = self.mu
        self.resid_response = y - self.mu
        self.resid_pearson = (y - self.mu) / self.mu
        self.df_resid = n - p
        self.scale = float((self.resid_pearson ** 2).sum() / self.df_resid)   # dispersion phi
        d = 2 * (-np.log(y / self.mu) + (y - self.mu) / self.mu)
        self.deviance = float(d.sum())
        self.resid_deviance = np.sign(y - self.mu) * np.sqrt(np.maximum(d, 0))
        null_mu = y.mean()
        self.null_deviance = float((2 * (-np.log(y / null_mu) + (y - null_mu) / null_mu)).sum())
        self.pseudo_r2 = 1 - self.deviance / self.null_deviance      # deviance-based
        shape = 1 / self.scale
        self.llf = float(stats.gamma.logpdf(y, a=shape, scale=self.mu / shape).sum())
        self.aic = -2 * self.llf + 2 * (p + 1)
        self.bic = -2 * self.llf + np.log(n) * (p + 1)
        self.XtX_inv = XtX_inv
        self.cov_type = cov_type
        if cov_type == "nonrobust":
            self._finish(self.scale * XtX_inv)
        elif cov_type == "cluster":
            meat, G = _cluster_meat(X, self.resid_pearson, groups)
            c = G / (G - 1) * (n - 1) / (n - p)
            self._finish(c * XtX_inv @ meat @ XtX_inv, dist_df=G - 1)
            self.n_groups = G
        return self

    def predict(self, Xnew):
        return np.exp(np.asarray(Xnew, float) @ self.params)

    def prediction_interval(self, Xnew, alpha=0.05):
        """Gamma quantiles around the fitted mean (ignores parameter uncertainty)."""
        mu = self.predict(Xnew)
        shape = 1 / self.scale
        return (mu, stats.gamma.ppf(alpha / 2, a=shape, scale=mu / shape),
                stats.gamma.ppf(1 - alpha / 2, a=shape, scale=mu / shape))

    @property
    def leverage(self):
        return np.einsum("ij,jk,ik->i", self.X, self.XtX_inv, self.X)

    def cooks_distance(self):
        h = self.leverage
        return self.resid_pearson ** 2 / (self.scale * self.k) * h / (1 - h) ** 2

    def deviance_gof(self):
        """Scaled deviance vs chi-square(df_resid): a rough goodness-of-fit check."""
        stat = self.deviance / self.scale
        return stat, self.df_resid, float(stats.chi2.sf(stat, self.df_resid))


# ----------------------------------------------------------------------------- diagnostics
def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor for each column of X (without constant)."""
    out = {}
    Xv = X.values.astype(float)
    for j, c in enumerate(X.columns):
        y = Xv[:, j]
        others = np.column_stack([np.ones(len(X)), np.delete(Xv, j, axis=1)])
        beta = np.linalg.lstsq(others, y, rcond=None)[0]
        r2 = 1 - ((y - others @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out, name="VIF")


def reset_test(ols_res: OLS, powers=(2, 3)):
    """Ramsey RESET: F-test that powers of the fitted values add nothing."""
    yhat = ols_res.fittedvalues
    extra = np.column_stack([yhat ** p for p in powers])
    Xa = np.column_stack([ols_res.X, extra])
    beta = np.linalg.lstsq(Xa, ols_res.y, rcond=None)[0]
    ssr_u = float(((ols_res.y - Xa @ beta) ** 2).sum())
    q, df2 = len(powers), len(ols_res.y) - Xa.shape[1]
    F = ((ols_res.ssr - ssr_u) / q) / (ssr_u / df2)
    return F, float(stats.f.sf(F, q, df2))


def breusch_pagan(resid, X):
    """LM test for heteroscedasticity: regress e^2 on X (X includes const)."""
    e2 = np.asarray(resid) ** 2
    X = np.asarray(X, float)
    beta = np.linalg.lstsq(X, e2, rcond=None)[0]
    r2 = 1 - ((e2 - X @ beta) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
    lm = len(e2) * r2
    return lm, float(stats.chi2.sf(lm, X.shape[1] - 1))


def durbin_watson(resid):
    r = np.asarray(resid)
    return float((np.diff(r) ** 2).sum() / (r ** 2).sum())


def panel_ar1(resid, groups, time):
    """Within-entity AR(1) coefficient of residuals (regress e_t on e_{t-1} inside each country)."""
    df = pd.DataFrame({"e": resid, "g": np.asarray(groups), "t": np.asarray(time)}).sort_values(["g", "t"])
    df["e_lag"] = df.groupby("g")["e"].shift()
    d = df.dropna()
    rho = float((d.e * d.e_lag).sum() / (d.e_lag ** 2).sum())
    return rho, len(d)


def cluster_bootstrap(fit_fn, data: pd.DataFrame, group_col: str, n_boot=200, seed=42):
    """Resample whole clusters (countries) with replacement; fit_fn(df) -> 1-D array of params."""
    rng = np.random.default_rng(seed)
    groups = data[group_col].unique()
    idx = {g: np.where(data[group_col].values == g)[0] for g in groups}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        draws.append(fit_fn(data.iloc[rows]))
    return np.vstack(draws)


# ----------------------------------------------------------------------------- deployable wrapper
class StatModel:
    """Picklable Gamma-GLM pipeline: median imputation (training medians) -> design matrix
    (standardised main effects + interaction) -> Gamma GLM (log link)."""

    def __init__(self, features, interactions=(), cov_type="cluster"):
        self.features = list(features)
        self.interactions = list(interactions)        # list of (a, b) feature-name pairs
        self.cov_type = cov_type

    def _design(self, df):
        Z = df[self.features].astype(float).fillna(self.medians_)
        Z = (Z - self.means_) / self.sds_
        for a, b in self.interactions:
            Z[f"{a}:{b}"] = Z[a] * Z[b]
        return add_const(Z)

    def fit(self, df, y, groups=None):
        X = df[self.features].astype(float)
        self.medians_ = X.median()
        Xf = X.fillna(self.medians_)
        self.means_, self.sds_ = Xf.mean(), Xf.std(ddof=0)
        D = self._design(df)
        self.design_columns_ = list(D.columns)
        self.result_ = GammaGLM(y, D).fit(cov_type=self.cov_type, groups=groups)
        return self

    def predict(self, df):
        return self.result_.predict(self._design(df))

    def predict_interval(self, df, alpha=0.05):
        return self.result_.prediction_interval(self._design(df), alpha)

    def summary(self):
        return self.result_.summary_frame(exponentiate=True)
