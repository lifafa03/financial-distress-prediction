"""Model definitions. Every transformation is fitted on training data only.

* Preprocessor: winsorize selected ratio features at the training 1st/99th percentiles, then
  median-impute (training medians), then (for the hazard models) standardize.
* HGB benchmark: HistGradientBoostingClassifier with the prior study's hyper-parameters
  (depth 3, 200 iterations, learning rate 0.05, L2 1.0, seed 42), not tuned here.
* Discrete-time logistic hazard: logit h(j|x) = a + g*(j - 2020) + b'x on institution-year
  at-risk intervals. Plan A = unpenalized maximum likelihood; Plan B = L2-penalized, with the
  penalty chosen by an inner temporal validation inside the training window.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import log_loss

SEED = 42
TIME_CENTER = 2020.0
TIME_SCALE = 5.0
NO_WINSOR = {"log_endowment", "log_enrollment", "stem_share", "business_share", "health_share",
             "enroll_decline_streak", "deficit_streak"}


class Prep:
    def __init__(self, features: list[str], scale: bool):
        self.features, self.scale = features, scale

    def fit(self, X: pd.DataFrame):
        X = X[self.features].astype(float)
        self.bounds = {c: (X[c].quantile(0.01), X[c].quantile(0.99)) for c in self.features if c not in NO_WINSOR}
        Xw = self._clip(X)
        # A feature with no training observations (e.g. 3-year change in the first panel years)
        # gets a constant 0: it carries no information in that fit rather than producing NaN.
        self.empty = [c for c in self.features if X[c].notna().sum() == 0]
        self.med = Xw.median().fillna(0.0)
        Xi = Xw.fillna(self.med)
        self.mu, self.sd = Xi.mean(), Xi.std(ddof=0).replace(0, 1.0)
        return self

    def _clip(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds.items():
            if pd.notna(lo):
                X[c] = X[c].clip(lo, hi)
        return X

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xi = self._clip(X[self.features].astype(float)).fillna(self.med)
        if self.scale:
            Xi = (Xi - self.mu) / self.sd
        return Xi.values


class HGBModel:
    name = "HGB"

    def __init__(self, features):
        self.features = features

    def fit(self, rows: pd.DataFrame):
        self.prep = Prep(self.features, scale=False).fit(rows)
        self.m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                                l2_regularization=1.0, random_state=SEED)
        self.m.fit(self.prep.transform(rows), rows.y2.astype(int))
        return self

    def predict_risk2(self, rows: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self.prep.transform(rows))[:, 1]


class HazardModel:
    """Discrete-time logistic hazard on annual at-risk intervals."""

    def __init__(self, features, penalized: bool):
        self.features, self.penalized = features, penalized
        self.name = "Hazard-L2" if penalized else "Hazard"

    def _design(self, X: np.ndarray, years) -> np.ndarray:
        t = (np.asarray(years, dtype=float) - TIME_CENTER) / TIME_SCALE
        return np.column_stack([t, X])

    def _fit_lr(self, Z, y, C):
        """C = None: unpenalized ML (Plan A). C > 0: L2 penalty sum(b^2) / (2C) on the financial
        covariates only (intercept and time trend unpenalized)."""
        return _L2Logit(None if C is None else 1.0 / C).fit(Z, y)

    def fit(self, intervals: pd.DataFrame):
        self.prep = Prep(self.features, scale=True).fit(intervals)
        y = intervals.event.values
        Z = self._design(self.prep.transform(intervals), intervals.interval_year)
        self.C = None
        if self.penalized:
            # inner temporal validation: last two interval years of the training window
            last = intervals.interval_year.max()
            tr, va = intervals.interval_year <= last - 2, intervals.interval_year > last - 2
            best = (np.inf, 1.0)
            if va.any() and intervals.loc[va, "event"].sum() > 0 and intervals.loc[tr, "event"].sum() > 0:
                p_in = Prep(self.features, scale=True).fit(intervals[tr])
                Ztr = self._design(p_in.transform(intervals[tr]), intervals.interval_year[tr])
                Zva = self._design(p_in.transform(intervals[va]), intervals.interval_year[va])
                for C in (0.01, 0.03, 0.1, 0.3, 1.0):
                    m = self._fit_lr(Ztr, y[tr.values], C)
                    ll = log_loss(y[va.values], m.predict_proba(Zva)[:, 1], labels=[0, 1])
                    best = min(best, (ll, C))
            self.C = best[1]
        self.m = self._fit_lr(Z, y, self.C)
        return self

    def hazard(self, rows: pd.DataFrame, interval_years) -> np.ndarray:
        Z = self._design(self.prep.transform(rows), interval_years)
        return self.m.predict_proba(Z)[:, 1]

    def predict_risk2(self, rows: pd.DataFrame) -> np.ndarray:
        """Two-year cumulative risk from origin o, holding covariates fixed and letting the
        baseline time effect advance: 1 - (1 - h(o)) * (1 - h(o+1))."""
        h1 = self.hazard(rows, rows.origin_year)
        h2 = self.hazard(rows, rows.origin_year + 1)
        return cumulative_risk(h1, h2)

    def predict_hazard1(self, rows):
        return self.hazard(rows, rows.origin_year)


class _L2Logit:
    """Logistic regression by maximum (penalized) likelihood, solved with L-BFGS.
    Column 0 of Z is the time trend; an intercept is added. Neither is penalized."""

    def __init__(self, lam: float | None):
        self.lam = lam or 0.0

    def fit(self, Z, y):
        from scipy.optimize import minimize
        X = np.column_stack([np.ones(len(Z)), Z])
        y = np.asarray(y, float)
        pen = np.ones(X.shape[1])
        pen[:2] = 0.0

        def f(b):
            eta = X @ b
            ll = np.sum(y * eta - np.logaddexp(0, eta))
            p = 1 / (1 + np.exp(-eta))
            g = X.T @ (y - p)
            return -ll + 0.5 * self.lam * np.sum(pen * b * b), -g + self.lam * pen * b

        b0 = np.zeros(X.shape[1])
        b0[0] = np.log(max(y.mean(), 1e-4) / (1 - max(y.mean(), 1e-4)))
        r = minimize(f, b0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000))
        self.coef_, self.converged_ = r.x, r.success
        return self

    def predict_proba(self, Z):
        eta = np.column_stack([np.ones(len(Z)), Z]) @ self.coef_
        p = 1 / (1 + np.exp(-eta))
        return np.column_stack([1 - p, p])


def cumulative_risk(h1, h2):
    h1, h2 = np.asarray(h1, float), np.asarray(h2, float)
    return 1.0 - (1.0 - h1) * (1.0 - h2)
