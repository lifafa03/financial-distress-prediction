"""Origin-specific E4 fits and scoring (build time only; the running app never fits a model).

Historical mode: for each test origin O of the primary run, re-fit the frozen E4 specification
(HazardModel(ENHANCED, penalized=False) on survival intervals with interval_year <= O - 1, exactly as
src/evaluation/run_experiments.rolling) and keep the fit only if its predictions reproduce the saved
out-of-time predictions. Displayed historical scores are always the SAVED values.

Latest mode: the same rule at origin 2026 (FY2024 predictors, intervals <= 2025): an application-
serving instance of the frozen specification, with no tuning or feature changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from services import research_link  # noqa: F401  (puts the research project on sys.path)
from services.explainability import decompose, reference_sensitivity, transform
from src.features.build_features import ENHANCED
from src.models.models import HazardModel

TOL = 1e-10


def fit_origin(intervals: pd.DataFrame, origin: int) -> HazardModel:
    tr = intervals[intervals.interval_year <= origin - 1]
    assert tr.window1_end.max() < pd.Timestamp(f"{origin}-01-01"), "training interval not observed before origin"
    return HazardModel(ENHANCED, penalized=False).fit(tr)


def params(m: HazardModel, origin: int, n_train: int, n_events: int) -> tuple[pd.DataFrame, dict]:
    p = m.prep
    coef = m.m.coef_
    feats = pd.DataFrame(dict(origin_year=origin, feature=ENHANCED, beta=coef[2:],
                              winsor_lo=[p.bounds.get(c, (np.nan, np.nan))[0] for c in ENHANCED],
                              winsor_hi=[p.bounds.get(c, (np.nan, np.nan))[1] for c in ENHANCED],
                              train_median=[p.med[c] for c in ENHANCED], train_mean=[p.mu[c] for c in ENHANCED],
                              train_sd=[p.sd[c] for c in ENHANCED]))
    head = dict(origin_year=origin, intercept=coef[0], time_coef=coef[1], converged=bool(m.m.converged_),
                train_intervals=n_train, train_events=n_events, train_interval_years=f"<= {origin - 1}")
    return feats, head


def score(rows: pd.DataFrame, fp: pd.DataFrame, head: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact decomposition for `rows` (one origin) from extracted parameters (not from the model object),
    so that the stored parameters are proven to reproduce the scores."""
    f = fp.set_index("feature")
    lo = f.winsor_lo.dropna().to_dict()
    hi = f.winsor_hi.dropna().to_dict()
    filled, z, imputed, wins = transform(rows, ENHANCED, lo, hi, f.train_median.to_dict(),
                                         f.train_mean.to_dict(), f.train_sd.to_dict())
    dec, contrib = decompose(z, f.beta[ENHANCED], head["intercept"], head["time_coef"], rows.origin_year.to_numpy())
    sens = reference_sensitivity(dec, contrib)
    long = []
    for c in ENHANCED:
        long.append(pd.DataFrame(dict(unitid=rows.unitid.values, origin_year=rows.origin_year.values, feature=c,
                                      raw_value=rows[c].astype(float).values, model_value=filled[c].values,
                                      z=z[c].values, beta=f.beta[c], contribution=contrib[c].values,
                                      imputed=imputed[c].values, winsorized=wins[c].values,
                                      train_reference=f.train_mean[c], train_median=f.train_median[c],
                                      sensitivity_pp=sens[c].values)))
    return dec, pd.concat(long, ignore_index=True)


def relative_position(risk: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Percentile within the same-origin cohort (share with risk <= own, %) and the research top-decile
    flag (src/evaluation/metrics.topk_flags: rank(method='first') <= ceil(0.10 * n))."""
    pct = risk.rank(method="max", pct=True) * 100.0
    r = risk.rank(ascending=False, method="first")
    return pct, r <= np.ceil(0.10 * len(risk))
