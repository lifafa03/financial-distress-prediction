"""Dashboard-specific tests (the 39 research tests in tests/ are separate and unchanged).
Run from the project root:  dashboard/.venv/bin/python -m pytest -p no:cacheprovider dashboard/tests -v
Numbers in the test names refer to the testing requirements of the dashboard brief."""
from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True
DASH = Path(__file__).resolve().parents[1]
ROOT = DASH.parent
sys.path.insert(0, str(DASH))

from services.assessment import assessment_markdown  # noqa: E402
from services.explainability import expit, transform  # noqa: E402
from services.institution_registry import search  # noqa: E402

ART = DASH / "artifacts"
RUN = (ROOT / "results/runs/LATEST_lag1.txt").read_text().strip()
BSC = 100937  # Birmingham-Southern College (verified closure 2024)


@pytest.fixture(scope="module")
def reg():
    return pd.read_parquet(ART / "registry.parquet")


@pytest.fixture(scope="module")
def pred():
    return pd.read_parquet(ART / "predictions.parquet")


@pytest.fixture(scope="module")
def con():
    return pd.read_parquet(ART / "contributions.parquet")


@pytest.fixture(scope="module")
def saved():
    return pd.read_parquet(ROOT / f"results/runs/{RUN}/oot_predictions_E4_Hazard_enhanced.parquet")


@pytest.fixture(scope="module")
def params():
    return pd.read_parquet(ART / "model_feature_params.parquet"), pd.read_csv(ART / "model_fits.csv")


# 1
def test_01_search_returns_correct_unitid(reg):
    assert search(reg, "Birmingham-Southern").iloc[0].unitid == BSC
    assert search(reg, "birmingham southern college").iloc[0].unitid == BSC
    assert search(reg, str(BSC)).unitid.tolist() == [BSC]
    # former/alternative names are searchable
    alt = reg[reg.alternative_names.str.len() > 0].iloc[0]
    first_alt = alt.alternative_names.split("; ")[0]
    assert alt.unitid in search(reg, first_alt, limit=500).unitid.tolist()


# 2
def test_02_duplicate_names_are_disambiguated(reg):
    dup = reg[reg.duplicated("institution_name", keep=False)]
    assert len(dup) > 0
    assert reg.search_label.is_unique
    name = dup.institution_name.iloc[0]
    hits = search(reg, name, limit=500)
    expected = set(reg[reg.institution_name == name].unitid)
    assert expected <= set(hits.unitid)
    for _, r in hits[hits.unitid.isin(expected)].iterrows():
        assert f"UNITID {r.unitid}" in r.search_label and str(r.state) in r.search_label


# 3
def test_03_unsupported_institutions_get_no_score(reg, pred):
    never = set(reg[~reg.ever_eligible].unitid)
    assert never and not (set(pred.unitid) & never)
    # historical estimates only for institution-years that were eligible private not-for-profit four-year records
    panel = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet",
                            columns=["unitid", "year", "eligible", "institution_control", "institution_level"])
    m = pred.merge(panel, left_on=["unitid", "predictor_year"], right_on=["unitid", "year"], how="left")
    assert m.eligible.eq(True).all() and (m.institution_control == 2).all() and (m.institution_level == 1).all()
    # the application forecast is not extended to institutions that are no longer private not-for-profit
    hd = pd.read_parquet(ROOT / "data/interim/hd.parquet", columns=["unitid", "hd_year", "institution_control"])
    c25 = hd[hd.hd_year == 2025].set_index("unitid").institution_control
    assert (pred[pred["mode"] == "latest"].unitid.map(c25) == 2).all()
    assert (reg[~reg.ever_eligible].exclusion_reason.str.len() > 0).all()
    uab = search(reg, "University of Alabama at Birmingham").iloc[0]
    assert uab.control == "Public" and uab.unitid not in set(pred.unitid)
    md = assessment_markdown(uab, None, pd.DataFrame(), "test")
    assert "No validated model estimate is available" in md and "%" not in md.split("## Risk estimate")[1]


# 4
def test_04_historical_scores_equal_saved_predictions(pred, saved):
    h = pred[pred["mode"] == "historical"].merge(saved, on=["unitid", "origin_year"], suffixes=("", "_saved"))
    assert len(h) == len(saved) == (pred["mode"] == "historical").sum()
    assert (h.display_risk2.to_numpy() == h.risk.to_numpy()).all()          # exact, not recomputed
    assert (h.display_hazard_y1.to_numpy() == h.hazard1.to_numpy()).all()
    assert np.nanmax(np.abs(h.risk2 - h.risk)) < 1e-10                       # verified refit agrees


# 5
def test_05_annual_hazards_reconstruct_two_year_probability(pred):
    r = 1 - (1 - pred.hazard_y1) * (1 - pred.hazard_y2)
    assert np.abs(r - pred.risk2).max() < 1e-14
    assert np.abs(pred.display_risk2 - pred.risk2).max() < 1e-10


# 6
def test_06_contributions_reconstruct_linear_predictor(pred, con):
    s = con.groupby(["mode", "origin_year", "unitid"]).contribution.sum()
    p = pred.set_index(["mode", "origin_year", "unitid"])
    assert np.abs(s.reindex(p.index) - p.feature_sum).max() < 1e-12
    eta1 = p.intercept + p.time_effect_y1 + p.feature_sum
    eta2 = p.intercept + p.time_effect_y2 + p.feature_sum
    assert np.abs(eta1 - p.eta_y1).max() < 1e-12 and np.abs(eta2 - p.eta_y2).max() < 1e-12
    assert np.abs(expit(eta1) - p.hazard_y1).max() < 1e-15
    assert (con.contribution - con.beta * con.z).abs().max() < 1e-12


# 7
def test_07_explanations_use_origin_specific_coefficients(con, params, pred):
    fp, fits = params
    m = con.merge(fp, on=["origin_year", "feature"], suffixes=("", "_fit"))
    assert len(m) == len(con) and (m.beta == m.beta_fit).all()
    # origin-specific, not one full-sample model
    b = fp.pivot(index="origin_year", columns="feature", values="beta")
    assert b.nunique().min() == len(b)
    # z recomputed from raw values with that origin's training-fitted preprocessing
    for o, g in con.groupby("origin_year"):
        f = fp[fp.origin_year == o].set_index("feature")
        wide = g.pivot(index="unitid", columns="feature", values="raw_value")
        _, z, _, _ = transform(wide, list(f.index), f.winsor_lo.dropna().to_dict(), f.winsor_hi.dropna().to_dict(),
                               f.train_median.to_dict(), f.train_mean.to_dict(), f.train_sd.to_dict())
        zz = g.pivot(index="unitid", columns="feature", values="z")[list(f.index)]
        assert np.abs(z - zz).max().max() < 1e-12
    # independent re-fit of one origin with the frozen research code reproduces the stored parameters
    from services.research_link import ROOT as R  # noqa: F401
    from src.features.build_features import ENHANCED
    from src.labels.labels import survival_intervals
    from src.models.models import HazardModel
    rows = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    ints = survival_intervals(rows)
    mdl = HazardModel(ENHANCED, penalized=False).fit(ints[ints.interval_year <= 2020 - 1])
    f = fp[fp.origin_year == 2020].set_index("feature").loc[ENHANCED]
    assert np.abs(mdl.m.coef_[2:] - f.beta.to_numpy()).max() < 1e-12
    assert abs(mdl.m.coef_[0] - fits.set_index("origin_year").loc[2020, "intercept"]) < 1e-12


# 8
def test_08_percentile_uses_same_origin_population(pred, saved):
    for (mode, o), g in pred.groupby(["mode", "origin_year"]):
        pct = g.display_risk2.rank(method="max", pct=True) * 100
        assert np.allclose(pct, g.percentile) and (g.cohort_size == len(g)).all()
        if mode == "historical":
            assert len(g) == (saved.origin_year == o).sum()


# 9
def test_09_top_decile_reproduces_research_convention(pred, saved):
    from services.research_link import ROOT as R  # noqa: F401
    from src.evaluation.metrics import topk_flags
    ref = saved.assign(flag=topk_flags(saved, 0.10))
    h = pred[pred["mode"] == "historical"].merge(ref[["unitid", "origin_year", "flag"]], on=["unitid", "origin_year"])
    assert (h.top_decile == h.flag).all()
    for _, g in pred.groupby(["mode", "origin_year"]):
        assert g.top_decile.sum() == math.ceil(0.10 * len(g))
    caught = h[(h.top_decile) & (h.observed_y2 == 1)].unitid.nunique()
    ms = pd.read_csv(ROOT / f"results/runs/{RUN}/metrics_summary.csv")
    assert caught == int(ms[(ms.model == "E4_Hazard_enhanced") & (ms.design == "rolling_origin")].inst_caught_top10.iloc[0]) == 56


# 10
def test_10_no_closed_institution_gets_active_forecast(pred, reg):
    ev = reg.set_index("unitid").event_date
    lat = pred[pred["mode"] == "latest"]
    d = lat.unitid.map(ev)
    assert not (d.notna() & (d <= pd.Timestamp("2026-12-13"))).any()
    h = pred[pred["mode"] == "historical"]
    dh = h.unitid.map(ev)
    assert not (dh.notna() & (dh < pd.to_datetime(h.origin_year.astype(str) + "-01-01"))).any()
    excl = pd.read_csv(ART / "latest_forecast_exclusions.csv")
    assert not set(excl.unitid) & set(lat.unitid)
    assert set(reg[reg.latest_forecast_status.str.startswith("excluded")].unitid).isdisjoint(lat.unitid)


# 11
def test_11_missing_and_imputed_features_flagged(con, params):
    fp, _ = params
    assert (con.imputed == con.raw_value.isna()).all()
    imp = con[con.imputed].merge(fp, on=["origin_year", "feature"])
    assert len(imp) > 0 and np.allclose(imp.model_value, imp.train_median_y if "train_median_y" in imp else imp.train_median)
    m = con.merge(fp[["origin_year", "feature", "winsor_lo", "winsor_hi"]], on=["origin_year", "feature"])
    outside = m.raw_value.notna() & ((m.raw_value < m.winsor_lo) | (m.raw_value > m.winsor_hi))
    assert (m.winsorized == outside).all()
    obs = con.groupby(["mode", "origin_year", "unitid"]).raw_value.count()
    p = pd.read_parquet(ART / "predictions.parquet").set_index(["mode", "origin_year", "unitid"]).n_features_observed
    assert (obs.reindex(p.index) == p).all()


# 12
def test_12_coverage_counts_match_artifacts(reg, pred):
    cov = pd.read_csv(ART / "coverage_summary.csv").set_index("measure")["count"]
    get = lambda s: int(cov[[m for m in cov.index if m.strip().startswith(s)][0]])
    panel = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet", columns=["unitid", "year", "eligible"])
    assert get("Searchable institutions (UNITIDs") == len(reg) == reg.unitid.nunique()
    assert get("Historically eligible institutions (any") == reg.ever_eligible.sum() == panel[panel.eligible].unitid.nunique() == 990
    assert get("Eligible institution-years") == int(panel.eligible.sum()) == 10972
    h = pred[pred["mode"] == "historical"]
    assert get("Institutions with saved historical") == h.unitid.nunique()
    assert get("Historical institution-origin estimates") == len(h) == 6583
    lat = pred[pred["mode"] == "latest"]
    assert get("Institutions scored for the latest forecast") == len(lat) == 792
    rr = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet", columns=["origin_year"])
    assert get("Institutions eligible for the latest forecast") == int((rr.origin_year == 2026).sum())
    assert get("Historically eligible institutions not scored") == 990 - len(lat) == \
        get("with a verified event before") + get("excluded from the origin-2026") + get("not eligible in FY2024")


# 13
def test_13_no_research_artifact_modified():
    base = (ART / "research_sha256_baseline.txt").read_text().splitlines()
    assert len(base) > 900
    changed = []
    for line in base:
        h, p = line.split("  ", 1)
        f = ROOT / p
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            changed.append(p)
    assert changed == [], changed


# 14
@pytest.mark.parametrize("page", ["pages/0_home.py", "pages/0b_how_to_use.py", "pages/1a_assessment.py",
                                  "pages/1_risk_explorer.py", "pages/2_financial_intelligence.py", "pages/3_explainable_risk.py",
                                  "pages/6_compare.py", "pages/4_sector_overview.py", "pages/7_data_resources.py",
                                  "pages/5_methodology.py"])
def test_14_all_pages_load(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=180)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("This dashboard provides research-based estimates" in m.value for m in at.markdown)


# 15
def test_15_download_matches_displayed_institution(pred, con, reg):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=180)
    at.run()
    at.switch_page("pages/1_risk_explorer.py").run()
    shown = [m.value for m in at.markdown if m.value.startswith("#### ")][0]
    u = at.session_state["unitid"]
    mode, o = at.session_state["mode"], at.session_state["origin"]
    inst = reg[reg.unitid == u].iloc[0]
    fc = pred[(pred.unitid == u) & (pred["mode"] == mode) & (pred.origin_year == o)].iloc[0]
    c = con[(con.unitid == u) & (con["mode"] == mode) & (con.origin_year == o)]
    md = assessment_markdown(inst, fc, c, "test")
    assert inst.institution_name in shown and md.startswith(f"# Institution assessment: {inst.institution_name}")
    assert f"UNITID {u}" in md
    shown_risk = f"{100 * fc.display_risk2:.2f}%"
    assert any(shown_risk in m.value for m in at.markdown) and shown_risk in md
    assert re.search(rf"Forecast origin: 1 January {o}", md)
