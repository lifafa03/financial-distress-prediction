"""Automated tests for the research pipeline (brief §22). Run: .venv/bin/python -m pytest -q"""
import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.acquisition.audit import profile_table, sha256
from src.acquisition.ipeds_files import fiscal_year_code, parse_ipeds_name
from src.features.build_features import build as build_features, sdiv, streak
from src.labels.labels import followup_table, risk_rows, survival_intervals
from src.models.models import HazardModel, Prep, cumulative_risk
from src.preprocessing.extract import classify_cip, norm_cip
from src.preprocessing.panel import checked_merge, trailing_median


# ---------- filenames / years -------------------------------------------------------------
@pytest.mark.parametrize("name,fam,year,kind", [
    ("F2324_F2.zip", "F2", 2024, "data"), ("F1112_F2_Dict.zip", "F2", 2012, "dictionary"),
    ("EF2022A.zip", "EF_A", 2022, "data"), ("C2025_A.zip", "C_A", 2025, "data"),
    ("DRVEF122025.zip", "DRVEF12", 2025, "data"), ("EFFY2025.zip", "EFFY", 2025, "data"),
    ("HD2014 (1).zip", "HD", 2014, "data"), ("ef2012a_rv.csv", "EF_A", 2012, "data"),
    ("FLAGS2025_Dict.zip", "FLAGS", 2025, "dictionary"), ("IC2025.zip", "IC", 2025, "data"),
])
def test_year_extraction(name, fam, year, kind):
    p = parse_ipeds_name(name)
    assert (p.family, p.file_year, p.kind) == (fam, year, kind)


def test_non_ipeds_and_bad_span_rejected():
    assert parse_ipeds_name("resume.pdf") is None
    assert parse_ipeds_name("F2325_F2.zip") is None          # not a one-year fiscal span
    assert fiscal_year_code(2024) == "F2324"


# ---------- duplicate detection -----------------------------------------------------------
def test_duplicate_detection_by_hash(tmp_path):
    a, b, c = tmp_path / "a.zip", tmp_path / "a (1).zip", tmp_path / "c.zip"
    for p, payload in [(a, b"x,y\n1,2\n"), (b, b"x,y\n1,2\n"), (c, b"x,y\n1,3\n")]:
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("f.csv", payload)
    # zip metadata can differ, so compare member content hash as the audit does for members
    member = lambda p: hashlib.sha256(zipfile.ZipFile(p).read("f.csv")).hexdigest()
    assert member(a) == member(b) != member(c)
    assert len(sha256(a)) == 64


def test_profile_table_unitid_duplicates():
    df = pd.DataFrame({"UNITID": [1, 1, 2], "X": [1, 2, 3]})
    p = profile_table(df)
    assert p["has_unitid"] and p["n_unitid"] == 2 and p["dup_unitid_rows"] == 1


# ---------- joins --------------------------------------------------------------------------
def test_checked_merge_rejects_many_to_many():
    left = pd.DataFrame({"unitid": [1, 2], "year": [2020, 2020]})
    right = pd.DataFrame({"unitid": [1, 1], "year": [2020, 2020], "v": [1, 2]})
    with pytest.raises(AssertionError):
        checked_merge(left, right, ["unitid", "year"], "r", [])


def test_checked_merge_reports_unmatched():
    diag = []
    left = pd.DataFrame({"unitid": [1, 2], "year": [2020, 2020]})
    right = pd.DataFrame({"unitid": [1], "year": [2020], "v": [5]})
    out = checked_merge(left, right, ["unitid", "year"], "r", diag)
    assert out.has_r.tolist() == [True, False] and diag[0]["match_rate"] == 0.5


# ---------- enrollment / completions aggregation ------------------------------------------
def test_cip_parsing_and_classification():
    assert norm_cip("99") == ("99", "990000")
    assert norm_cip("52.0201") == ("52", "520201")
    assert norm_cip("11.0701") == ("11", "110701")
    assert classify_cip("14", "140101", set()) == "stem"
    assert classify_cip("11", "110701", {"110701"}) == "stem"
    assert classify_cip("51", "513801", set()) == "health"
    assert classify_cip("52", "520201", set()) == "business"
    assert classify_cip("24", "240101", set()) == "other"


def test_enrollment_total_uses_level_1_not_sum():
    ef = pd.DataFrame({"EFALEVEL": [1, 2, 12, 21], "EFTOTLT": [1000, 800, 200, 900]})
    total = ef.loc[ef.EFALEVEL == 1, "EFTOTLT"].iloc[0]
    assert total == 1000 and ef.EFTOTLT.sum() != total


# ---------- ratios / missing values --------------------------------------------------------
def test_safe_division_and_missing():
    a = pd.Series([1.0, 1.0, np.nan, -2.0])
    b = pd.Series([2.0, 0.0, 1.0, 4.0])
    r = sdiv(a, b)
    assert r[0] == 0.5 and np.isnan(r[1]) and np.isnan(r[2]) and r[3] == -0.5   # negative preserved


def _toy_panel():
    rows = []
    for y, (fall, rev, exp_) in zip(range(2015, 2021),
                                     [(1200, 100, 90), (1300, 100, 95), (1250, 100, 105),
                                      (1150, 100, 110), (1000, np.nan, np.nan), (850, 100, 120)]):
        rows.append(dict(unitid=1, year=y, fall_enrollment=fall, total_revenue=rev, total_expenses=exp_,
                         investment_return=0.0, tuition_revenue_net=50.0, endowment_eoy=10.0,
                         stem_completions=1, business_completions=1, health_completions=1, total_completions=4,
                         total_liabilities=10.0, total_assets=100.0, unrestricted_net_assets=20.0,
                         tuition_allowances=10.0, fall_first_time=100, annual_enrollment=1500,
                         has_f2=not np.isnan(rev)))
    return pd.DataFrame(rows)


def test_ratio_and_streak_features():
    f = build_features(_toy_panel()).set_index("year")
    assert f.loc[2015, "operating_margin"] == pytest.approx(0.10)
    assert f.loc[2015, "tuition_dependence"] == pytest.approx(0.5)
    assert np.isnan(f.loc[2019, "operating_margin"])               # missing stays missing, not 0
    assert f.enroll_decline_streak.tolist() == [0, 0, 1, 2, 3, 4]
    # deficits 2017, 2018; 2019 missing -> NaN and the streak restarts in 2020
    assert f.loc[2018, "deficit_streak"] == 2 and np.isnan(f.loc[2019, "deficit_streak"]) and f.loc[2020, "deficit_streak"] == 1


def test_rolling_features_do_not_use_future():
    p = _toy_panel()
    f1 = build_features(p).set_index("year")
    p2 = p.copy()
    p2.loc[p2.year == 2020, ["fall_enrollment", "total_revenue"]] = [5, 999]
    f2 = build_features(p2).set_index("year")
    cols = ["enroll_decline_streak", "deficit_streak", "core_margin_volatility_3y", "enroll_change_3y"]
    pd.testing.assert_frame_equal(f1.loc[:2019, cols], f2.loc[:2019, cols])


def test_gap_breaks_lags():
    p = _toy_panel()
    p = p[p.year != 2017]
    f = build_features(p).set_index("year")
    assert f.loc[2018, "enroll_change_3y"] == pytest.approx(np.log(1150 / 1200))  # t-3 = 2015 present
    assert np.isnan(f.loc[2020, "enroll_change_3y"])                # t-3 = 2017 absent -> undefined
    assert np.isnan(f.loc[2018, "revenue_expense_growth_gap"])      # needs 2017, which is absent
    assert f.loc[2018, "enroll_decline_streak"] == 0                # gap breaks the streak


def test_trailing_median_point_in_time():
    s = pd.Series([100, 300, 5000, 6000])
    assert trailing_median(s, 3).tolist() == [100, 200, 300, 5000]


# ---------- labels / censoring -------------------------------------------------------------
def _label_inputs():
    hd = pd.DataFrame({"unitid": [1, 1, 2, 2, 3], "hd_year": [2024, 2025, 2024, 2025, 2019]})
    ev = pd.DataFrame({"unitid": [1], "event_type": ["closure"], "effective_date": [pd.Timestamp("2023-05-31")]})
    cand = pd.DataFrame({"unitid": [], "status": []})
    fu = followup_table(hd, ev, cand)
    feats = pd.DataFrame({"unitid": [1] * 4 + [2] * 2 + [3] * 2,
                          "year": [2019, 2020, 2021, 2022, 2021, 2022, 2017, 2018],
                          "eligible": True, "institution_name": "x"})
    return feats, fu


def test_event_labels_and_post_event_exclusion():
    feats, fu = _label_inputs()
    r = risk_rows(feats, fu, lag=1).set_index(["unitid", "year"])
    # institution 1, event 2023-05-31; lag 1 -> origin = t + 2
    assert r.loc[(1, 2020), "y2"] == 1          # origin 2022, window 2022-2023
    assert r.loc[(1, 2021), "y2"] == 1          # origin 2023
    assert r.loc[(1, 2019), "y2"] == 0          # origin 2021, window 2021-2022: no event
    assert (1, 2022) not in r.index             # origin 2024 is after the event -> not at risk


def test_right_censoring_unknown_not_negative():
    feats, fu = _label_inputs()
    r = risk_rows(feats, fu, lag=1).set_index(["unitid", "year"])
    # institution 3 last seen in HD2019 -> follow-up ends 2019-12-31
    assert not r.loc[(3, 2018), "known2"] and np.isnan(r.loc[(3, 2018), "y2"])
    assert not r.loc[(3, 2017), "known2"]       # window 2019-2020 not fully observed
    # institution 2 active through 2026 -> origin 2023 window 2023-2024 known negative
    assert r.loc[(2, 2021), "known2"] and r.loc[(2, 2021), "y2"] == 0


def test_survival_intervals_exclude_censored():
    feats, fu = _label_inputs()
    s = survival_intervals(risk_rows(feats, fu, lag=1))
    assert s.known1.all() and set(s.event.unique()) <= {0, 1}
    assert s[s.unitid == 1].event.sum() == 1


def test_two_year_cumulative_risk():
    assert cumulative_risk(0.1, 0.2) == pytest.approx(1 - 0.9 * 0.8)
    assert cumulative_risk(0.0, 0.0) == 0.0
    h = np.array([0.05, 0.3])
    assert np.all(cumulative_risk(h, h) >= h)


# ---------- temporal splits / leakage ------------------------------------------------------
def test_temporal_split_integrity_and_no_target_features():
    from src.evaluation.run_experiments import EXPERIMENTS, FORBIDDEN
    for name, (_, feats, _) in EXPERIMENTS.items():
        assert not FORBIDDEN & set(feats), name
        assert not any(k in f for f in feats for k in ("event", "closure", "successor", "target"))


def test_prep_fitted_on_train_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]})
    te = pd.DataFrame({"a": [100.0, np.nan]})
    p = Prep(["a"], scale=False).fit(tr)
    out = p.transform(te)
    assert out[1, 0] == 2.0                      # imputed with the TRAINING median
    assert out[0, 0] <= 3.0                      # clipped at the TRAINING 99th percentile


def test_hazard_model_two_year_risk_exceeds_one_year():
    rng = np.random.default_rng(0)
    n = 2000
    ints = pd.DataFrame({"x": rng.normal(size=n), "interval_year": rng.integers(2014, 2024, n)})
    ints["event"] = (rng.random(n) < 1 / (1 + np.exp(-(-4 + 1.5 * ints.x)))).astype(int)
    m = HazardModel(["x"], penalized=False).fit(ints)
    rows = pd.DataFrame({"x": [0.0, 2.0], "origin_year": [2024, 2024]})
    r2, h1 = m.predict_risk2(rows), m.predict_hazard1(rows)
    assert np.all(r2 > h1) and r2[1] > r2[0]
    assert m.m.coef_[2] == pytest.approx(1.5, abs=0.5)


# ---------- audit corrections (D-25, D-27) --------------------------------------------------
def test_censoring_at_analysis_date_truncates_last_window():
    from src.labels.labels import ANALYSIS_DATE
    feats, fu = _label_inputs()
    assert fu.loc[2, "followup_end"] == ANALYSIS_DATE == pd.Timestamp("2026-12-13")
    f2 = pd.concat([feats, pd.DataFrame({"unitid": [2], "year": [2023], "eligible": True, "institution_name": "x"})])
    r = risk_rows(f2, fu, lag=1).set_index(["unitid", "year"])
    row = r.loc[(2, 2023)]                       # origin 2025, nominal window 2025-2026
    assert row.window2_truncated and row.window2_obs_end == ANALYSIS_DATE
    assert row.known2 and row.y2 == 0           # observed (truncated) through 13 Dec 2026


def test_pending_event_window_past_analysis_date_unknown():
    hd = pd.DataFrame({"unitid": [5, 5], "hd_year": [2024, 2025]})
    ev = pd.DataFrame({"unitid": [], "event_type": [], "effective_date": pd.to_datetime([])})
    cand = pd.DataFrame({"unitid": [5], "status": ["announced_not_completed"]})
    fu = followup_table(hd, ev, cand)
    feats = pd.DataFrame({"unitid": [5, 5], "year": [2021, 2023], "eligible": True, "institution_name": "x"})
    r = risk_rows(feats, fu, lag=1).set_index(["unitid", "year"])
    assert r.loc[(5, 2021), "known2"] and r.loc[(5, 2021), "y2"] == 0   # window 2023-2024 complete
    assert not r.loc[(5, 2023), "known2"]                                # window runs past 13 Dec 2026


def test_event_after_analysis_date_not_counted():
    from src.labels.labels import ANALYSIS_DATE
    hd = pd.DataFrame({"unitid": [6], "hd_year": [2025]})
    ev = pd.DataFrame({"unitid": [6], "event_type": ["closure"], "effective_date": [pd.Timestamp("2026-12-20")]})
    fu = followup_table(hd, ev, pd.DataFrame({"unitid": [], "status": []}))
    feats = pd.DataFrame({"unitid": [6], "year": [2023], "eligible": True, "institution_name": "x"})
    r = risk_rows(feats, fu, lag=1)
    assert r.y2.iloc[0] == 0 or np.isnan(r.y2.iloc[0])                   # never a positive after D-25


def _toy_pred():
    # two origins, 10 rows each; event institution 1 flagged at origin 2020 only (event in 2023)
    rows = []
    for o in (2020, 2021):
        for u in range(1, 11):
            y = 1.0 if (u == 1 and o == 2021) or (u == 2 and o == 2021) else 0.0
            risk = {1: 0.9 if o == 2020 else 0.01, 2: 0.95 if o == 2021 else 0.02}.get(u, 0.1 + u / 100)
            rows.append(dict(unitid=u, origin_year=o, origin_date=pd.Timestamp(f"{o}-01-01"), y2=y, risk=risk,
                             event_date=pd.Timestamp("2023-03-01") if u == 1 else (pd.Timestamp("2022-06-01") if u == 2 else pd.NaT)))
    return pd.DataFrame(rows)


def test_capture_definitions_differ_as_documented():
    from src.evaluation.metrics import summarize
    s = summarize(_toy_pred())
    # A: flagged at an origin whose window contains the event -> only institution 2
    assert s["inst_capture_top10"] == pytest.approx(0.5)
    # B: flagged at any test origin on or before the event -> institutions 1 and 2
    assert s["inst_anyflag_caught_top10"] == 2


def test_bootstrap_requires_identical_cohorts():
    from src.evaluation.metrics import cluster_bootstrap
    a = _toy_pred()
    b = a.iloc[1:].copy()
    with pytest.raises(AssertionError):
        cluster_bootstrap({"m1": a, "m2": b}, B=5)


def test_window_beyond_analysis_year_not_known_negative():
    # found by the D-25 label comparison: a 2026-2027 window must not become a known negative
    feats, fu = _label_inputs()
    f2 = pd.concat([feats, pd.DataFrame({"unitid": [2], "year": [2024], "eligible": True, "institution_name": "x"})])
    r = risk_rows(f2, fu, lag=1).set_index(["unitid", "year"])
    assert not r.loc[(2, 2024), "known2"] and np.isnan(r.loc[(2, 2024), "y2"])   # origin 2026


def test_variant_prep_matches_primary_and_disables_winsor():
    from src.evaluation.controlled_variants import with_q
    tr = pd.DataFrame({"operating_margin": np.r_[np.linspace(-1, 1, 199), 50.0]})
    te = pd.DataFrame({"operating_margin": [100.0]})
    a = Prep(["operating_margin"], scale=False).fit(tr).transform(te)
    b = with_q((0.01, 0.99))(["operating_margin"], scale=False).fit(tr).transform(te)
    c = with_q(None)(["operating_margin"], scale=False).fit(tr).transform(te)
    assert a[0, 0] == b[0, 0] < 100.0 and c[0, 0] == 100.0


def test_feature_groups_partition_enhanced_additions():
    from src.evaluation.controlled_variants import GROUPS
    from src.features.build_features import ENHANCED_NEW
    parts = [f for k, v in GROUPS.items() if k not in ("A0_baseline", "A5_all21") for f in v]
    assert sorted(parts) == sorted(ENHANCED_NEW) and len(parts) == len(set(parts)) == 11


def test_nonpositive_revenue_treatment_changes_only_the_two_ratios(monkeypatch):
    """D-36: only operating_margin and tuition_dependence, and only where total revenue <= 0, become missing."""
    import src.evaluation.negative_revenue_sensitivity as nrs
    rows = pd.DataFrame({"unitid": [1, 1, 2], "year": [2018, 2019, 2018],
                         "operating_margin": [0.1, 5.0, -0.2], "tuition_dependence": [0.6, -3.0, 0.7],
                         "liabilities_to_assets": [0.3, 0.4, 0.5]})
    panel = pd.DataFrame({"unitid": [1, 1, 2], "year": [2018, 2019, 2018], "total_revenue": [100.0, -20.0, 0.0]})
    monkeypatch.setattr(nrs.pd, "read_parquet", lambda *a, **k: panel)
    v, mask = nrs.nonpositive_revenue_rows(rows)
    assert mask.tolist() == [False, True, True]
    assert v.loc[mask.to_numpy(), nrs.RATIOS].isna().all().all()
    assert v.loc[~mask.to_numpy(), nrs.RATIOS].equals(rows.loc[~mask.to_numpy(), nrs.RATIOS])
    assert v.liabilities_to_assets.equals(rows.liabilities_to_assets)
    assert list(v.columns) == list(rows.columns)


def test_core_margin_missing_when_core_revenue_nonpositive():
    """The investment-return-excluded profitability proxy is undefined when core revenue <= 0."""
    core_rev = pd.Series([100.0, 0.0, -5.0])
    exp_ = pd.Series([90.0, 10.0, 10.0])
    m = sdiv(core_rev - exp_, core_rev.where(core_rev > 0))
    assert m.iloc[0] == pytest.approx(0.1)
    assert m.iloc[1:].isna().all()
