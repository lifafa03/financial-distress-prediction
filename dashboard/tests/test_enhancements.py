"""Tests for the educationalist-centred enhancements: unchanged values, plain-language guidance, downloads,
comparison rules, aggregate-only sector statistics, navigation and standalone startup.
Run: dashboard/.venv/bin/python -m pytest -p no:cacheprovider dashboard/tests -v"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True
DASH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASH))

from services.exports import (MAX_COMPARE, comparison_table, excel_bytes, feature_values,  # noqa: E402
                              financial_history, sector_statistics)
from services.feature_meta import FEATURES, ORDER  # noqa: E402
from services.guidance import indicator_rows, investigation_prompts  # noqa: E402

ART = DASH / "artifacts"
BSC, WELLS = 100937, 197230


@pytest.fixture(scope="module")
def data():
    return dict(reg=pd.read_parquet(ART / "registry.parquet"), pred=pd.read_parquet(ART / "predictions.parquet"),
                con=pd.read_parquet(ART / "contributions.parquet"), fin=pd.read_parquet(ART / "financials.parquet"))


def one(d, u, mode="historical", o=2024):
    inst = d["reg"][d["reg"].unitid == u].iloc[0]
    fc = d["pred"][(d["pred"].unitid == u) & (d["pred"]["mode"] == mode) & (d["pred"].origin_year == o)].iloc[0]
    coh = d["con"][(d["con"]["mode"] == mode) & (d["con"].origin_year == o)]
    return inst, fc, coh[coh.unitid == u], coh


# E1. risk scores and financial values unchanged by the enhancement
def test_e01_existing_artifacts_unchanged():
    exp = json.loads((DASH / "tests/expected_artifact_hashes.json").read_text())
    got = {k: hashlib.sha256((ART / k).read_bytes()).hexdigest() for k in exp}
    assert got == exp


# E2. every indicator has complete plain-language guidance; prompts only where a weaker direction exists
def test_e02_indicator_guidance_complete():
    assert ORDER == list(FEATURES) and len(ORDER) == 21
    for f, m in FEATURES.items():
        for k in ("what", "why", "limits"):
            assert len(m[k]) > 20, (f, k)
        assert m["weak"] in ("low", "high", None)
        assert bool(m["prompt"]) == (m["weak"] is not None), f
        assert not any(w in m["prompt"].lower() for w in ("should", "must", "cut ", "close ", "merge"))
    assert "not cash" in FEATURES["unrestricted_na_to_expenses"]["limits"]
    assert "investment-return-excluded" in FEATURES["core_operating_margin"]["what"]


# E3. indicator explanations use the institution's actual values, cohort medians and existing contributions
def test_e03_indicator_rows_match_data(data):
    _, fc, c, coh = one(data, BSC)
    rows = indicator_rows(c, coh).set_index("feature")
    for f in ORDER:
        r = c[c.feature == f].iloc[0]
        assert rows.loc[f, "value"] == FEATURES[f]["fmt"](r.raw_value)
        assert rows.loc[f, "peer_median"] == FEATURES[f]["fmt"](r.peer_median)
        assert rows.loc[f, "contribution"] == r.contribution
        vals = coh[coh.feature == f].raw_value.dropna()
        if pd.notna(r.raw_value):
            assert np.isclose(rows.loc[f, "cohort_percentile"], (vals <= r.raw_value).mean() * 100)
    assert rows.loc["operating_margin", "model_effect"] == "raises estimated risk"


# E4. investigation prompts follow the documented rule exactly
def test_e04_investigation_prompt_rule(data):
    for u, o in ((BSC, 2024), (WELLS, 2024)):
        _, fc, c, coh = one(data, u, o=o)
        rows = indicator_rows(c, coh)
        pr = investigation_prompts(rows)
        exp = rows[(rows.prompt != "") & ~rows.imputed & rows.weaker_side &
                   ((rows.contribution >= 0.05) | rows.weakest_quarter)]
        assert set(pr.feature) == set(exp.feature)
        assert not set(pr.feature) & {"stem_share", "business_share", "health_share"}
    _, _, c, coh = one(data, BSC)
    assert "unrestricted_na_to_expenses" in set(investigation_prompts(indicator_rows(c, coh)).feature)


# E5. PDF reports: replaced by the Executive Brief and Detailed Assessment, tested in tests/test_reports.py
def test_e05_pdf_reports_exist():
    from services.report_pdf import detailed_assessment_pdf, executive_brief_pdf  # noqa: F401
    assert (DASH / "tests/test_reports.py").exists()


# E6. financial history export equals the stored values, with years, units, sources and missing flags
def test_e06_financial_history_export(data):
    fh = financial_history(data["fin"], BSC)
    src = data["fin"][data["fin"].unitid == BSC].sort_values("year")
    assert fh.fiscal_or_fall_year.tolist() == src.year.tolist()
    col = [c for c in fh.columns if c.startswith("Total revenue")][0]
    assert "USD" in col and "F2D16" in col
    assert np.array_equal(fh[col].to_numpy(), src.total_revenue.to_numpy(), equal_nan=True)
    assert {"finance_reported", "fall_enrollment_reported", "finance_has_imputed_items"} <= set(fh.columns)
    back = pd.read_excel(io.BytesIO(excel_bytes({"financial_history": fh})), sheet_name="financial_history")
    assert np.allclose(back[col].to_numpy(float), fh[col].to_numpy(float), equal_nan=True)


# E7. the 21-indicator export is exact
def test_e07_feature_values_export(data):
    _, fc, c, _ = one(data, BSC)
    fv = feature_values(c, fc)
    assert len(fv) == 21 and fv.feature.tolist() == ORDER
    m = fv.merge(c, on="feature")
    assert np.array_equal(m.value_raw.to_numpy(), m.raw_value.to_numpy(), equal_nan=True)
    assert (m.missing_imputed == m.imputed).all() and (m.model_contribution_log_odds == m.contribution).all()
    assert (fv.observation_year == f"FY{int(fc.predictor_year)}").all()


# E8. comparisons: same origin only, at most five, percentiles from the full reference population
def test_e08_comparison_rules(data):
    lat = data["pred"][data["pred"]["mode"] == "latest"].head(MAX_COMPARE)
    con = data["con"][(data["con"]["mode"] == "latest") & data["con"].unitid.isin(lat.unitid)]
    t = comparison_table(lat, con)
    assert len(t) == MAX_COMPARE and (t.forecast_origin == 2026).all()
    assert np.allclose(t.percentile_in_full_cohort, lat.percentile.round(1))
    assert (t.two_year_probability.to_numpy() == lat.display_risk2.to_numpy()).all()
    with pytest.raises(ValueError):
        comparison_table(data["pred"][data["pred"]["mode"] == "latest"].head(MAX_COMPARE + 1), con)
    mixed = pd.concat([lat.head(1), data["pred"][data["pred"]["mode"] == "historical"].head(1)])
    with pytest.raises(ValueError):
        comparison_table(mixed, con)


# E9. sector statistics: aggregates only, small cells suppressed, counts consistent
def test_e09_sector_statistics_aggregate_only(data):
    by_o, by_s = sector_statistics(data["pred"])
    for df in (by_o, by_s):
        assert not {"unitid", "institution_name"} & set(df.columns)
    assert by_o.institutions_scored.sum() == len(data["pred"])
    assert by_s[by_s.institutions_scored < 5].median_two_year_probability.isna().all()
    assert int(by_o[(by_o["mode"] == "latest")].institutions_scored.iloc[0]) == 792


# E10. documentation downloads exist and describe all 21 indicators with IPEDS sources
def test_e10_reference_documentation():
    fd = pd.read_csv(ART / "reference/feature_definitions.csv")
    assert fd.feature.tolist() == ORDER and fd.definition_and_ipeds_source.str.len().min() > 10
    fv = pd.read_csv(ART / "reference/financial_variables.csv")
    assert {"F2D16", "F2E131", "F2A04", "F2H02"} <= set(fv.ipeds_variable)


# E11. navigation: every section page is registered and the home page offers the four objectives
def test_e11_navigation_and_landing():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    for task in ("Explore an institution", "Compare institutions", "Explore the sector", "Access research data"):
        assert task in text
    assert "FY2024" in " ".join(i.value for i in at.info) and "not** been prospectively validated" in " ".join(i.value for i in at.info)
    src = (DASH / "app.py").read_text()
    for page in sorted((DASH / "pages").glob("*.py")):
        assert f'pages/{page.name}' in src, page.name


# E12. the deployment package starts and renders every page without the research code
def test_e12_standalone_package_runs_without_research(tmp_path):
    subprocess.run([sys.executable, str(DASH / "tools/make_deploy_package.py"), str(tmp_path / "pkg")], check=True,
                   capture_output=True)
    pkg = tmp_path / "pkg"
    assert not (pkg / "services/scoring.py").exists() and not (pkg / "services/research_link.py").exists()
    code = (
        "import sys; sys.dont_write_bytecode=True\n"
        "from streamlit.testing.v1 import AppTest\n"
        "import glob\n"
        "bad=[]\n"
        "for p in sorted(glob.glob('pages/*.py')):\n"
        "    at=AppTest.from_file('app.py', default_timeout=180); at.run(); at.switch_page(p).run()\n"
        "    bad += [(p, e.value) for e in at.exception]\n"
        "mods=[m for m in sys.modules if m=='src' or m.startswith('src.') or m.endswith('research_link')]\n"
        "print('BAD', bad, 'MODS', mods)\n"
        "assert not bad and not mods\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=pkg, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(pkg), "HOME": str(tmp_path)})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
