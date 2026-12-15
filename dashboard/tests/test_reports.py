"""Tests of the institutional PDF reports (Executive Brief and Detailed Financial Health Assessment).

Cases: a historical institution that closed (Birmingham-Southern College), operating institutions (2026 application
forecasts), missing data (0 and 4 of 21 indicators reported), an unusually long name and an out-of-scope institution.
Run: dashboard/.venv/bin/python -m pytest -p no:cacheprovider dashboard/tests/test_reports.py -v"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True
DASH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASH))
sys.path.insert(0, str(DASH / "tools"))

from check_reports import body_chars, context  # noqa: E402
from services import report_text as rt  # noqa: E402
from services.guidance import investigation_prompts  # noqa: E402
from services.report_pdf import detailed_assessment_pdf, executive_brief_pdf  # noqa: E402

BSC, COOPER, SELMA, MINERVA, JEFFERSON, WELLS = 100937, 190372, 102058, 484844, 215099, 197230
CASES = {"bsc_2024": (BSC, "historical", 2024), "bsc_2018": (BSC, "historical", 2018),
         "cooper_2026": (COOPER, "latest", 2026), "minerva_2026": (MINERVA, "latest", 2026),
         "selma_2022_no_data": (SELMA, "historical", 2022), "minerva_2020_4_of_21": (MINERVA, "historical", 2020),
         "jefferson_long_name": (JEFFERSON, "historical", 2018), "wells_2024": (WELLS, "historical", 2024)}
FOOTER = ("Rohan Reddy Solipuram", "Worcester Polytechnic Institute", "Independent Study 2026",
          "Supervised by Professor Kwamie Dunbar")


def text(pdf: bytes) -> list[str]:
    from pypdf import PdfReader
    return [" ".join((p.extract_text() or "").split()) for p in PdfReader(io.BytesIO(pdf)).pages]


@pytest.fixture(scope="module")
def reports():
    out = {}
    for k, args in CASES.items():
        ctx = context(*args)
        out[k] = (ctx, executive_brief_pdf(ctx), detailed_assessment_pdf(ctx))
    return out


# R1. layout: one-page brief, ~six-page detailed report, attribution and page numbers on every page, no empty pages
@pytest.mark.parametrize("case", list(CASES))
def test_r01_layout(reports, case):
    ctx, brief, det = reports[case]
    assert brief[:5] == det[:5] == b"%PDF-"
    bt, dt = text(brief), text(det)
    assert len(bt) == 1
    assert 5 <= len(dt) <= 8
    for pages in (bt, dt):
        for i, t in enumerate(pages, 1):
            assert all(f in t for f in FOOTER), (case, i)
            assert f"Page {i} of {len(pages)}" in t
    from pypdf import PdfReader
    assert min(body_chars(p.extract_text()) for p in PdfReader(io.BytesIO(det)).pages) > 250
    assert ctx.inst.institution_name.split()[0] in bt[0]


# R2. the reports print the stored estimates unchanged
@pytest.mark.parametrize("case", ["bsc_2024", "cooper_2026", "jefferson_long_name"])
def test_r02_values_unchanged(reports, case):
    ctx, brief, det = reports[case]
    fc = ctx.fc
    b, d = " ".join(text(brief)), " ".join(text(det))
    for t in (b, d):
        assert rt.pct_text(fc.display_risk2) in t and rt.pct_text(fc.display_hazard_y1) in t
        assert f"{rt.share_below(fc.percentile, int(fc.cohort_size)):.1f}%" in t
        assert f"{int(fc.n_features_observed)} of 21" in t
    assert f"2-year {rt.pct_text(fc.display_risk2, 2)}" in d and f"sum of contributions {fc.feature_sum:.3f}" in d
    for r in ctx.rows.itertuples():   # appendix contributions = stored beta*z
        assert rt.signed(r.contribution, 2) in d


# R3. no hindsight: the body of a historical report uses only years <= the predictor year
@pytest.mark.parametrize("case", ["bsc_2024", "bsc_2018", "selma_2022_no_data", "jefferson_long_name", "wells_2024"])
def test_r03_no_hindsight(reports, case):
    ctx, brief, det = reports[case]
    assert ctx.fin_used.year.max() <= ctx.P
    assert (ctx.fin_after.year > ctx.P).all()
    d = " ".join(text(det))
    assert "10. After the forecast date (not used by this estimate)" in d
    pre = d.split("10. After the forecast date")[0]
    for y in range(ctx.P + 1, 2025):
        assert not re.search(rf"\bFY{y}\b|\bfall {y}\b", pre), (case, y)
    outcome = re.compile(r"Verified (closure|absorption in a merger) effective")
    if pd.notna(ctx.inst.event_type):
        assert not outcome.search(pre) and outcome.search(d.split("10. After the forecast date")[1])
    b = text(brief)[0]
    assert "After the forecast date" in b
    assert not outcome.search(b.split("After the forecast date")[0])


# R4. the BSC case: verified closure within the window, separated and sourced
def test_r04_birmingham_southern(reports):
    ctx, brief, det = reports["bsc_2024"]
    d = " ".join(text(det))
    assert "Verified closure effective 31 July 2024 (within this forecast window)" in d
    assert "16.3%" in d and "97.7%" in d and "top-10% watch list" in d
    _, _, det18 = reports["bsc_2018"]
    assert "(after this forecast window)" in " ".join(text(det18))


# R5. operating institutions: present-tense forecast wording, no outcome section, no certainty language
@pytest.mark.parametrize("case", ["cooper_2026", "minerva_2026"])
def test_r05_operating_institutions(reports, case):
    ctx, brief, det = reports[case]
    for t in (" ".join(text(brief)), " ".join(text(det))):
        assert "not been prospectively validated" in t
        assert "After the forecast date" not in t
        low = t.lower()
        for bad in ("will fail", "certain to", "is distressed", "high risk", "should ", "must "):
            assert bad not in low, bad


# R6. missing data: data gaps are stated, nothing is invented, no prompt for an unreported indicator
def test_r06_missing_data(reports):
    ctx, brief, det = reports["selma_2022_no_data"]
    d = " ".join(text(det))
    assert "None of the 21 indicators were reported for FY2020" in d
    assert "Data gaps (21 of 21 indicators not reported for FY2020)" in d
    assert rt.priority_questions(ctx).empty
    ctx4, brief4, det4 = reports["minerva_2020_4_of_21"]
    assert "Only 4 of 21 indicators were reported for FY2018" in " ".join(text(det4))
    assert not set(rt.priority_questions(ctx4).feature) & set(ctx4.rows[ctx4.rows.imputed].feature)


# R7. long names wrap on page 1 and are shortened only in the running header
def test_r07_long_name(reports):
    ctx, brief, det = reports["jefferson_long_name"]
    assert len(ctx.inst.institution_name) == 65
    first = text(det)[0].replace(" ", "")
    assert ctx.inst.institution_name.replace(" ", "") in first


# R8. financial reading vs model reading: the documented rules
def test_r08_readings(reports):
    for ctx, *_ in reports.values():
        r = ctx.rows
        for x in r.itertuples():
            if x.readings_differ:
                assert not x.imputed and abs(x.contribution) >= 0.05 and x.directional
                assert (x.relative_to_peers.startswith("financially weaker") and x.contribution < 0) or \
                       (x.relative_to_peers.startswith("financially stronger") and x.contribution > 0)
        q = rt.priority_questions(ctx)
        assert set(q.feature) == set(investigation_prompts(r).feature)   # same prompt rule as the dashboard
        assert q.tier.is_monotonic_increasing
        assert all(s.endswith("?") for s in q.question)


# R9. explanations required by the brief: liquidity caveat, probabilities and percentiles in plain words
def test_r09_explanations(reports):
    _, brief, det = reports["bsc_2024"]
    d, b = " ".join(text(det)), text(brief)[0]
    assert "Endowments and unrestricted net assets are not the same as cash" in d
    assert "not necessarily liquid reserves" in b
    assert "about 98 had a lower estimate" in d and "Estimated probability." in d
    assert "Financial reading and model reading" in d


# R10. key findings: three to five, each built from stored values
@pytest.mark.parametrize("case", list(CASES))
def test_r10_key_findings(reports, case):
    ctx, *_ = reports[case]
    f = rt.key_findings(ctx)
    assert 3 <= len(f) <= 5
    assert all(t in ("Weaker", "Stronger", "Mixed", "Typical", "Context") for t, _ in f)


# R11. deterministic: the same inputs give byte-identical PDFs
def test_r11_deterministic(reports):
    ctx, brief, det = reports["cooper_2026"]
    assert executive_brief_pdf(ctx) == brief and detailed_assessment_pdf(ctx) == det


# R12. out-of-scope institutions get a one-page notice with no risk figures
def test_r12_out_of_scope():
    reg = pd.read_parquet(DASH / "artifacts/registry.parquet")
    pred = pd.read_parquet(DASH / "artifacts/predictions.parquet")
    u = int(reg[(reg.control == "Public") & ~reg.unitid.isin(pred.unitid)].unitid.iloc[0])
    ctx = context(u, None, None)
    for pdf in (executive_brief_pdf(ctx), detailed_assessment_pdf(ctx)):
        t = text(pdf)
        assert len(t) == 1 and "No validated model estimate" in t[0]
        assert not re.search(r"\d%", t[0].split("No validated model estimate")[1])


# R13. the chart inputs are the stored financial values (nothing interpolated)
def test_r13_chart_inputs(reports):
    ctx, *_ = reports["bsc_2024"]
    fin = pd.read_parquet(DASH / "artifacts/financials.parquet")
    src = fin[(fin.unitid == BSC) & (fin.year <= 2022)].sort_values("year").reset_index(drop=True)
    for c in ("total_revenue", "total_expenses", "unrestricted_net_assets", "endowment_eoy", "fall_enrollment"):
        assert np.array_equal(ctx.fin_used[c].to_numpy(), src[c].to_numpy(), equal_nan=True)
