"""End-to-end browser tests of the user workflows against a RUNNING dashboard (development or standalone package).

    CFDM_E2E_URL=http://localhost:8766 CFDM_BROWSER="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser" \
        dashboard/.venv/bin/python -m pytest -p no:cacheprovider dashboard/tests/test_e2e_browser.py -v

Skipped when CFDM_E2E_URL is not set."""
from __future__ import annotations

import io
import os

import pandas as pd
import pytest

URL = os.environ.get("CFDM_E2E_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set CFDM_E2E_URL to a running dashboard")


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        exe = os.environ.get("CFDM_BROWSER")
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        yield b
        b.close()


@pytest.fixture()
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 1800}, accept_downloads=True)
    pg = ctx.new_page()
    yield pg
    ctx.close()


def ready(pg, text, timeout=90000):
    pg.wait_for_selector(f"text={text}", timeout=timeout)
    pg.wait_for_timeout(1500)


def download(pg, label):
    with pg.expect_download(timeout=60000) as d:
        pg.get_by_role("button", name=label).first.click()
    return open(d.value.path(), "rb").read()


def test_w1_landing_search_opens_assessment(page):
    page.goto(URL)
    ready(page, "What would you like to do?")
    for t in ("Explore an institution", "Compare institutions", "Explore the sector", "Access research data"):
        assert page.get_by_text(t, exact=True).count() >= 1
    box = page.get_by_label("Type a college name, former name, state code or UNITID")
    box.fill("Wells College")
    box.press("Enter")
    page.get_by_role("button", name="Open institution assessment").click()
    ready(page, "7. Data completeness and sources")
    assert page.locator("h4").first.inner_text() == "Wells College"
    assert "/assessment" in page.url
    for s in ("1. Overview", "2. Estimated risk", "5. The indicators in plain language", "6. Suggested areas for further investigation"):
        assert page.get_by_text(s).count() >= 1


def test_w2_assessment_pdf_downloads(page):
    from pypdf import PdfReader
    page.goto(URL + "/assessment")
    ready(page, "7. Data completeness and sources")
    brief = download(page, "Executive Brief (PDF, 1 page)")
    det = download(page, "Detailed Financial Health Assessment (PDF)")
    for pdf, pages in ((brief, (1, 1)), (det, (5, 8))):
        r = PdfReader(io.BytesIO(pdf))
        text = " ".join(p.extract_text() for p in r.pages)
        assert pdf[:5] == b"%PDF-" and "Birmingham-Southern College" in text and "UNITID 100937" in text
        assert pages[0] <= len(r.pages) <= pages[1]


def test_w3_researcher_example_comparison_and_csv(page):
    page.goto(URL + "/how_to_use")
    ready(page, "Example workflows")
    page.get_by_text("3 · A researcher comparing institutions").click()
    page.get_by_role("button", name="Load this comparison").click()
    ready(page, "Comparison group vs reference population")
    csv = pd.read_csv(io.BytesIO(download(page, "Download this comparison (CSV)")))
    assert sorted(csv.unitid) == [211024, 211352, 214883, 215105]
    assert (csv.forecast_origin == 2024).all() and csv.top_decile.all()


def test_w4_data_resources_downloads(page):
    page.goto(URL + "/data_resources")
    ready(page, "Definitions and documentation")
    assert download(page, "Executive Brief (PDF, 1 page)")[:5] == b"%PDF-"
    fh = pd.read_csv(io.BytesIO(download(page, "Financial history (CSV)")))
    assert (fh.unitid == 100937).all() and fh.fiscal_or_fall_year.min() == 2012
    ind = pd.read_csv(io.BytesIO(download(page, "All 21 indicator values (CSV)")))
    assert len(ind) == 21 and ind.observation_year.nunique() == 1
    st = pd.read_csv(io.BytesIO(download(page, "Statistics by state and forecast year (CSV)")))
    assert "institution_name" not in st.columns
    fd = pd.read_csv(io.BytesIO(download(page, "Indicator definitions (CSV)")))
    assert len(fd) == 21


@pytest.mark.parametrize("title,marker", [
    ("How to Use This Dashboard", "Terms in plain words"), ("Institution Assessment", "1. Overview"),
    ("Institutional Risk Explorer", "Key model contributions"), ("Financial Intelligence", "Revenue and expenses"),
    ("Explainable Risk Analysis", "Full factor table"), ("Compare Institutions", "Choose up to 5"),
    ("Sector Overview", "State-level coverage"), ("Data and Resources", "Data-sharing policy"),
    ("Research Methodology and Scope", "Dashboard coverage (exact counts)")])
def test_w5_sidebar_navigation(page, title, marker):
    page.goto(URL)
    ready(page, "What would you like to do?")
    page.locator("[data-testid='stSidebarNav']").get_by_text(title, exact=True).click()
    ready(page, marker)
    assert page.get_by_text(marker).count() >= 1
