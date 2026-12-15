"""Capture screenshots of the running dashboard (headless browser via Playwright).
Usage: dashboard/.venv/bin/python dashboard/tools/screenshots.py [port] [browser_executable]
Start the app first:  dashboard/.venv/bin/streamlit run dashboard/app.py --server.port 8765 --server.headless true
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = sys.argv[1] if len(sys.argv) > 1 else "8765"
EXE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = Path(__file__).resolve().parents[1] / "screenshots"
OUT.mkdir(exist_ok=True)
PAGES = [("00_home", ""), ("07_how_to_use", "how_to_use"), ("08_institution_assessment", "assessment"),
         ("10_data_resources", "data_resources"), ("01_risk_explorer", "risk_explorer"), ("02_financial_intelligence", "financial_intelligence"),
         ("03_explainable_risk", "explainable_risk"), ("04_sector_overview", "sector_overview"),
         ("05_methodology", "methodology")]


def settle(page):
    page.wait_for_selector("[data-testid='stApp']", timeout=60000)
    page.wait_for_timeout(1500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    page.wait_for_timeout(2500)


def pick_origin(page, label_text):
    page.get_by_text("Forecast origin", exact=True).first.wait_for(timeout=20000)
    box = page.locator("[data-testid='stSidebar'] [data-testid='stSelectbox']").nth(1)
    box.click()
    page.get_by_role("option", name=label_text).first.click()
    settle(page)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 2700}, device_scale_factor=1.25)
    for name, slug in PAGES:
        pg.goto(f"http://localhost:{PORT}/{slug}")
        settle(pg)
        pg.set_viewport_size({"width": 1440, "height": 4600 if name == "08_institution_assessment" else 2700})
        if name in ("01_risk_explorer", "02_financial_intelligence", "03_explainable_risk", "08_institution_assessment",
                    "10_data_resources"):
            # Birmingham-Southern College: verified closure; show the historical origin-2024 forecast
            pick_origin(pg, "2024 · historical (FY2022)")
        pg.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
        print("saved", name)
    # researcher workflow: the verified Pennsylvania comparison loaded from How to Use
    pg.set_viewport_size({"width": 1440, "height": 2700})
    pg.goto(f"http://localhost:{PORT}/how_to_use")
    settle(pg)
    pg.get_by_text("3 · A researcher comparing institutions").click()
    pg.get_by_role("button", name="Load this comparison").click()
    pg.wait_for_selector("text=Comparison group vs reference population", timeout=60000)
    settle(pg)
    pg.screenshot(path=str(OUT / "09_compare_institutions.png"), full_page=True)
    print("saved 09_compare_institutions")
    # out-of-scope example: a public university
    pg.goto(f"http://localhost:{PORT}/")
    settle(pg)
    q = pg.locator("[data-testid='stSidebar'] input[type='text']").first
    q.fill("University of Alabama at Birmingham")
    q.press("Enter")
    settle(pg)
    pg.screenshot(path=str(OUT / "06_out_of_scope_example.png"), full_page=True)
    print("saved 06_out_of_scope_example")
    b.close()
