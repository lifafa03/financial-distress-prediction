"""Assemble a self-contained deployment package of the dashboard (no research repository, no raw IPEDS files).

Usage: dashboard/.venv/bin/python dashboard/tools/make_deploy_package.py [output_dir]
Default output: dashboard/dist/college_financial_distress_monitor/
The package contains only runtime code, the precomputed artifacts and runtime requirements. Build-time modules
that import the research code (services/scoring.py, services/research_link.py, build_data_mart.py) are excluded.
"""
import hashlib
import shutil
import sys
from pathlib import Path

DASH = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else DASH / "dist/college_financial_distress_monitor"
BUILD_ONLY = {"scoring.py", "research_link.py"}
RUNTIME_REQ = """# Runtime dependencies of the deployed dashboard (pinned; tested)
streamlit==1.68.0
plotly==7.2.0
pandas==3.1.2
numpy==2.5.5
pyarrow==26.0.1
openpyxl==3.1.5
fpdf2==2.9.0
matplotlib==3.11.2
"""
CONFIG = """[server]
headless = true

[browser]
gatherUsageStats = false

[theme]
base = "light"
primaryColor = "#1F2A44"
"""

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
shutil.copy2(DASH / "app.py", OUT / "app.py")
for d in ("pages", "components"):
    shutil.copytree(DASH / d, OUT / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(OUT / "services").mkdir()
for f in sorted((DASH / "services").glob("*.py")):
    if f.name not in BUILD_ONLY:
        shutil.copy2(f, OUT / "services" / f.name)
shutil.copytree(DASH / "artifacts", OUT / "artifacts", ignore=shutil.ignore_patterns("research_sha256_baseline.txt", ".DS_Store"))
for f in ("COVERAGE_REPORT.md", "DEPLOYMENT.md", "DEMO_GUIDE.md"):
    shutil.copy2(DASH / f, OUT / f)
(OUT / "requirements.txt").write_text(RUNTIME_REQ)
(OUT / ".streamlit").mkdir()
(OUT / ".streamlit/config.toml").write_text(CONFIG)
# the runtime must not import the research code
for f in OUT.rglob("*.py"):
    t = f.read_text()
    assert "research_link" not in t and "from src." not in t and "import src" not in t, f"research import in {f}"
files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
(OUT / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n" for p in files))
print(f"package: {OUT} ({len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB)")
