"""Assemble the submission-ready research package in deliverables/submission/ and zip it.

Every file is copied from the project (nothing is edited here). Markdown documents are also rendered to
standalone, printable HTML (File > Print > Save as PDF in any browser). A SHA-256 manifest lists every file.
Raw IPEDS files are not included (public NCES data, re-acquired by the audit step).
Usage: python -m src.reporting.build_submission
"""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deliverables/submission"
RUNS = ROOT / "results/runs"

CSS = """body{font:16px/1.55 Georgia,serif;max-width:46rem;margin:2.5rem auto;padding:0 1rem;color:#1a1a1a}
h1,h2,h3{font-family:Helvetica,Arial,sans-serif;line-height:1.25}h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:2rem}
table{border-collapse:collapse;font:13px/1.4 Helvetica,Arial,sans-serif;margin:1rem 0;width:100%}
th,td{border-bottom:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}th{border-bottom:2px solid #333}
code{font-size:.85em;background:#f3f3f3;padding:0 3px}pre{background:#f3f3f3;padding:.6rem;overflow:auto;font-size:12px}
blockquote{border-left:3px solid #999;margin-left:0;padding-left:1rem;color:#444}
@media print{body{margin:0;max-width:none;font-size:11pt}a{color:inherit}}"""


def render(md_path: Path, dst: Path, title: str) -> None:
    body = markdown.markdown(md_path.read_text(), extensions=["tables", "fenced_code", "sane_lists"])
    dst.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
                   f"<style>{CSS}</style></head><body>{body}</body></html>")


def cp(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    else:
        shutil.copy2(src, dst)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    lag1 = (RUNS / "LATEST_lag1.txt").read_text().strip()
    lag0 = (RUNS / "LATEST_lag0.txt").read_text().strip()
    R = ROOT / "reports"

    docs = [("01_final_audit_report", "final_audit_report", "Final audit report"),
            ("02_executive_summary", "executive_summary", "Executive summary"),
            ("03_final_research_report", "final_research_report", "Final research report")]
    for folder, name, title in docs:
        cp(R / f"{name}.md", OUT / folder / f"{name}.md")
        render(R / f"{name}.md", OUT / folder / f"{name}.html", title)
    for name, title in (("final_methodological_verification", "Final methodological verification"),
                        ("final_data_quality_audit", "Final data-quality audit"),
                        ("feature_engineering_sensitivity", "Feature engineering sensitivity and feature-group ablation")):
        cp(R / f"{name}.md", OUT / "01_final_audit_report" / f"{name}.md")
        render(R / f"{name}.md", OUT / "01_final_audit_report" / f"{name}.html", title)

    meth = ["model_methodology", "event_label_methodology", "feature_engineering", "panel_construction",
            "data_audit", "research_limitations", "decision_log"]
    for name in meth:
        cp(R / f"{name}.md", OUT / "04_methodology" / f"{name}.md")
        render(R / f"{name}.md", OUT / "04_methodology" / f"{name}.html", name.replace("_", " ").capitalize())

    res = OUT / "05_results"
    cp(R / "evaluation_results.md", res / "evaluation_results.md")
    render(R / "evaluation_results.md", res / "evaluation_results.html", "Evaluation results")
    current = [l.split("|")[1].strip() for l in (RUNS / "RUNS_INDEX.md").read_text().splitlines()
               if l.startswith("|") and "CURRENT" in l]
    for run in current:
        for f in (RUNS / run).iterdir():
            if f.suffix in (".csv", ".json"):
                cp(f, res / "runs" / run / f.name)
    for f in (ROOT / "results/tables").glob("*.csv"):
        cp(f, res / "tables" / f.name)
    cp(RUNS / "RUNS_INDEX.md", res / "runs" / "RUNS_INDEX.md")
    for f in (ROOT / "results/audit").iterdir():
        if f.is_file():
            cp(f, res / "audit" / f.name)

    cp(ROOT / "results/figures", OUT / "06_figures")

    src = OUT / "07_source_documentation"
    cp(R / "data_sources.md", src / "data_sources.md")
    render(R / "data_sources.md", src / "data_sources.html", "Data sources")
    for f in ["data/processed/verified_events.csv", "data/processed/unverified_event_candidates.csv",
              "data/raw/closures_mergers/external_event_verification.csv", "reports/variable_dictionary.csv",
              "results/audit/event_source_supplement.csv", "results/audit/event_audit.csv"]:
        if (ROOT / f).exists():
            cp(ROOT / f, src / Path(f).name)
    if (ROOT / "data/manifests").exists():
        cp(ROOT / "data/manifests", src / "manifests")

    rep = OUT / "08_reproducibility"
    for f in ["README.md", "requirements.txt", "requirements.lock.txt", "run_pipeline.py"]:
        cp(ROOT / f, rep / f)
    for log in (ROOT / "results/logs").glob("clean_env_full_run_*.log"):
        cp(log, rep / log.name)
    cp(RUNS / lag1 / "run_config.json", rep / f"run_config_{lag1}.json")

    code = OUT / "09_source_code"
    for d in ["src", "tests", "configs"]:
        cp(ROOT / d, code / d)
    for f in ["run_pipeline.py", "requirements.txt", "requirements.lock.txt"]:
        cp(ROOT / f, code / f)

    (OUT / "README.md").write_text(f"""# Submission package

Rohan Reddy Solipuram, M.S. Financial Technology, Worcester Polytechnic Institute. Independent study supervised
by Prof. Kwamie Dunbar. Analysis date 13 December 2026.

| Folder | Contents |
|---|---|
| `01_final_audit_report/` | Final methodological verification (PASS / FLAG / FAIL), pre-submission audit (Critical / Major / Minor / Passed), final data-quality audit, feature-group ablation and sensitivity |
| `02_executive_summary/` | Two-page summary of question, design, results and limitations |
| `03_final_research_report/` | Full report with references |
| `04_methodology/` | Models and validation, events and labels, features, panel, data audit, limitations, decision log |
| `05_results/` | Evaluation results; metric tables of every current run (`runs/{lag1}`, `runs/{lag0}`, ablations, sensitivity analyses); result tables; audit outputs |
| `06_figures/` | Figures 1–15 (PNG and PDF) |
| `07_source_documentation/` | Data sources, verified events with sources, audit of the event file, IPEDS variable dictionary, file manifests |
| `08_reproducibility/` | README with commands, requirements and lock file, clean-environment run log, primary run configuration |
| `09_source_code/` | Complete source code, tests and configuration |

Every `.md` document has a printable `.html` copy. Raw IPEDS files are not included; they are public NCES files and
are re-acquired by the audit step. `SHA256SUMS.txt` lists a checksum for every file in this package.

**Reproduce:** see `08_reproducibility/README.md`. In short:

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.lock.txt --python .venv/bin/python
.venv/bin/python run_pipeline.py
```
""")
    render(OUT / "README.md", OUT / "README.html", "Submission package")

    sums = []
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(OUT)}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    z = ROOT / "deliverables/submission_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, Path("submission") / f.relative_to(OUT))
    n = sum(1 for f in OUT.rglob("*") if f.is_file())
    print(f"{n} files in {OUT}; zip {z.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
