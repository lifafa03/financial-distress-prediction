"""Single entry point. Re-runs the full research pipeline in order.

    .venv/bin/python run_pipeline.py            # everything
    .venv/bin/python run_pipeline.py --from features

Each modelling run writes to results/runs/<run_id>/ (never overwritten); figures and tables are
regenerated from the run recorded in results/runs/LATEST_lag1.txt.
"""
import argparse
import subprocess
import sys

STEPS = [
    ("audit", ["-m", "src.acquisition.audit"]),
    ("extract", ["-m", "src.preprocessing.extract"]),
    ("panel", ["-m", "src.preprocessing.panel"]),
    ("events", ["-m", "src.labels.events"]),
    ("features", ["-m", "src.features.build_features"]),
    ("labels", ["-m", "src.labels.labels"]),
    ("experiments_lag1", ["-m", "src.evaluation.run_experiments", "--lag", "1"]),
    ("experiments_lag0", ["-m", "src.evaluation.run_experiments", "--lag", "0"]),
    ("interpret", ["-m", "src.models.interpret", "--lag", "1"]),
    ("ablation_lag0", ["-m", "src.evaluation.ablation_label_overlap", "--lag", "0"]),
    ("ablation_lag1", ["-m", "src.evaluation.ablation_label_overlap", "--lag", "1"]),
    ("controlled_variants", ["-m", "src.evaluation.controlled_variants"]),
    ("negative_revenue", ["-m", "src.evaluation.negative_revenue_sensitivity"]),
    ("data_quality", ["-m", "src.audit.data_quality"]),
    ("accounting_consistency", ["-m", "src.audit.accounting_consistency"]),
    ("error_analysis", ["-m", "src.evaluation.error_analysis"]),
    ("figures", ["-m", "src.visualization.figures"]),
    ("verify", ["-m", "src.audit.verify_results"]),
    ("event_audit", ["-m", "src.audit.audit_events"]),
    ("report", ["-m", "src.reporting.write_evaluation_results"]),
    ("final_verification", ["-m", "src.audit.final_verification"]),
    ("tests", ["-m", "pytest", "-q", "tests"]),
    ("app", ["-m", "src.app.build_app"]),
    ("submission", ["-m", "src.reporting.build_submission"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="audit", choices=[s for s, _ in STEPS])
    ap.add_argument("--only", default=None, choices=[s for s, _ in STEPS])
    a = ap.parse_args()
    names = [s for s, _ in STEPS]
    todo = [STEPS[names.index(a.only)]] if a.only else STEPS[names.index(a.start):]
    for name, args in todo:
        print(f"=== {name} ===", flush=True)
        r = subprocess.run([sys.executable, *args])
        if r.returncode != 0:
            sys.exit(f"step {name} failed with exit code {r.returncode}")
