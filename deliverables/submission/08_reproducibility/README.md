# Predicting Financial Distress in Private Nonprofit Colleges

An independent replication and extension of Nischal (2026), *Predicting Closure and Merger Risk in U.S.
Private Nonprofit Colleges: An Interpretable Early-Warning System*. It compares:
- a discrete-time logistic hazard model with enhanced IPEDS financial features (the primary model);
- the prior study's HistGradientBoosting classifier.

Both are evaluated in a rolling-origin test whose training outcome windows close before each forecast origin
(a publication-lag-adjusted retrospective evaluation; analysis and censoring date 13 December 2026).

**Start with:** `deliverables/financial_distress_study.html`. It is one file that opens in any browser and contains the report, an interactive results explorer, all figures and every methods document.

**Submission package:** `deliverables/submission/` (and `deliverables/submission_package.zip`). It contains the executive summary, the final audit report, the data-quality audit, the final report, methodology, results tables, figures, source documentation, reproducibility material and source code. Build it with `.venv/bin/python -m src.reporting.build_submission`.

## Setup

The project uses CPU only and needs no paid services. Python 3.12 runs in a local virtual environment;
nothing is installed system-wide.

```bash
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
uv pip install -r requirements.lock.txt --python .venv/bin/python
```

`requirements.txt` lists the direct dependencies; `requirements.lock.txt` pins the exact versions used.

## Inputs

The audit scans `~/Downloads` (configurable in `configs/research_config.yaml`) for:
- the IPEDS ZIPs and both acquisition manifests;
- the prior project folder `~/Downloads/college_project/`.

Originals are never modified; canonical copies are made under `data/raw/`. The external event
verification file `data/raw/closures_mergers/external_event_verification.csv` is part of the project.

## Run

```bash
.venv/bin/python run_pipeline.py                       # everything, in order
.venv/bin/python run_pipeline.py --from features       # resume from a step
.venv/bin/python run_pipeline.py --only figures        # one step
.venv/bin/python -m pytest -q tests                    # 39 tests
.venv/bin/python -m src.audit.verify_results           # independent re-computation of every reported metric
.venv/bin/python -m src.reporting.build_submission     # assemble deliverables/submission/
```

| Step | Module | Main outputs |
|---|---|---|
| audit | `src.acquisition.audit` | `data/manifests/*`, `data/raw/*` |
| extract | `src.preprocessing.extract` | `data/interim/*.parquet`, `reports/variable_dictionary.csv` |
| panel | `src.preprocessing.panel` | `data/processed/institution_year_panel.parquet` |
| events | `src.labels.events` | `data/processed/verified_events.csv`, `unverified_event_candidates.csv` |
| features | `src.features.build_features` | `data/processed/{baseline,enhanced}_features.parquet` |
| labels | `src.labels.labels` | `data/processed/risk_rows_lag{0,1}.parquet` |
| experiments_lag1 / experiments_lag0 | `src.evaluation.run_experiments` | `results/runs/lag{1,0}_<timestamp>/` |
| interpret | `src.models.interpret` | Coefficients, VIF, stability, SHAP (`results/tables/`); takes over 10 minutes |
| ablation_lag0 / ablation_lag1 | `src.evaluation.ablation_label_overlap` | `results/runs/ablation_overlap_lag{0,1}_<timestamp>/` |
| controlled_variants | `src.evaluation.controlled_variants` | Exploratory feature-group ablation (A0–A5) and preprocessing sensitivity (`results/runs/controlled_variants_lag1_<timestamp>/`) |
| data_quality | `src.audit.data_quality` | `results/tables/data_quality_summary.csv`, `results/audit/dq_*.csv` |
| error_analysis | `src.evaluation.error_analysis` | Missed events under capture definitions A and B, false-positive summary, prior-study comparison |
| figures | `src.visualization.figures` | `results/figures/fig01–fig15`, `feature_group_ablation` (PNG and PDF) |
| verify | `src.audit.verify_results` | `results/audit/verification_<run>.md` (independent recomputation from saved predictions) |
| event_audit | `src.audit.audit_events` | `results/audit/event_audit_summary.md` |
| report | `src.reporting.write_evaluation_results` | `reports/evaluation_results.md` (generated from run files) |
| tests | `pytest` | |
| app | `src.app.build_app` | `deliverables/financial_distress_study.html` (whole study as one offline app) and `deliverables/financial_distress_study_bundle.zip` |

**Run IDs.** Each modelling run writes to a new, timestamped folder and is never overwritten.
- `results/runs/LATEST_lag{0,1}.txt` names the runs that the tables and figures use.
- `results/runs/RUNS_INDEX.md` lists every run and marks superseded ones.

The current runs are:

| Run | Purpose |
|---|---|
| `lag1_20261214_000632` | Primary |
| `lag0_20261214_000715` | Prior-study timing |
| `ablation_overlap_lag0_20261214_000850` | Training-cutoff ablation |
| `ablation_overlap_lag1_20261214_000906` | Training-cutoff ablation |
| `controlled_variants_lag1_<latest>` | Feature-group ablation and preprocessing sensitivity (exploratory) |

## Layout

```
configs/      research_config.yaml, feature_mapping.yaml (IPEDS codes, verified per year)
src/          acquisition, preprocessing, features, labels, models, evaluation, visualization, audit, reporting, app
tests/        test_pipeline.py
data/         raw/ (copies of originals), interim/, processed/, manifests/   [not for redistribution]
results/      runs/<run_id>/, tables/, figures/, logs/
reports/      executive_summary, final_audit_report, final_data_quality_audit,
              feature_engineering_sensitivity, final_research_report, evaluation_results,
              data_audit, data_sources, panel_construction, feature_engineering,
              event_label_methodology, model_methodology, research_limitations, decision_log
```

## Key design choices

All design choices are recorded in `reports/decision_log.md`. The most important:
- **Timing (D-03, D-28, D-37):** covariates for fiscal year *t* forecast closure or absorption from 1 January *t*+2,
  an approximate publication-lag convention close to their first (provisional) release; values used are mostly final releases.
- **Censoring (D-25, D-35):** follow-up ends at the analysis date, 13 December 2026. Origins 2018–2024 have the full
  730-day window; origin 2025 has 712 of 730 days, and results without it are reported with equal prominence.
- **Capture definitions (D-27):** A = flagged at an origin whose window contains the event; B = flagged at
  any origin on or before the event.
- **Training cutoff (D-20):** training data contain only outcomes that are fully observed before the
  test origin.
- **Events (D-06 to D-10):** only verified, completed events count. Announced events and unexplained
  disappearances from IPEDS are censored, never labelled.
- **Naming (D-24):** no currently operating institution is named as at risk in any report.
