# College Financial Distress Monitor

*An Explainable Early-Warning System for U.S. Private Nonprofit Colleges*

Rohan Reddy Solipuram · Worcester Polytechnic Institute | M.S. Financial Technology | Independent Study 2026 ·
Supervised by Professor Kwamie Dunbar

A local Streamlit application that operationalizes the frozen research model (E4, discrete-time logistic hazard,
21 IPEDS indicators). You can search any institution in the IPEDS directory by name, former name, state or UNITID. For
institutions inside the validated population, it shows the two-year closure-or-absorption risk, the risk percentile
and annual top-decile status, the financial history, and an exact, institution-specific decomposition of each score.

> This dashboard provides research-based estimates of closure or absorption-by-merger risk using historical public
> institutional data. Estimates are intended for preliminary screening and further investigation. They do not establish
> that an institution is financially distressed or will close.

## Launch

From the research project root (`~/Documents/financial_distress_research`):

```bash
dashboard/.venv/bin/streamlit run dashboard/app.py
```

The app opens at http://localhost:8501. It needs no API keys, paid services, network access or language model. It reads
only the precomputed files in `dashboard/artifacts/` and never fits a model at run time.

### Install (only if `dashboard/.venv` does not exist)

```bash
cd ~/Documents/financial_distress_research
uv venv --python 3.12 dashboard/.venv            # or: python3.12 -m venv dashboard/.venv
uv pip install --python dashboard/.venv/bin/python -r dashboard/requirements.lock.txt
```

The dashboard uses its own virtual environment; the research `.venv` is not modified.

## Rebuild the data mart (optional)

```bash
dashboard/.venv/bin/python dashboard/build_data_mart.py
```

The build has these properties:
- It reads the frozen research artifacts read-only and writes only to `dashboard/artifacts/`. It verifies that the
  source files' SHA-256 hashes are unchanged.
- It re-fits the E4 specification for each historical origin with the frozen code. A fit is used for explanations only
  if it reproduces the saved predictions; all 8 origins do, with differences below 2×10⁻¹⁵.
- It fits one application-serving model for origin 2026.
- It needs the research project's `data/interim/hd.parquet` (the IPEDS directory), which is not in the Git repository.

## Tests

```bash
dashboard/.venv/bin/python -m pytest -p no:cacheprovider dashboard/tests -v     # 19 dashboard tests
.venv/bin/python -m pytest -p no:cacheprovider tests                            # 39 research tests (unchanged)
```

## Structure

| Path | Purpose |
|---|---|
| `app.py` | Entry point: header, shared sidebar (search, origin selector), navigation |
| `pages/1_risk_explorer.py` … `5_methodology.py` | The five pages |
| `components/ui.py`, `components/charts.py` | Layout, cards, colors, Plotly figures |
| `services/institution_registry.py` | Registry construction and name search |
| `services/scoring.py` | Origin-specific E4 fits, parameter extraction, verified scoring (build time) |
| `services/explainability.py` | Exact β·z decomposition, reference-replacement sensitivity, deterministic text |
| `services/feature_meta.py` | Labels, units and display formats of the 21 features |
| `services/data_access.py` | Cached read-only access to the artifacts (run time) |
| `services/assessment.py` | Downloadable institution assessment (Markdown) |
| `build_data_mart.py` | Builds `artifacts/` from the frozen research outputs |
| `artifacts/` | Registry, predictions, contributions, model parameters, financials, coverage, metrics, manifests |
| `tests/test_dashboard.py` | The 15 required checks (19 test cases) |
| `tools/screenshots.py` | Captures screenshots of the running app (Playwright) |
| `screenshots/` | Screenshots of the running application |
| `COVERAGE_REPORT.md`, `DEMO_GUIDE.md` | Exact coverage; a short demonstration guide for the supervisor |

## Artifacts

| File | Key | Content |
|---|---|---|
| `registry.parquet` | `unitid` | 9,447 institutions: names, alternative names, state, control (latest and history), level, eligibility, latest data years, verified event, exclusion reason, latest-forecast status |
| `predictions.parquet` | `mode, origin_year, unitid` | 6,583 historical and 792 application estimates: annual hazards, two-year probability, percentile, top-decile flag, completeness, decomposition, model version, forecast window |
| `contributions.parquet` | `mode, origin_year, unitid, feature` | 154,875 rows: raw value, model value, z, β, β·z, imputed and winsorized flags, training reference, cohort median, reference-replacement sensitivity |
| `model_feature_params.parquet`, `model_fits.csv` | `origin_year(, feature)` | Exact coefficients and training-fitted preprocessing for each origin |
| `model_fit_checks.csv` | `origin_year` | Reproduction of the saved predictions by each re-fit |
| `financials.parquet` | `unitid, year` | IPEDS finance and enrollment series with the 21 features (FY2012–FY2024) |
| `coverage_summary.csv` | — | Exact institution counts |
| `research_metrics.json` | — | Frozen research metrics, copied (not recomputed) |
| `build_manifest.json`, `research_sha256_baseline.txt` | — | Source hashes, build time; hash baseline of every research file before the dashboard was built |
