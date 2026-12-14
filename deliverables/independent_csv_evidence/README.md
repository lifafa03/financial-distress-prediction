# CSV evidence for independent verification

This folder is a **format conversion only**. It converts the frozen project's existing Parquet files to CSV
so that they can be read without Parquet support. Nothing was recalculated, re-fitted, filtered, sorted or
corrected, and no project file was changed: the project's SHA-256 hashes were identical before and after the
export.

## What is here

| Folder | Request item | Source in the project |
|---|---|---|
| `01_oot_predictions_lag1/` | 1. Lag-1 out-of-time predictions E1, E2, E3, E4, E3b, E4b | `results/runs/lag1_20261214_000632/` (primary run) |
| `02_oot_predictions_lag0/` | 2. Lag-0 out-of-time predictions (same six models) | `results/runs/lag0_20261214_000715/` |
| `03_feature_group_ablation/` | 3. Feature-group ablation predictions A0–A5 | `results/runs/controlled_variants_lag1_20261214_001421/` |
| `04_preprocessing_sensitivity/` | 4. Preprocessing sensitivity predictions (E1 and E4, P0–P3) | same run |
| `05_negative_revenue_sensitivity/` | 5. Negative-revenue sensitivity predictions | `results/runs/negative_revenue_lag1_20261214_031442/` |
| `06_feature_panels/` | 6. Baseline and enhanced feature panels | `data/processed/` |
| `07_risk_rows/` | 7. Risk rows, lag 0 and lag 1 | `data/processed/` |
| `08_event_labels/` | 8. Verified event labels | `data/processed/verified_events.csv` (already CSV; copied) |
| `09_bootstrap_ci_tables/` | 9. Existing bootstrap confidence-interval tables | primary, lag-0 and training-cutoff ablation runs (already CSV; copied) |
| `10_model_evaluation_tables/` | 10. Existing model evaluation tables | metrics summaries, per-origin metrics, calibration, lead time, ablation and sensitivity tables, `results/tables` summaries (already CSV; copied) |

Copied files are prefixed with their run ID (`<run>__<file>.csv`) so that files from different runs cannot
collide.

The predictions are saved per run only for the out-of-time evaluation; the reported metrics use these
files. Three kinds of file are not included because the ten items did not ask for them:
- the grouped cross-validation predictions (`cv_predictions_*.parquet`);
- the institution-year panel (already supplied as CSV in the project);
- unverified event candidates.

## Files describing the conversion

- `MANIFEST.csv`, one line per exported file, with these columns:
  - request item;
  - original file (project-relative path) and its SHA-256;
  - conversion type;
  - exported file and its SHA-256;
  - row count (data rows, excluding the header);
  - column count;
  - `round_trip_exact`.
- `COLUMN_SCHEMA.csv` gives, for every converted column, its position, name, original Parquet dtype and
  number of missing values. Use it to restore dtypes.
- `export_to_csv.py` is the exact script that produced the export.
- `SHA256SUMS.txt` lists every file in this folder. Check it with `shasum -a 256 -c SHA256SUMS.txt`.

## How the conversion was done

`pd.read_parquet(src).to_csv(dst, index=False, na_rep="")`, using pandas 3.1.2. In detail:

- **Precision.** Floats are written with Python's shortest round-trip representation (up to 17
  significant digits). No rounding and no `float_format` were applied.
- **Column names and order** are unchanged. The **row order** is the Parquet row order. Every source
  has a default 0..n−1 index, so no index column was written.
- **Missing values** are blank cells. No source string column contains an empty string, so a blank cell
  always means missing:
  - in float columns, NaN;
  - in date columns, NaT;
  - in string columns, missing;
  - in column `C` of the E3 and E4 predictions, None. That column is entirely `None` in the original.
  When reading, do not let tools turn text such as "NA" into missing. In pandas, use
  `keep_default_na=False, na_values=[""]`.
- **Dates** are written as `YYYY-MM-DD`; every source timestamp is at midnight. **Booleans** are written
  as `True`/`False`. Integer-valued float columns such as `y2` keep their float form (`0.0`, `1.0`).
- **Verification.** Each CSV was read back and compared with its Parquet source, column by column:
  - names, order and row count are identical;
  - missing-value positions are identical;
  - every value is equal, with floats compared bit for bit.
  All 34 converted files passed. The source hash was checked again after each export to confirm the
  source was not changed.
- **Files that were already CSV** (items 8–10) were copied byte for byte. Their SHA-256 equals the
  original's.
