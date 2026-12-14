"""Format conversion only: Parquet -> CSV for independent verification (no recalculation).

Reads the frozen project read-only and writes to OUT (outside the project). For each Parquet file:
  df = pd.read_parquet(src); df.to_csv(dst, index=False, na_rep="")   # no rounding, no reordering
then reads the CSV back and checks, column by column, that names, order, row order, missing-value
positions and every value equal the Parquet original (floats compared bit for bit).
Files that are already CSV in the project are copied byte for byte (SHA-256 checked).
"""
import csv, hashlib, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(sys.argv[1]); OUT = Path(sys.argv[2])
R = P / "results/runs"
L1, L0 = R / "lag1_20261214_000632", R / "lag0_20261214_000715"
CV, NR = R / "controlled_variants_lag1_20261214_001421", R / "negative_revenue_lag1_20261214_031442"
AB = [R / "ablation_overlap_lag1_20261214_000906", R / "ablation_overlap_lag0_20261214_000850"]
MODELS = ["E1_HGB_baseline", "E2_HGB_enhanced", "E3_Hazard_baseline", "E4_Hazard_enhanced",
          "E3b_HazardL2_baseline", "E4b_HazardL2_enhanced"]

pq = []   # (item, folder, source)
pq += [("1 lag-1 OOT predictions", "01_oot_predictions_lag1", L1 / f"oot_predictions_{m}.parquet") for m in MODELS]
pq += [("2 lag-0 OOT predictions", "02_oot_predictions_lag0", L0 / f"oot_predictions_{m}.parquet") for m in MODELS]
pq += [("3 feature-group ablation", "03_feature_group_ablation", f) for f in sorted(CV.glob("oot_predictions_A*.parquet"))]
pq += [("4 preprocessing sensitivity", "04_preprocessing_sensitivity", f) for f in sorted(CV.glob("oot_predictions_E[14]_P*.parquet"))]
pq += [("5 negative-revenue sensitivity", "05_negative_revenue_sensitivity", f) for f in sorted(NR.glob("oot_predictions_*.parquet"))]
pq += [("6 feature panels", "06_feature_panels", P / f"data/processed/{n}_features.parquet") for n in ("baseline", "enhanced")]
pq += [("7 risk rows", "07_risk_rows", P / f"data/processed/risk_rows_lag{l}.parquet") for l in (0, 1)]

cp = [("8 verified event labels", "08_event_labels", P / "data/processed/verified_events.csv", "verified_events.csv")]
for run in [L1, L0] + AB:
    for f in sorted(run.glob("bootstrap_ci*.csv")):
        cp.append(("9 bootstrap CI tables", "09_bootstrap_ci_tables", f, f"{run.name}__{f.name}"))
for run in (L1, L0):
    for pat in ("metrics_summary*.csv", "metrics_per_origin.csv", "calibration_*.csv", "lead_time_*.csv"):
        for f in sorted(run.glob(pat)):
            cp.append(("10 model evaluation tables", "10_model_evaluation_tables", f, f"{run.name}__{f.name}"))
for run in AB:
    for f in sorted(run.glob("metrics_summary.csv")) + sorted(run.glob("per_origin_*.csv")):
        cp.append(("10 model evaluation tables", "10_model_evaluation_tables", f, f"{run.name}__{f.name}"))
for run, n in ((CV, "feature_group_ablation.csv"), (CV, "preprocessing_sensitivity.csv"), (NR, "negative_revenue_sensitivity.csv")):
    cp.append(("10 model evaluation tables", "10_model_evaluation_tables", run / n, f"{run.name}__{n}"))
for n in ("capture_by_definition.csv", "lead_time_summary.csv", "false_positive_summary.csv", "prior_study_comparison.csv"):
    cp.append(("10 model evaluation tables", "10_model_evaluation_tables", P / "results/tables" / n, f"results_tables__{n}"))

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
rel = lambda f: str(Path(f).relative_to(P))


def same_column(a: pd.Series, b: pd.Series) -> bool:
    na, nb = a.isna().to_numpy(), b.isna().to_numpy()
    if not np.array_equal(na, nb):
        return False
    a, b = a[~na], b[~nb]
    k = str(a.dtype)
    if k.startswith("float"):
        return np.array_equal(a.to_numpy(np.float64).view(np.int64), b.to_numpy(np.float64).view(np.int64))
    if k.startswith("datetime"):
        return np.array_equal(a.to_numpy("datetime64[us]"), pd.to_datetime(b).to_numpy("datetime64[us]"))
    if k == "bool":
        return np.array_equal(a.to_numpy(bool), b.astype(str).map({"True": True, "False": False}).to_numpy(bool))
    if k.startswith("int"):
        return np.array_equal(a.to_numpy(np.int64), b.to_numpy(np.int64))
    return (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all()


man, schema = [], []
for item, folder, src in pq:
    h0 = sha(src)
    df = pd.read_parquet(src)
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    dst = OUT / folder / (src.stem + ".csv")
    df.to_csv(dst, index=False, na_rep="")
    back = pd.read_csv(dst, keep_default_na=False, na_values=[""], low_memory=False)
    ok = list(back.columns) == list(df.columns) and len(back) == len(df) and all(same_column(df[c], back[c]) for c in df.columns)
    assert ok, f"round trip failed: {src}"
    assert sha(src) == h0  # source untouched
    man.append(dict(item=item, original_file=rel(src), original_sha256=h0, conversion="parquet -> csv",
                    exported_file=f"{folder}/{dst.name}", rows=len(df), columns=df.shape[1],
                    exported_sha256=sha(dst), round_trip_exact=ok))
    for i, c in enumerate(df.columns):
        schema.append(dict(exported_file=f"{folder}/{dst.name}", position=i + 1, column=c,
                           parquet_dtype=str(df[c].dtype), missing=int(df[c].isna().sum())))
    print("ok", rel(src), df.shape)

for item, folder, src, name in cp:
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    dst = OUT / folder / name
    shutil.copyfile(src, dst)
    with open(dst, newline="") as fh:
        rows = list(csv.reader(fh))
    assert sha(src) == sha(dst)
    man.append(dict(item=item, original_file=rel(src), original_sha256=sha(src), conversion="already CSV: copied byte for byte",
                    exported_file=f"{folder}/{name}", rows=len(rows) - 1, columns=len(rows[0]),
                    exported_sha256=sha(dst), round_trip_exact=True))
    print("copied", rel(src))

pd.DataFrame(man).to_csv(OUT / "MANIFEST.csv", index=False)
pd.DataFrame(schema).to_csv(OUT / "COLUMN_SCHEMA.csv", index=False)
print(len(man), "files;", sum(m["conversion"] == "parquet -> csv" for m in man), "converted")
