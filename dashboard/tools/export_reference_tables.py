"""Export the documentation tables used by the Data and Resources page (build time, read-only).

Writes dashboard/artifacts/reference/feature_definitions.csv and financial_variables.csv from the frozen
research definitions (src/features/build_features.DEFINITIONS, configs/feature_mapping.yaml). Nothing is
recomputed; the existing data-mart artifacts are not touched.
Usage: dashboard/.venv/bin/python dashboard/tools/export_reference_tables.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from services.feature_meta import FEATURES  # noqa: E402
from services.research_link import DASH, ROOT  # noqa: E402
from src.features.build_features import DEFINITIONS  # noqa: E402

OUT = DASH / "artifacts/reference"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for f, m in FEATURES.items():
    group, formula, treatment = DEFINITIONS[f]
    rows.append(dict(feature=f, label=m["label"], model_group=group, display_unit=m["unit"],
                     definition_and_ipeds_source=formula, model_preprocessing=(treatment or "none") +
                     "; then training-median imputation and standardization (fitted per forecast origin)",
                     what_it_measures=m["what"], why_it_matters=m["why"], limitations=m["limits"],
                     observation_timing="finance: fiscal year t (IPEDS F2); fall enrollment: fall t; used from 1 January t+2"))
pd.DataFrame(rows).to_csv(OUT / "feature_definitions.csv", index=False)

mp = yaml.safe_load((ROOT / "configs/feature_mapping.yaml").read_text())
fin = [dict(column=k, ipeds_variable=v["code"], ipeds_title_pattern=v.get("title_regex", ""),
            component="IPEDS Finance F2 (FASB form, private not-for-profit)", unit="US dollars, nominal, as reported",
            note=v.get("partial", "")) for k, v in mp["finance_f2"].items()]
fin += [dict(column="fall_enrollment", ipeds_variable="EFTOTLT (EFALEVEL=1)", ipeds_title_pattern="", component="IPEDS Fall Enrollment (EF)", unit="students (headcount)", note=""),
        dict(column="fall_first_time", ipeds_variable="EFTOTLT (EFALEVEL=4)", ipeds_title_pattern="", component="IPEDS Fall Enrollment (EF)", unit="students (headcount)", note=""),
        dict(column="annual_enrollment", ipeds_variable="EFYTOTLT (EFFYLEV=1)", ipeds_title_pattern="", component="IPEDS 12-month Enrollment (EFFY)", unit="students (unduplicated headcount, July–June)", note="")]
pd.DataFrame(fin).to_csv(OUT / "financial_variables.csv", index=False)
print("written:", sorted(p.name for p in OUT.iterdir()))
