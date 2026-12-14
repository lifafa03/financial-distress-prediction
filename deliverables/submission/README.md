# Submission package

Rohan Reddy Solipuram, M.S. Financial Technology, Worcester Polytechnic Institute. Independent study supervised
by Prof. Kwamie Dunbar. Analysis date 13 December 2026.

| Folder | Contents |
|---|---|
| `01_final_audit_report/` | Final methodological verification (PASS / FLAG / FAIL), pre-submission audit (Critical / Major / Minor / Passed), final data-quality audit, feature-group ablation and sensitivity |
| `02_executive_summary/` | Two-page summary of question, design, results and limitations |
| `03_final_research_report/` | Full report with references |
| `04_methodology/` | Models and validation, events and labels, features, panel, data audit, limitations, decision log |
| `05_results/` | Evaluation results; metric tables of every current run (`runs/lag1_20261214_000632`, `runs/lag0_20261214_000715`, ablations, sensitivity analyses); result tables; audit outputs |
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
