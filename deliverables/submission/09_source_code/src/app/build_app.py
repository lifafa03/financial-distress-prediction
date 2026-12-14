"""Bundle the whole study into deliverables/:

  financial_distress_study.html   one self-contained, offline application: final report, interactive
                                  results explorer, all 15 figures, every methods document, decision log,
                                  run IDs and reproduction commands. Opens in any browser; no server.
  financial_distress_study_bundle.zip   code, configs, tests, reports, results (runs, tables, figures),
                                  processed data and manifests. Raw IPEDS copies are excluded (public
                                  NCES files; re-acquired by the audit step).

Everything is generated from files on disk; no number is typed by hand.
Usage: python -m src.app.build_app
"""
from __future__ import annotations

import base64
import html
import io
import json
import zipfile
from pathlib import Path

import markdown
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deliverables"
RUNS = ROOT / "results/runs"
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"

DOCS = [("executive_summary", "Executive summary"), ("final_audit_report", "Final audit report"),
        ("final_methodological_verification", "Final methodological verification"), ("final_data_quality_audit", "Data-quality audit"), ("feature_engineering_sensitivity", "Feature-group ablation and sensitivity"),
        ("final_research_report", "Final research report"), ("evaluation_results", "Evaluation results"),
        ("model_methodology", "Models and validation"), ("event_label_methodology", "Events and labels"),
        ("feature_engineering", "Feature engineering"), ("panel_construction", "Schema mapping and panel"),
        ("data_audit", "Dataset audit"), ("data_sources", "Data sources"),
        ("research_limitations", "Limitations"), ("decision_log", "Decision log")]
LABELS = {"E1_HGB_baseline": "E1 HGB, baseline", "E2_HGB_enhanced": "E2 HGB, enhanced",
          "E3_Hazard_baseline": "E3 Hazard, baseline", "E4_Hazard_enhanced": "E4 Hazard, enhanced",
          "E3b_HazardL2_baseline": "E3b Hazard L2, baseline", "E4b_HazardL2_enhanced": "E4b Hazard L2, enhanced"}
CAPTIONS = {
    1: "IPEDS file coverage by family and file year. FY2025 finance and fall-2025 enrollment are not yet released.",
    2: "Institution counts by panel year: all private nonprofit 4-year, size band, and the eligible population.",
    3: "Verified closures and absorptions among ever-eligible institutions (2026 through 13 December).",
    4: "Share of eligible institution-years missing each feature. Trend features are undefined in the first years by construction.",
    5: "Distributions of key indicators for rows followed by an event within two years vs. all others (primary design).",
    6: "Spearman correlation among the 21 enhanced features; pairs with |ρ| ≥ 0.6 annotated.",
    7: "Median trajectories in the six years before closure or merger, against the median of never-event institutions.",
    8: "Precision–recall curves, pooled rolling-origin test predictions (primary design).",
    9: "ROC curves (secondary metric).",
    10: "Calibration by predicted-risk decile.",
    11: "Average precision with 95% institution-bootstrap intervals, both timing designs.",
    12: "Share of event institutions flagged in yearly top-5/10/20% watch lists at an origin whose two-year window contains the event (capture definition A).",
    13: "Discrete-time hazard odds ratios per 1 SD (E4, full sample, cluster-robust 95% CI).",
    14: "Out-of-time risk trajectories (E4) for institutions that closed or merged in 2026.",
    15: "Years between the first top-decile flag at any origin on or before the event and the event (capture definition B).",
    16: "Exploratory feature-group ablation, discrete-time hazard model, identical rolling-origin rows; not used for selection.",
}


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def md(path: Path) -> str:
    h = markdown.markdown(path.read_text(), extensions=["tables", "fenced_code", "sane_lists"])
    return h.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def img64(p: Path, width: int = 1600) -> str:
    im = Image.open(p).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def run_data(run_id: str) -> dict:
    d = RUNS / run_id
    s = pd.read_csv(d / "metrics_summary.csv")
    s = s[s.design == "rolling_origin"]
    b = pd.read_csv(d / "bootstrap_ci.csv")
    ci = {r.model: [r.lo, r.hi] for r in b[b.metric == "average_precision"].itertuples()}
    deltas = [dict(c=r.model.replace(" minus ", " − "), lo=r.lo, hi=r.hi, p=r.share_positive)
              for r in b[b.metric == "delta_average_precision"].itertuples()]
    po = pd.read_csv(d / "metrics_per_origin.csv")
    models = []
    for r in s.itertuples():
        models.append(dict(id=r.model, label=LABELS.get(r.model, r.model), ap=r.average_precision,
                           ci=ci.get(r.model), roc=r.roc_auc, brier=r.brier, mpo=r.mean_per_origin_ap,
                           p10=r.precision_top10, cap10=r.inst_capture_top10, cap5=r.inst_capture_top5,
                           cap20=r.inst_capture_top20, prev=r.prevalence))
    origins = sorted(po.origin_year.unique().tolist())
    per = {m: [float(po[(po.model == m) & (po.origin_year == o)].average_precision.iloc[0])
               if len(po[(po.model == m) & (po.origin_year == o)]) else None for o in origins]
           for m in s.model}
    pos = [int(po[po.origin_year == o].pos.iloc[0]) for o in origins]
    r0 = s.iloc[0]
    return dict(run=run_id, models=models, deltas=deltas, origins=origins, per=per, pos=pos,
                n=int(r0.n_rows), npos=int(r0.n_pos), ninst=int(r0.n_event_inst), prev=float(r0.prevalence))


def ablation() -> list:
    out = []
    for p in sorted(RUNS.glob("ablation_overlap_lag*")):
        s = pd.read_csv(p / "metrics_summary.csv")
        b = pd.read_csv(p / "bootstrap_ci.csv")
        dl = b[b.metric == "delta_average_precision"].iloc[0]
        lag = json.loads((p / "run_config.json").read_text())["lag"]
        out.append(dict(run=p.name, lag=lag, ours=s.iloc[0].average_precision, theirs=s.iloc[1].average_precision,
                        ours_mpo=s.iloc[0].mean_per_origin_ap, theirs_mpo=s.iloc[1].mean_per_origin_ap,
                        lo=dl.lo, hi=dl.hi))
    return out


def table_html(df: pd.DataFrame, cls="stack") -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def build_html() -> str:
    lag1 = (RUNS / "LATEST_lag1.txt").read_text().strip()
    lag0 = (RUNS / "LATEST_lag0.txt").read_text().strip()
    data = {"1": run_data(lag1), "0": run_data(lag0), "abl": ablation()}
    m = {x["id"]: x for x in data["1"]["models"]}
    e1, e4 = m["E1_HGB_baseline"], m["E4_Hazard_enhanced"]
    d41 = next(x for x in data["1"]["deltas"] if x["c"] == "E4_Hazard_enhanced − E1_HGB_baseline")
    ab0 = next(a for a in data["abl"] if a["lag"] == 0)
    ninst = data["1"]["ninst"]
    figs = sorted(FIG.glob("fig*.png")) + [FIG / "feature_group_ablation.png"]
    fig_items = "".join(
        f'<figure><button class="zoom" data-i="{i}" aria-label="Enlarge figure {i + 1}"><img loading="lazy" src="{img64(p)}" '
        f'alt="Figure {i + 1}. {esc(CAPTIONS.get(i + 1, p.stem))}"></button><figcaption><b>Figure {i + 1}.</b> '
        f'{esc(CAPTIONS.get(i + 1, p.stem))}</figcaption></figure>' for i, p in enumerate(figs))
    docs = "".join(
        f'<details id="doc-{k}"{" open" if k == "final_research_report" else ""}><summary>{esc(t)}</summary>'
        f'<div class="md">{md(ROOT / "reports" / f"{k}.md")}</div></details>'
        for k, t in DOCS if (ROOT / "reports" / f"{k}.md").exists())
    missed = pd.read_csv(TAB / "missed_events_E4_Hazard_enhanced.csv")[["institution_name", "event_type", "effective_date",
                                                                       "flagged_in_window", "flagged_any_prior"]]
    missed.columns = ["Institution", "Event", "Effective date", "Captured, A (in window)", "Captured, B (any prior flag)"]
    for c in missed.columns[-2:]:
        missed[c] = missed[c].map({True: "yes", False: "no"})
    missed["Event"] = missed["Event"].str.replace("merger_absorbed", "merger (absorbed)")
    fp = pd.read_csv(TAB / "false_positive_summary.csv")
    fp["model"] = fp.model.map(LABELS)
    fp = fp[["model", "flagged_negative_rows", "flagged_negative_institutions", "of_which_later_event_outside_window",
             "of_which_no_event_through_analysis_date", "event_institutions", "captured_A_in_window", "captured_B_any_prior"]]
    fp.columns = ["Model", "Flagged rows, no event in window", "Distinct institutions",
                  "Later event outside window", "No event through 13 Dec 2026", "Event institutions",
                  "Captured, A (in window)", "Captured, B (any prior flag)"]
    coef = pd.read_csv(TAB / "hazard_coefficients_E4_enhanced_lag1.csv", index_col=0).iloc[2:]
    coef = coef.assign(OR=coef.odds_ratio.round(3), CI=[f"{a:.2f}–{b:.2f}" for a, b in zip(coef.or_ci_low, coef.or_ci_high)],
                       p=coef.p_value.round(3))[["OR", "CI", "p"]].reset_index().rename(columns={"index": "Feature", "OR": "Odds ratio per SD", "CI": "95% CI"})
    runs_index = md(RUNS / "RUNS_INDEX.md")
    readme = md(ROOT / "README.md")
    cfg = json.loads((RUNS / lag1 / "run_config.json").read_text())
    tpl = (Path(__file__).parent / "template.html").read_text()
    s1 = pd.read_csv(RUNS / lag1 / "metrics_summary.csv").query("design == 'rolling_origin'").set_index("model")
    sx = pd.read_csv(next((RUNS / lag1).glob("metrics_summary_excl*.csv"))).set_index("model")
    bx = pd.read_csv(next((RUNS / lag1).glob("bootstrap_ci_excl*.csv")))
    dx = bx[(bx.model == "E4_Hazard_enhanced minus E1_HGB_baseline") & (bx.metric == "delta_average_precision")].iloc[0]
    abl = pd.read_csv(TAB / "feature_group_ablation.csv").set_index("config")
    cb = pd.read_csv(TAB / "capture_by_definition.csv").query("model == 'E4_Hazard_enhanced'")
    cap = lambda d, t, c: str(int(cb[(cb.definition == d) & (cb.event_type == t)][c].iloc[0]))
    rep = {
        "%%DATA%%": json.dumps(data).replace("</", "<\\/"),
        "%%E1AP%%": f"{e1['ap']:.3f}", "%%E4AP%%": f"{e4['ap']:.3f}",
        "%%DLO%%": f"{d41['lo']:.3f}", "%%DHI%%": f"{d41['hi']:.3f}", "%%DPT%%": f"+{e4['ap'] - e1['ap']:.3f}",
        "%%E4CAP%%": str(round(e4["cap10"] * ninst)), "%%E1CAP%%": str(round(e1["cap10"] * ninst)), "%%NINST%%": str(ninst),
        "%%PREV%%": f"{data['1']['prev']:.3f}", "%%E4P10%%": f"{e4['p10']:.2f}",
        "%%AB_THEIRS%%": f"{ab0['theirs_mpo']:.3f}", "%%AB_OURS%%": f"{ab0['ours_mpo']:.3f}",
        "%%AB_LO%%": f"{ab0['lo']:.3f}", "%%AB_HI%%": f"{ab0['hi']:.3f}", "%%AB_D%%": f"+{ab0['theirs'] - ab0['ours']:.3f}",
        "%%LAG1%%": esc(lag1), "%%LAG0%%": esc(lag0), "%%NROWS%%": f"{data['1']['n']:,}", "%%NPOS%%": str(data["1"]["npos"]),
        "%%FIGS%%": fig_items, "%%DOCS%%": docs, "%%MISSED%%": table_html(missed), "%%FP%%": table_html(fp),
        "%%COEF%%": table_html(coef), "%%RUNS%%": runs_index, "%%README%%": readme,
        "%%CONFIG%%": esc(json.dumps(cfg, indent=2)),
        "%%E4CAPB%%": str(int(s1.loc["E4_Hazard_enhanced", "inst_anyflag_caught_top10"])),
        "%%E1CAPB%%": str(int(s1.loc["E1_HGB_baseline", "inst_anyflag_caught_top10"])),
        "%%E1AP_X%%": f"{sx.loc['E1_HGB_baseline', 'average_precision']:.3f}",
        "%%E4AP_X%%": f"{sx.loc['E4_Hazard_enhanced', 'average_precision']:.3f}",
        "%%DPT_X%%": f"{sx.loc['E4_Hazard_enhanced', 'average_precision'] - sx.loc['E1_HGB_baseline', 'average_precision']:+.3f}",
        "%%DLO_X%%": f"{dx.lo:.3f}", "%%DHI_X%%": f"{dx.hi:.3f}",
        "%%N_M%%": cap("A_in_window", "merger_absorbed", "event_institutions"),
        "%%N_C%%": cap("A_in_window", "closure", "event_institutions"),
        "%%MISS_MA%%": cap("A_in_window", "merger_absorbed", "missed"),
        "%%MISS_CA%%": cap("A_in_window", "closure", "missed"),
        "%%MISS_MB%%": cap("B_any_prior_flag", "merger_absorbed", "missed"),
        "%%MISS_CB%%": cap("B_any_prior_flag", "closure", "missed"),
        "%%A2D%%": f"{abl.loc['A2_balance_sheet', 'delta_ap_vs_A0']:+.3f}",
        "%%A2LO%%": f"{abl.loc['A2_balance_sheet', 'delta_ap_vs_A0_lo']:.3f}",
        "%%A2HI%%": f"{abl.loc['A2_balance_sheet', 'delta_ap_vs_A0_hi']:.3f}",
    }
    for k, v in rep.items():
        assert k in tpl, k
        tpl = tpl.replace(k, v)
    return tpl


def build_zip(path: Path) -> int:
    keep = ["README.md", "run_pipeline.py", "pyproject.toml", "requirements.txt", "requirements.lock.txt", ".gitignore"]
    dirs = ["configs", "src", "tests", "reports", "results", "data/processed", "data/manifests",
            "data/raw/closures_mergers", "deliverables/financial_distress_study.html"]
    n = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in keep:
            if (ROOT / f).exists():
                z.write(ROOT / f, f"financial_distress_research/{f}"); n += 1
        for d in dirs:
            p = ROOT / d
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.name == ".DS_Store":
                    continue
                z.write(f, f"financial_distress_research/{f.relative_to(ROOT)}"); n += 1
    return n


def main() -> None:
    OUT.mkdir(exist_ok=True)
    h = OUT / "financial_distress_study.html"
    h.write_text(build_html())
    n = build_zip(OUT / "financial_distress_study_bundle.zip")
    print(f"{h} ({h.stat().st_size / 1e6:.1f} MB)")
    print(f"{OUT / 'financial_distress_study_bundle.zip'} ({n} files, "
          f"{(OUT / 'financial_distress_study_bundle.zip').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
