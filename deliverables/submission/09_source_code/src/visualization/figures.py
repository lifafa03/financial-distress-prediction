"""Phase 12 — research figures (PNG 300 dpi + PDF), generated only from pipeline outputs.

Palette: validated categorical order blue/orange/aqua/yellow for E1-E4 (fixed, never cycled);
single-hue blue ramp for magnitude; blue<->red diverging with neutral gray midpoint.
Every figure has a backing CSV in results/tables or results/runs/<run_id>.

Usage: python -m src.visualization.figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from src.features.build_features import BASELINE, ENHANCED, ENHANCED_NEW

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results/figures"
TAB = ROOT / "results/tables"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
MODEL_COLORS = {"E1_HGB_baseline": "#257de0", "E2_HGB_enhanced": "#f47230",
                "E3_Hazard_baseline": "#00b894", "E4_Hazard_enhanced": "#f2a600"}
MODEL_LABELS = {"E1_HGB_baseline": "E1 HGB, baseline", "E2_HGB_enhanced": "E2 HGB, enhanced",
                "E3_Hazard_baseline": "E3 Hazard, baseline", "E4_Hazard_enhanced": "E4 Hazard, enhanced"}
LINESTYLE = {"E1_HGB_baseline": "-", "E2_HGB_enhanced": "--", "E3_Hazard_baseline": "-", "E4_Hazard_enhanced": "--"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29b9b", "#b8282a"])
CLOSURE, MERGER = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100,
})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def latest_run(lag=1) -> Path:
    return ROOT / "results/runs" / (ROOT / f"results/runs/LATEST_lag{lag}.txt").read_text().strip()


def fig_coverage():
    m = pd.read_csv(ROOT / "data/manifests/coverage_matrix.csv", index_col=0, keep_default_na=False)
    v = m.replace({"D+Dict": 2, "D": 1, "Dict": 1, "-": 0, "n/a": 0}).astype(float)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.imshow(v.values, cmap=LinearSegmentedColormap.from_list("c", ["#efefef", "#84b9f3", "#1b64be"]),
              vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(v.shape[1]), v.columns, rotation=0)
    ax.set_yticks(range(v.shape[0]), v.index)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            s = m.iloc[i, j]
            ax.text(j, i, "✓" if s == "D+Dict" else ("not yet\nreleased" if s == "n/a" else "–"), ha="center", va="center",
                    color="white" if s == "D+Dict" else TEXT2, fontsize=8 if s != "n/a" else 6)
    ax.grid(False)
    ax.set_title("Figure 1. IPEDS file coverage by file year (✓ = data file and dictionary present)")
    save(fig, "fig01_dataset_coverage")


def fig_counts():
    c = pd.read_csv(TAB / "panel_coverage_by_year.csv")
    c = c[c.year <= 2024]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for col, lab, colr in [("pnp4_institutions", "Private nonprofit 4-year (HD)", "#257de0"),
                           ("in_size_band", "…with trailing median fall enrollment 250–5,000", "#f47230"),
                           ("eligible", "…eligible after structural exclusions", "#00b894")]:
        ax.plot(c.year, c[col], color=colr, marker="o", ms=4)
        ax.annotate(lab, (c.year.iloc[-1], c[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=8)
    ax.set_ylim(0, 1900)
    ax.set_xlim(2011.5, 2029.5)
    ax.set_xticks(range(2012, 2025, 2))
    ax.set_ylabel("Institutions")
    ax.set_title("Figure 2. Institution counts by panel year")
    save(fig, "fig02_institution_counts")


def fig_events():
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv")
    p = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet")
    ev = ev[ev.unitid.isin(set(p[p.eligible].unitid))]
    t = ev.groupby(["event_year", "event_type"]).size().unstack(fill_value=0).reindex(range(2014, 2027), fill_value=0)
    t.to_csv(TAB / "events_by_year.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(t.index, t.get("closure", 0), color=CLOSURE, width=0.7, label="Closure", edgecolor="white", linewidth=1)
    ax.bar(t.index, t.get("merger_absorbed", 0), bottom=t.get("closure", 0), color=MERGER, width=0.7,
           label="Merger (absorbed)", edgecolor="white", linewidth=1)
    for x, tot in zip(t.index, t.sum(axis=1)):
        ax.text(x, tot + 0.3, str(int(tot)), ha="center", color=TEXT, fontsize=8)
    ax.set_ylim(0, t.sum(axis=1).max() + 2.5)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", visible=False)
    ax.set_xticks(t.index)
    ax.set_ylabel("Verified events")
    ax.legend(loc="upper left")
    ax.set_title("Figure 3. Verified closures and mergers among ever-eligible institutions\n"
                 "(2026 = events completed by 13 Dec 2026)")
    save(fig, "fig03_events_by_year")


def fig_missingness():
    c = pd.read_csv(TAB / "feature_coverage.csv", index_col=0)
    miss = 1 - c.T
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(miss.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(miss.shape[1]), miss.columns)
    ax.set_yticks(range(miss.shape[0]), miss.index)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("Share missing (eligible institution-years)")
    ax.set_title("Figure 4. Feature missingness by panel year\n(trend features are undefined in the first panel years by construction)")
    save(fig, "fig04_feature_missingness")


def fig_distributions(rows):
    k = rows[rows.known2 & (rows.window2_end <= pd.Timestamp("2026-12-31"))]
    feats = ["operating_margin", "core_operating_margin", "log_endowment", "log_enrollment",
             "unrestricted_na_to_expenses", "liabilities_to_assets", "tuition_discount_rate", "enroll_change_3y"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5))
    for ax, f in zip(axes.ravel(), feats):
        lo, hi = k[f].quantile([0.01, 0.99])
        data = [k.loc[k.y2 == 0, f].clip(lo, hi).dropna(), k.loc[k.y2 == 1, f].clip(lo, hi).dropna()]
        b = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=TEXT))
        for patch, col in zip(b["boxes"], ["#b6d5f8", "#f29b9b"]):
            patch.set_facecolor(col)
            patch.set_edgecolor(TEXT2)
        ax.set_xticks([1, 2], ["No event\nin 2 yrs", "Event\nwithin 2 yrs"])
        ax.set_title(f, fontsize=8.5)
    fig.suptitle("Figure 5. Financial indicators: rows followed by an event within two years vs. others "
                 "(primary design, clipped at 1st/99th pct)", fontsize=10)
    save(fig, "fig05_indicator_distributions")


def fig_correlation(rows):
    c = rows[ENHANCED].corr(method="spearman")
    c.to_csv(TAB / "feature_correlation_spearman.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(c.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c)), c.index, fontsize=7)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            if i != j and abs(c.iloc[i, j]) >= 0.6:
                ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color=TEXT)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
    ax.set_title("Figure 6. Feature correlation (enhanced set; |ρ| ≥ 0.6 annotated)")
    save(fig, "fig06_feature_correlation")


def fig_trajectories(rows):
    feats = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet")
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv")
    d = feats[feats.eligible].merge(ev[["unitid", "event_year"]], on="unitid", how="left")
    d["rel"] = d.year - d.event_year
    cols = ["core_operating_margin", "log_enrollment", "unrestricted_na_to_expenses", "endowment_to_expenses"]
    closers = d[d.rel.between(-6, -1)].groupby("rel")[cols].median()
    surv = d[d.event_year.isna()][cols].median()
    closers.to_csv(TAB / "pre_event_trajectories_median.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, f in zip(axes, cols):
        ax.plot(closers.index, closers[f], color="#ec4647", marker="o", ms=4, label="Institutions with a verified event")
        ax.axhline(surv[f], color=TEXT2, linestyle="--", linewidth=1.2, label="Median, never-event institutions")
        ax.set_title(f, fontsize=8.5)
        ax.set_xlabel("Panel year relative to event year")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.28)
    fig.suptitle("Figure 7. Median financial trajectories before closure or merger", fontsize=10)
    save(fig, "fig07_pre_event_trajectories")


def load_preds(run):
    return {m: pd.read_parquet(run / f"oot_predictions_{m}.parquet") for m in MODEL_COLORS}


def fig_pr_roc(preds, base):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for m, p in preds.items():
        pr, rc, _ = precision_recall_curve(p.y2, p.risk)
        from sklearn.metrics import average_precision_score
        ax.plot(rc, pr, color=MODEL_COLORS[m], linestyle=LINESTYLE[m], linewidth=1.8,
                label=f"{MODEL_LABELS[m]} (AP {average_precision_score(p.y2, p.risk):.3f})")
    ax.axhline(base, color=TEXT2, linewidth=1, linestyle=":", label=f"No-skill (prevalence {base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5)
    ax.set_title("Figure 8. Precision–recall, pooled rolling-origin test predictions")
    save(fig, "fig08_pr_curves")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    from sklearn.metrics import roc_auc_score
    for m, p in preds.items():
        fpr, tpr, _ = roc_curve(p.y2, p.risk)
        ax.plot(fpr, tpr, color=MODEL_COLORS[m], linestyle=LINESTYLE[m], linewidth=1.8,
                label=f"{MODEL_LABELS[m]} (AUC {roc_auc_score(p.y2, p.risk):.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle=":")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(fontsize=7.5)
    ax.set_title("Figure 9. ROC curves (secondary metric)")
    save(fig, "fig09_roc_curves")


def fig_calibration(run):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    mx = 0
    for m in MODEL_COLORS:
        c = pd.read_csv(run / f"calibration_{m}.csv")
        ax.plot(c.mean_pred, c.observed, color=MODEL_COLORS[m], marker="o", ms=4, linestyle=LINESTYLE[m],
                linewidth=1.5, label=MODEL_LABELS[m])
        mx = max(mx, c.mean_pred.max(), c.observed.max())
    ax.plot([0, mx], [0, mx], color=TEXT2, linewidth=1, linestyle=":", label="Perfect calibration")
    ax.set_xlabel("Mean predicted two-year risk (decile)")
    ax.set_ylabel("Observed two-year event rate")
    ax.legend(fontsize=7.5)
    ax.set_title("Figure 10. Calibration by predicted-risk decile")
    save(fig, "fig10_calibration")


def fig_comparison(run, run0):
    boot = pd.read_csv(run / "bootstrap_ci.csv")
    s = pd.read_csv(run / "metrics_summary.csv")
    s = s[s.design == "rolling_origin"].set_index("model")
    s0 = pd.read_csv(run0 / "metrics_summary.csv")
    s0 = s0[s0.design == "rolling_origin"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    ms = list(MODEL_COLORS)[::-1]
    for ax, ss, title, b in [(axes[0], s, "Primary: publication-lag-adjusted (lag 1)", boot),
                             (axes[1], s0, "Prior-study timing (lag 0)", pd.read_csv(run0 / "bootstrap_ci.csv"))]:
        for i, m in enumerate(ms):
            r = b[(b.model == m) & (b.metric == "average_precision")].iloc[0]
            ap = ss.loc[m, "average_precision"]
            ax.plot([r.lo, r.hi], [i, i], color=MODEL_COLORS[m], linewidth=2)
            ax.plot(ap, i, "o", color=MODEL_COLORS[m], ms=8)
            ax.text(r.hi + 0.005, i, f"{ap:.3f}", va="center", fontsize=8, color=TEXT)
            ax.plot(ss.loc[m, "prevalence"], i, "|", color=TEXT2, ms=10)
        ax.set_yticks(range(len(ms)), [MODEL_LABELS[m] for m in ms])
        ax.set_xlabel("Average precision (95% institution-bootstrap CI); | = prevalence")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 0.33)
    fig.suptitle("Figure 11. Model comparison on identical rolling-origin test rows", fontsize=10)
    save(fig, "fig11_model_comparison")


def fig_capture(run):
    s = pd.read_csv(run / "metrics_summary.csv")
    s = s[(s.design == "rolling_origin") & s.model.isin(MODEL_COLORS)].set_index("model").loc[list(MODEL_COLORS)]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(3)
    w = 0.2
    for i, m in enumerate(MODEL_COLORS):
        vals = [s.loc[m, f"inst_capture_top{k}"] for k in (5, 10, 20)]
        bars = ax.bar(x + (i - 1.5) * w, vals, w - 0.02, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        if m == "E4_Hazard_enhanced" or m == "E1_HGB_baseline":
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(x, ["Top 5%", "Top 10%", "Top 20%"])
    ax.set_ylabel("Share of event institutions flagged")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("Figure 12. Event institutions flagged at an origin whose window contains the event\n(capture definition A, primary design)")
    save(fig, "fig12_topk_capture")


def fig_coefficients():
    t = pd.read_csv(TAB / "hazard_coefficients_E4_enhanced_lag1.csv", index_col=0).iloc[2:]
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    y = np.arange(len(t))
    sig = (t.or_ci_low > 1) | (t.or_ci_high < 1)
    for yi, (f, r), s in zip(y, t.iterrows(), sig):
        col = "#1b64be" if s else "#9c9c9c"
        ax.plot([r.or_ci_low, r.or_ci_high], [yi, yi], color=col, linewidth=2)
        ax.plot(r.odds_ratio, yi, "o", color=col, ms=6)
    ax.axvline(1, color=TEXT2, linewidth=1)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
    ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y, [f + (" (new)" if f in ENHANCED_NEW else "") for f in t.index], fontsize=8)
    ax.set_xlabel("Odds ratio per 1 SD (log scale), 95% cluster-robust CI")
    ax.set_title("Figure 13. Discrete-time logistic hazard (E4, full sample)\n"
                 "blue = 95% CI excludes 1; odds ratios of the annual conditional probability, not hazard ratios")
    save(fig, "fig13_hazard_coefficients")


def fig_case_trajectories(preds):
    p = preds["E4_Hazard_enhanced"]
    ev = p[p.event_date.notna()].groupby("unitid").agg(n=("origin_year", "size"), ed=("event_date", "first"),
                                                         name=("institution_name", "first"))
    picks = ev[ev.n >= 4].sort_values("ed").tail(6)
    base = p.groupby("origin_year").risk.median()
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharey=True)
    for ax, (u, r) in zip(axes.ravel(), picks.iterrows()):
        g = p[p.unitid == u].sort_values("origin_year")
        ax.plot(base.index, base.values, color=TEXT2, linestyle="--", linewidth=1.2, label="Median, all institutions")
        ax.plot(g.origin_year, g.risk, color="#ec4647", marker="o", ms=4, label="Predicted two-year risk")
        q90 = p.groupby("origin_year").risk.quantile(0.9)
        ax.plot(q90.index, q90.values, color="#84b9f3", linewidth=1, label="Top-decile threshold")
        ax.axvline(r.ed.year + (r.ed.day_of_year / 365), color=TEXT, linewidth=1)
        ax.set_title(f"{r['name'][:34]}\n(event {r.ed.date()})", fontsize=8)
        ax.set_yscale("log")
    axes[0, 0].legend(fontsize=6.5, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("Prediction origin year")
    fig.suptitle("Figure 14. Out-of-time risk trajectories for selected institutions with verified events (E4)", fontsize=10)
    save(fig, "fig14_case_trajectories")


def fig_lead(run):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    edges = np.arange(0, 10, 1.0)
    models = ["E1_HGB_baseline", "E4_Hazard_enhanced"]
    rows, w = [], 0.4
    for k, m in enumerate(models):
        lt = pd.read_csv(run / f"lead_time_{m}.csv")
        cnt, _ = np.histogram(lt.lead_years.dropna(), bins=edges)
        nf = int((~lt.ever_flagged).sum())
        ax.bar(edges[:-1] + 0.5 + (k - 0.5) * w, cnt, width=w - 0.04, color=MODEL_COLORS[m],
               label=f"{MODEL_LABELS[m]}: flagged {len(lt) - nf}/{len(lt)}, median lead {lt.lead_years.median():.1f} y among flagged")
        rows.append(dict(model=m, n_event_inst=len(lt), ever_flagged=int(lt.ever_flagged.sum()),
                         median_lead_years=lt.lead_years.median()))
    pd.DataFrame(rows).to_csv(TAB / "lead_time_summary.csv", index=False)
    ax.set_xticks(edges[:-1] + 0.5, [f"{int(a)}–{int(a) + 1}" for a in edges[:-1]])
    ax.set_xlabel("Years between first top-decile flag (prediction origin) and event")
    ax.set_ylabel("Institutions")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.set_title("Figure 15. Lead time of first top-decile flag before the event\n(any prior flag, capture definition B, primary design)")
    save(fig, "fig15_lead_time")


def fig_feature_group_ablation():
    """Exploratory feature-group ablation (hazard model, lag 1; D-34). Not used for selection."""
    f = TAB / "feature_group_ablation.csv"
    if not f.exists():
        return
    a = pd.read_csv(f)
    lab = {"A0_baseline": "A0 Baseline (10)", "A1_profitability": "A1 + profitability (3)",
           "A2_balance_sheet": "A2 + balance sheet (3)", "A3_growth_pricing": "A3 + growth / pricing (2)",
           "A4_demand": "A4 + demand (3)", "A5_all21": "A5 All 21 (= E4)"}
    a = a.iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    hi_c, lo_c = "#1b64be", "#9a9a9a"
    for i, r in a.iterrows():
        c = hi_c if r.config in ("A2_balance_sheet", "A5_all21") else lo_c
        axes[0].plot([r.ap_ci_lo, r.ap_ci_hi], [i, i], color=c, linewidth=2)
        axes[0].plot(r.average_precision, i, "o", color=c, ms=8)
        axes[0].text(r.ap_ci_hi + 0.006, i, f"{r.average_precision:.3f}", va="center", fontsize=8, color=TEXT)
        if r.config != "A0_baseline":
            sig = r.delta_ap_vs_A0_lo > 0 or r.delta_ap_vs_A0_hi < 0
            c2 = hi_c if sig else lo_c
            axes[1].plot([r.delta_ap_vs_A0_lo, r.delta_ap_vs_A0_hi], [i, i], color=c2, linewidth=2)
            axes[1].plot(r.delta_ap_vs_A0, i, "o", color=c2, ms=8)
            axes[1].text(r.delta_ap_vs_A0_hi + 0.004, i, f"{r.delta_ap_vs_A0:+.3f}", va="center", fontsize=8, color=TEXT)
    axes[0].axvline(a.n_pos.iloc[0] / a.n_rows.iloc[0], color=TEXT2, linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("Average precision\n(95% institution-bootstrap CI; dotted = prevalence)")
    axes[0].set_xlim(0, 0.32)
    axes[1].axvline(0, color=TEXT2, linewidth=0.8)
    axes[1].set_xlabel("Paired difference in AP vs A0\n(95% CI; blue = excludes 0)")
    axes[0].set_yticks(range(len(a)), [lab[c] for c in a.config])
    fig.suptitle("Feature-group ablation, discrete-time hazard model, identical rolling-origin rows (exploratory)", fontsize=10)
    save(fig, "feature_group_ablation")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    run, run0 = latest_run(1), latest_run(0)
    rows = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    preds = load_preds(run)
    fig_coverage(); fig_counts(); fig_events(); fig_missingness()
    fig_distributions(rows); fig_correlation(rows); fig_trajectories(rows)
    fig_pr_roc(preds, preds["E1_HGB_baseline"].y2.mean())
    fig_calibration(run); fig_comparison(run, run0); fig_capture(run)
    fig_coefficients(); fig_case_trajectories(preds); fig_lead(run)
    fig_feature_group_ablation()
    print("figures written:", len(list(FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
