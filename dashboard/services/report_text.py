"""Deterministic content of the institutional PDF reports (Executive Brief and Detailed Assessment).

Every sentence is assembled by fixed rules from the stored values: the institution's indicators, the same-origin
cohort, the saved prediction and the existing model contributions. No language model is used and nothing is
estimated here: the risk figures, coefficients and contributions are read, never recomputed.

Hindsight rule: a forecast made on 1 January O uses panel years <= O-2 (FY O-2 finance, fall O-2 enrollment; public
around January O). The report body shows only those years. Later financial years and verified outcomes are
kept in a separate, labelled "after the forecast date" part of historical reports.

Financial reading vs model reading: the financial reading compares the value with the median of similar colleges
(same forecast year) in the indicator's financially weaker direction. The model reading is the fitted contribution
beta*z (annual log-odds, relative to the training average, holding the other 20 indicators fixed). The two can
point in different directions; the reports say so explicitly where they do.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from services.explainability import NEUTRAL_LOGODDS
from services.feature_meta import FEATURES, ORDER
from services.guidance import indicator_rows, investigation_prompts

E4 = "E4_Hazard_enhanced"
THEMES = {
    "Operating results": ["core_operating_margin", "operating_margin", "deficit_streak", "cumulative_core_deficit_3y",
                          "core_margin_volatility_3y", "revenue_expense_growth_gap"],
    "Enrollment and demand": ["log_enrollment", "enroll_change_3y", "first_time_change_1y", "annual_enrollment_change_1y",
                              "enroll_decline_streak"],
    "Revenue model and pricing": ["tuition_dependence", "net_tuition_per_student", "tuition_discount_rate"],
    "Reserves and leverage": ["unrestricted_na_to_expenses", "endowment_to_expenses", "log_endowment", "liabilities_to_assets"],
    "Program mix (no financially weaker direction)": ["stem_share", "business_share", "health_share"],
}
SUSTAINABILITY = ["core_operating_margin", "operating_margin", "cumulative_core_deficit_3y", "deficit_streak",
                  "revenue_expense_growth_gap", "liabilities_to_assets", "unrestricted_na_to_expenses",
                  "endowment_to_expenses", "tuition_dependence", "tuition_discount_rate", "net_tuition_per_student"]
EVENT_WORDS = {"closure": "closure", "merger_absorbed": "absorption in a merger"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def long_date(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def pct_text(x, d=1) -> str:
    if pd.isna(x):
        return "not available"
    return "less than 0.1%" if 0 <= x < 0.0005 else f"{100 * x:.{d}f}%"


def signed(x, d=0) -> str:
    """Signed number with a typographic minus sign."""
    return f"{x:+.{d}f}".replace("-", "−")


def minus(s: str) -> str:
    """Typographic minus for negative numbers in formatted values (hyphens inside words are kept)."""
    return re.sub(r"(?<![\w])-(?=[\d$.])", "−", s)


LOGCHG = {"enroll_change_3y", "first_time_change_1y", "annual_enrollment_change_1y"}


def plain(f: str, x) -> str:
    """Reader-facing value: no logarithms (the technical form stays in the appendix)."""
    if pd.isna(x):
        return "not reported"
    if f == "log_endowment":
        v = math.expm1(x)
        return f"${v / 1e9:,.2f}B" if v >= 1e9 else f"${v / 1e6:,.1f}M"
    if f == "log_enrollment":
        return f"{math.expm1(x):,.0f} students"
    if f in LOGCHG:
        return f"{signed(100 * math.expm1(x), 1)}%"
    if f == "revenue_expense_growth_gap":
        return f"{signed(100 * x, 1)} pts"
    return minus(FEATURES[f]["fmt"](x))


def share(x) -> str:
    """Shares are rounded down so that a position is never overstated (99.6% -> 99%)."""
    return f"{math.floor(x + 1e-9):.0f}%"


def share_below(percentile: float, n: int) -> float:
    """% of the same-origin cohort with a lower estimate (percentile = share at or below, including itself)."""
    return max(0.0, (percentile / 100.0 * n - 1.0) / n * 100.0)


def money(x) -> str:
    if pd.isna(x):
        return "not reported"
    s = "−" if x < 0 else ""
    x = abs(x)
    return f"{s}${x / 1e9:,.2f} billion" if x >= 1e9 else f"{s}${x / 1e6:,.1f} million"


@dataclass
class ReportContext:
    inst: pd.Series
    fc: pd.Series | None
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)       # 21 indicator rows with readings
    cohort_pred: pd.DataFrame = field(default_factory=pd.DataFrame)
    fin_used: pd.DataFrame = field(default_factory=pd.DataFrame)   # panel years <= predictor year
    fin_after: pd.DataFrame = field(default_factory=pd.DataFrame)  # later years (historical reports only)
    metrics: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.fc is not None

    @property
    def hist(self) -> bool:
        return self.scored and self.fc["mode"] == "historical"

    @property
    def P(self) -> int:
        return int(self.fc.predictor_year)

    @property
    def O(self) -> int:
        return int(self.fc.origin_year)


def _strength(value, weak, cohort_vals: pd.Series):
    """Shares of the cohort that are financially weaker / stronger than the value, and a mid-rank strength
    percentile (0 = financially weakest, 100 = strongest). None for indicators without a weaker direction."""
    v = cohort_vals.dropna().to_numpy(float)
    if pd.isna(value) or not weak or v.size == 0:
        return np.nan, np.nan, np.nan
    lower, higher = (v < value).mean(), (v > value).mean()
    weaker, stronger = (lower, higher) if weak == "low" else (higher, lower)
    return 100 * weaker, 100 * stronger, 100 * (weaker + (1 - weaker - stronger) / 2)


def build_context(inst, fc, contrib, cohort_contrib, cohort_pred, fin, research, manifest) -> ReportContext:
    ctx = ReportContext(inst=inst, fc=fc, manifest=manifest,
                        metrics=next((s for s in research.get("summary", []) if s["model"] == E4), {}))
    if fc is None:
        return ctx
    rows = indicator_rows(contrib, cohort_contrib)
    ext = []
    for r in rows.itertuples():
        cv = cohort_contrib[cohort_contrib.feature == r.feature].raw_value
        raw = contrib[contrib.feature == r.feature].raw_value.iloc[0]
        weaker, stronger, strength = _strength(raw, FEATURES[r.feature].get("weak"), cv)
        ext.append(dict(raw_value=raw, share_weaker=weaker, share_stronger=stronger, strength_pct=strength,
                        peer_raw=contrib[contrib.feature == r.feature].peer_median.iloc[0],
                        train_reference=contrib[contrib.feature == r.feature].train_reference.iloc[0],
                        z=contrib[contrib.feature == r.feature].z.iloc[0],
                        beta=contrib[contrib.feature == r.feature].beta.iloc[0],
                        cohort_q25=cv.quantile(.25), cohort_q75=cv.quantile(.75)))
    ctx.rows = pd.concat([rows, pd.DataFrame(ext)], axis=1)
    for c in ("value", "peer_median"):
        ctx.rows[c] = ctx.rows[c].map(minus)
    ctx.rows["plain"] = [plain(f, x) for f, x in zip(ctx.rows.feature, ctx.rows.raw_value)]
    ctx.rows["peer_plain"] = [plain(f, x) for f, x in zip(ctx.rows.feature, ctx.rows.peer_raw)]
    # report readings use strict shares, so ties (e.g. many colleges with a deficit streak of 1) are not
    # counted as the weakest or strongest quarter
    ctx.rows["wq_strict"] = ctx.rows.share_stronger >= 75
    ctx.rows["sq_strict"] = ctx.rows.share_weaker >= 75
    ctx.rows["directional"] = [bool(FEATURES[f].get("weak")) for f in ctx.rows.feature]
    ctx.rows["financial_reading"] = [financial_reading(r) for r in ctx.rows.itertuples()]
    ctx.rows["model_reading"] = [model_reading(c) for c in ctx.rows.contribution]
    ctx.rows["readings_differ"] = [readings_differ(r) for r in ctx.rows.itertuples()]
    ctx.cohort_pred = cohort_pred
    f = fin[fin.unitid == inst.unitid].sort_values("year")
    ctx.fin_used = f[f.year <= int(fc.predictor_year)].reset_index(drop=True)
    ctx.fin_after = (f[f.year > int(fc.predictor_year)].reset_index(drop=True) if fc["mode"] == "historical"
                     else f.iloc[0:0])
    return ctx


# ---- readings ------------------------------------------------------------------------------------------------
def position_phrase(r) -> str:
    if r.imputed:
        return "not reported"
    if not FEATURES[r.feature].get("weak"):
        k = int(round(r.cohort_percentile))
        return f"around the {k}{_ord(k)} percentile of similar colleges"
    if r.share_stronger >= 50:
        return f"financially weaker than {share(r.share_stronger)} of similar colleges"
    if r.share_weaker >= 50:
        return f"financially stronger than {share(r.share_weaker)} of similar colleges"
    if r.share_stronger == 0:
        return f"at the most favorable end, together with {share(100 - r.share_weaker)} of similar colleges"
    return "close to the typical similar college"


def financial_reading(r) -> str:
    if r.imputed:
        return "Not reported"
    if not FEATURES[r.feature].get("weak"):
        return "No weaker direction"
    if r.relative_to_peers.startswith("financially weaker"):
        return "Weaker: weakest quarter" if r.wq_strict else "Weaker than median"
    if r.relative_to_peers.startswith("financially stronger"):
        return "Stronger: strongest quarter" if r.sq_strict else "Stronger than median"
    return "At median"


def model_reading(c) -> str:
    return "Raises estimate" if c >= NEUTRAL_LOGODDS else ("Lowers estimate" if c <= -NEUTRAL_LOGODDS else "Little effect")


def readings_differ(r) -> bool:
    if r.imputed or not FEATURES[r.feature].get("weak") or abs(r.contribution) < NEUTRAL_LOGODDS:
        return False
    if r.relative_to_peers.startswith("financially weaker"):
        return r.contribution <= -NEUTRAL_LOGODDS
    if r.relative_to_peers.startswith("financially stronger"):
        return r.contribution >= NEUTRAL_LOGODDS
    return False


def meaning(r, P: int) -> str:
    """One plain-language sentence about what the value means (no comparison)."""
    return minus(_meaning(r, P))


def _meaning(r, P: int) -> str:
    f, x = r.feature, r.raw_value
    if r.imputed or pd.isna(x):
        return f"Not reported for FY{P}; the model used a typical (training median) value, so this is a data gap, not a finding."
    if f == "operating_margin":
        return ("Expenses exceeded total revenue, even counting investment returns." if x < 0
                else "Total revenue, including investment returns, covered expenses.")
    if f == "core_operating_margin":
        return ("Day-to-day operations ran a deficit before investment returns." if x < 0
                else "Day-to-day operations covered their costs before investment returns.")
    if f == "deficit_streak":
        n = int(x)
        return (f"FY{P} was the {n}{_ord(n)} consecutive year with an overall deficit." if n >= 2 else
                f"FY{P} had an overall deficit; the year before did not (or was not reported)." if n == 1 else
                f"There was no overall deficit in FY{P}.")
    if f == "cumulative_core_deficit_3y":
        return ("Operating shortfalls accumulated over the last three years." if x < 0
                else "Operations produced a cumulative surplus over the last three years.")
    if f == "revenue_expense_growth_gap":
        return (f"Expenses grew faster than core revenue over the last year (a gap of about {abs(100 * x):.0f} "
                "growth-rate points, measured as a log-growth difference)." if x < 0
                else "Core revenue grew at least as fast as expenses over the last year.")
    if f in ("enroll_change_3y", "first_time_change_1y", "annual_enrollment_change_1y"):
        span = {"enroll_change_3y": "over three years", "first_time_change_1y": "over one year",
                "annual_enrollment_change_1y": "over one year"}[f]
        what = {"enroll_change_3y": "Fall enrollment", "first_time_change_1y": "The entering (first-time) class",
                "annual_enrollment_change_1y": "Twelve-month headcount"}[f]
        ch = 100 * math.expm1(x)
        return f"{what} {'fell' if ch < 0 else 'grew'} by about {abs(ch):.0f}% {span}." if abs(ch) >= 0.5 else \
            f"{what} was essentially unchanged {span}."
    if f == "enroll_decline_streak":
        return (f"Fall enrollment had declined for {int(x)} consecutive years." if x >= 2 else
                "Fall enrollment declined in the latest year, after no decline the year before." if x == 1
                else "Fall enrollment did not decline in the latest year.")
    if f == "unrestricted_na_to_expenses":
        return (f"Unrestricted net assets equalled {x:.2f} times a year's expenses. These include buildings and "
                "equipment, so they are not the same as cash.")
    if f == "endowment_to_expenses":
        return f"The endowment equalled {x:.2f} times a year's expenses; much of an endowment is usually restricted."
    if f == "liabilities_to_assets":
        return f"Liabilities were {100 * x:.0f}% of total assets."
    if f == "tuition_dependence":
        return f"About {100 * x:.0f}% of total revenue came from net tuition and fees."
    if f == "tuition_discount_rate":
        return f"Institutional aid offset about {100 * x:.0f}% of gross tuition."
    if f == "net_tuition_per_student":
        return f"Each fall student brought about ${x:,.0f} in net tuition and fees."
    if f == "log_endowment":
        return f"The endowment was about {money(math.expm1(x))}."
    if f == "log_enrollment":
        return f"Fall enrollment was about {math.expm1(x):,.0f} students."
    if f == "core_margin_volatility_3y":
        return f"The core margin varied by about {100 * x:.1f} percentage points (standard deviation) over three years."
    return f"{FEATURES[f]['label']} was {r.value}."


def _ord(n: int) -> str:
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# ---- executive content ------------------------------------------------------------------------------------------
def risk_sentence(ctx: ReportContext) -> str:
    fc = ctx.fc
    start, end = [long_date(s) for s in fc.forecast_window.split(" to ")]
    sb = share_below(fc.percentile, int(fc.cohort_size))
    verb = "estimated" if ctx.hist else "estimates"
    watch = ("This placed it on the dashboard's top-10% watch list for that year." if ctx.hist else
             "This places it on the dashboard's top-10% watch list.") if fc.top_decile else \
        ("It was not on the top-10% watch list." if ctx.hist else "It is not on the top-10% watch list.")
    return (f"Using FY{ctx.P} financial data, the latest available on {long_date(f'{ctx.O}-01-01')}, the model {verb} a "
            f"{pct_text(fc.display_risk2)} chance that {ctx.inst.institution_name} would close or be absorbed in a merger "
            f"between {start} and {end}. That estimate {'was' if ctx.hist else 'is'} higher than {sb:.1f}% of the "
            f"{int(fc.cohort_size)} private nonprofit colleges estimated for the same period. {watch}")


def drivers_sentence(ctx: ReportContext) -> str:
    r = ctx.rows[~ctx.rows.imputed]
    up = r[r.contribution >= NEUTRAL_LOGODDS].sort_values("contribution", ascending=False).head(3)
    dn = r[r.contribution <= -NEUTRAL_LOGODDS].sort_values("contribution").head(2)
    def names(d):
        n = [s if s[:2].isupper() else s[0].lower() + s[1:] for s in d.label]
        return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]
    parts = []
    if len(up):
        parts.append(f"the indicators that raised the estimate most were {names(up)}")
    if len(dn):
        parts.append(f"{'those' if parts else 'the indicators'} that lowered it most were {names(dn)}")
    return ("In the fitted model, " + "; ".join(parts) + ".") if parts else \
        "No single indicator moved the estimate noticeably."


def peers_sentence(ctx: ReportContext) -> str:
    d = ctx.rows[ctx.rows.directional & ~ctx.rows.imputed]
    n = len(d)
    if n == 0:
        return "None of the financial indicators were reported, so the college cannot be compared with similar colleges."
    weaker = int(d.relative_to_peers.str.startswith("financially weaker").sum())
    wq = int(d.weakest_quarter.sum())
    of = "the one reported indicator that has" if n == 1 else f"the {n} reported indicators that have"
    return (f"Compared with the median of similar colleges, its finances were weaker on {weaker} of {of} a clear "
            f"financially weaker direction, and in the weakest quarter on {wq}.")


def completeness_sentence(ctx: ReportContext) -> str:
    k = int(ctx.fc.n_features_observed)
    if k == 21:
        return f"All 21 indicators were reported for FY{ctx.P}."
    if k == 0:
        return (f"None of the 21 indicators were reported for FY{ctx.P}; the model used typical (training median) values "
                "for all of them, so the estimate carries almost no institution-specific information.")
    return (f"Only {k} of 21 indicators were reported for FY{ctx.P}; the model used typical (training median) values "
            "for the rest, so the estimate rests on less information than usual.")


def executive_assessment(ctx: ReportContext) -> list[str]:
    tail = ("This is a statistical screening estimate based on public data. It is not a finding that the college was "
            "in financial distress, and most colleges with similar estimates did not close.") if ctx.hist else \
        ("This is a statistical screening estimate based on public data. It is not a finding that the college is in "
         "financial distress or will close; the 2026–27 forecast has not been prospectively validated.")
    return [risk_sentence(ctx), " ".join([drivers_sentence(ctx), peers_sentence(ctx), completeness_sentence(ctx)]), tail]


def how_to_read(ctx: ReportContext) -> list[str]:
    fc, m = ctx.fc, ctx.metrics
    sb = share_below(fc.percentile, int(fc.cohort_size))
    out = [f"**Estimated probability.** {pct_text(fc.display_risk2)} is the model's estimate of the chance of closure or "
           f"merger-absorption within the two-year window, made from historical patterns. It is best read relative to "
           f"other colleges, not as an exact chance: across the research test years the model's average estimate was "
           f"close to the observed rate, but event rates drifted upward in recent years.",
           f"**Relative position.** “Higher than {sb:.1f}%” means that of every 100 colleges estimated for the same period, "
           f"about {round(sb):.0f} had a lower estimate. It compares colleges with one another; it is not a grade."]
    if m:
        out.append(f"**Watch list.** The top 10% of estimates each year form a screening watch list. In the research "
                   f"evaluation (forecasts for 2018–2025), {100 * m['precision_top10']:.0f}% of watch-list entries were "
                   f"followed by a closure or merger within two years, and {int(m['inst_caught_top10'])} of the "
                   f"{int(m['n_event_inst'])} colleges that closed or merged were on the list for a two-year window that "
                   f"included the event. Most colleges on the list did not close, and some that closed were not on it.")
    return out


def _tone(r) -> str:
    if r.imputed or not FEATURES[r.feature].get("weak"):
        return "Context"
    return "Weaker" if r.relative_to_peers.startswith("financially weaker") else \
        ("Stronger" if r.relative_to_peers.startswith("financially stronger") else "Typical")


def key_findings(ctx: ReportContext, max_n: int = 5) -> list[tuple[str, str]]:
    """3-5 (tone, sentence) findings. Rules: (1) operating results over the last five reported years, (2) fall
    enrollment change over the same span, (3) unrestricted net assets relative to expenses, then (4-5) the most
    extreme remaining reported indicators (furthest from the cohort middle, strongest or weakest quarter only).
    If fewer than three result, the next most extreme indicators and a completeness note are added."""
    f, rows, P = ctx.fin_used, ctx.rows.set_index("feature", drop=False), ctx.P
    out, used = [], set()
    fy = f[f.has_f2 & f.total_revenue.notna() & f.total_expenses.notna()].tail(5)
    if len(fy) >= 2:
        core = fy.total_revenue - fy.investment_return.fillna(0) - fy.total_expenses
        tot = fy.total_revenue - fy.total_expenses
        span = f"FY{int(fy.year.iloc[0])}–FY{int(fy.year.iloc[-1])}"
        nc, nt, n = int((core < 0).sum()), int((tot < 0).sum()), len(fy)
        tone = "Weaker" if nc * 2 > n else ("Stronger" if nc == 0 else "Mixed")
        out.append((tone, f"Operating results: excluding investment returns, expenses exceeded revenue in {nc} of the "
                          f"{n} reported years {span}; including investment returns, in {nt} of {n}."))
        used |= {"core_operating_margin", "operating_margin", "deficit_streak", "cumulative_core_deficit_3y"}
    fe = f[f.fall_enrollment.notna()]
    fe = fe[fe.year >= P - 5]
    if len(fe) >= 2:
        a, b = fe.iloc[0], fe.iloc[-1]
        ch = 100 * (b.fall_enrollment / a.fall_enrollment - 1)
        r = rows.loc["enroll_change_3y"]
        peer = "" if r.imputed else f" The three-year change was {position_phrase(r)}."
        out.append((_tone(r) if not r.imputed else ("Weaker" if ch < -5 else "Context"),
                    f"Enrollment: fall enrollment went from {a.fall_enrollment:,.0f} (fall {int(a.year)}) to "
                    f"{b.fall_enrollment:,.0f} (fall {int(b.year)}), a change of {signed(ch)}%.{peer}"))
        used |= {"enroll_change_3y", "log_enrollment", "enroll_decline_streak"}
    r = rows.loc["unrestricted_na_to_expenses"]
    if not r.imputed:
        e = rows.loc["endowment_to_expenses"]
        endow = "" if e.imputed else f" The endowment equalled {e.plain} (median {e.peer_plain})."
        out.append((_tone(r), f"Reserves: unrestricted net assets equalled {r.plain} a year's expenses (median of similar "
                              f"colleges {r.peer_plain}), {position_phrase(r)}.{endow} Neither figure is the same as "
                              "cash on hand."))
        used |= {"unrestricted_na_to_expenses", "endowment_to_expenses"}
    rest = rows[rows.directional & ~rows.imputed & ~rows.index.isin(list(used))].copy()
    rest["ext"] = (rest.strength_pct - 50).abs()
    rest = rest.sort_values("ext", ascending=False)
    for k, r in rest.iterrows():
        if len(out) >= max_n:
            break
        if r.ext < 25 and len(out) >= 3:
            break
        rr = _row(r, k)
        out.append((_tone(rr), f"{r.label}: {r.plain} (median {r.peer_plain}), {position_phrase(rr)}. {meaning(rr, P)}"))
    if len(out) < 3:
        out.append(("Context", "Data completeness: " + completeness_sentence(ctx)))
    return out[:max_n]


def _row(r: pd.Series, k: str):
    d = r.to_dict()
    d["feature"] = k
    return pd.Series(d)


def priority_questions(ctx: ReportContext) -> pd.DataFrame:
    """Investigation prompts (documented rule) as questions, prioritized: tier 1 = model raises the estimate AND weakest
    quarter; tier 2 = model raises the estimate; tier 3 = weakest quarter only. Within a tier: larger contribution first."""
    pr = investigation_prompts(ctx.rows)
    if pr.empty:
        return pr.assign(question=[], tier=[])
    r = ctx.rows.set_index("feature").loc[pr.feature]
    raises, wq = (r.contribution >= NEUTRAL_LOGODDS).to_numpy(), r.weakest_quarter.to_numpy()
    pr = pr.assign(tier=np.where(raises & wq, 1, np.where(raises, 2, 3)), contribution=r.contribution.to_numpy(),
                   question=[FEATURES[f]["question"] for f in pr.feature], plain=r.plain.to_numpy(),
                   peer_plain=r.peer_plain.to_numpy())
    return pr.sort_values(["tier", "contribution"], ascending=[True, False]).reset_index(drop=True)


def data_gap_notes(ctx: ReportContext) -> list[str]:
    return [f"{r.label} was not reported for FY{ctx.P}." for r in ctx.rows[ctx.rows.imputed].itertuples()]


def after_forecast(ctx: ReportContext) -> list[str]:
    """Facts that became known after the forecast date (historical reports only). Never used by the estimate."""
    if not ctx.hist:
        return []
    out = []
    oc = {1.0: "a closure or merger-absorption did occur within the forecast window",
          0.0: "no closure or merger-absorption occurred within the forecast window"}.get(ctx.fc.observed_y2)
    if oc:
        out.append(f"Observed outcome: {oc}.")
    i = ctx.inst
    if pd.notna(i.event_type):
        d = pd.Timestamp(i.event_date)
        end = pd.Timestamp(ctx.fc.forecast_window.split(" to ")[1])
        when = "within" if pd.Timestamp(ctx.fc.forecast_window.split(" to ")[0]) <= d <= end else \
            ("after" if d > end else "before")
        out.append(f"Verified {EVENT_WORDS.get(i.event_type, i.event_type)} effective {long_date(d)} ({when} this "
                   f"forecast window). Source: {i.event_source_url}")
    if len(ctx.fin_after):
        y = ctx.fin_after.year
        out.append(f"IPEDS data for FY{int(y.min())}–FY{int(y.max())} were published after the forecast date. They are "
                   "shown below for context only and were not used by the estimate, the charts or the findings above.")
    return out
