"""Presentation metadata for the 21 frozen E4 predictors (definitions follow
src/features/build_features.py DEFINITIONS; only labels, units and display formats are added here)."""
from __future__ import annotations

import math

import pandas as pd


def _pct(x):
    return "—" if pd.isna(x) else f"{100 * x:.1f}%"


def _pp(x):
    return "—" if pd.isna(x) else f"{100 * x:.1f} pp"


def _mult(x):
    return "—" if pd.isna(x) else f"{x:.2f}×"


def _years(x):
    return "—" if pd.isna(x) else f"{x:.0f} yr"


def _usd_k(x):
    return "—" if pd.isna(x) else f"${x / 1000:,.1f}k"


def _log_endow(x):
    return "—" if pd.isna(x) else f"${math.expm1(x) / 1e6:,.1f}M (ln {x:.2f})"


def _log_enroll(x):
    return "—" if pd.isna(x) else f"{math.expm1(x):,.0f} students (ln {x:.2f})"


def _logchg(x):
    return "—" if pd.isna(x) else f"{x:+.3f} log change (≈ {100 * math.expm1(x):+.1f}%)"


def _loggap(x):
    return "—" if pd.isna(x) else f"{x:+.3f} log-growth difference"


FEATURES = {
    # baseline (prior study)
    "operating_margin": dict(label="Operating margin (total, incl. investment return)", group="Baseline", unit="% of total revenue", fmt=_pct,
                             note="Total revenue includes investment return, so this is a total margin rather than a pure operating margin."),
    "tuition_dependence": dict(label="Tuition dependence", group="Baseline", unit="net tuition as % of total revenue", fmt=_pct),
    "log_endowment": dict(label="Endowment (log)", group="Baseline", unit="end-of-year endowment, $ millions (model uses ln(1+$))", fmt=_log_endow),
    "stem_share": dict(label="STEM program share", group="Baseline", unit="% of first-major completions", fmt=_pct),
    "business_share": dict(label="Business program share", group="Baseline", unit="% of first-major completions", fmt=_pct),
    "health_share": dict(label="Health program share", group="Baseline", unit="% of first-major completions", fmt=_pct),
    "log_enrollment": dict(label="Fall enrollment (log)", group="Baseline", unit="students (model uses ln(1+n))", fmt=_log_enroll),
    "enroll_decline_streak": dict(label="Enrollment decline streak", group="Baseline", unit="consecutive years of fall decline", fmt=_years),
    "deficit_streak": dict(label="Deficit streak", group="Baseline", unit="consecutive years of total deficit", fmt=_years),
    "net_tuition_per_student": dict(label="Net tuition per student", group="Baseline", unit="USD per fall student", fmt=_usd_k),
    # enhanced (this study)
    "core_operating_margin": dict(label="Core operating margin", group="Enhanced: profitability", unit="% of core revenue", fmt=_pct,
                                  note="Core margin excludes investment return; it is an investment-return-excluded profitability proxy."),
    "core_margin_volatility_3y": dict(label="Core margin volatility (3-yr)", group="Enhanced: profitability", unit="std. dev. of core margin, percentage points", fmt=_pp),
    "cumulative_core_deficit_3y": dict(label="Cumulative core result (3-yr)", group="Enhanced: profitability", unit="sum of core surplus(+)/deficit(−), % of current expenses", fmt=_pct),
    "liabilities_to_assets": dict(label="Liabilities to assets", group="Enhanced: leverage", unit="total liabilities as % of total assets", fmt=_pct),
    "unrestricted_na_to_expenses": dict(label="Unrestricted net assets to expenses", group="Enhanced: reserves", unit="multiple of annual expenses", fmt=_mult,
                                        note="Unrestricted net assets include net plant; this is a balance-sheet resource proxy, not cash or immediately available liquidity."),
    "endowment_to_expenses": dict(label="Endowment to expenses", group="Enhanced: reserves", unit="multiple of annual expenses", fmt=_mult),
    "revenue_expense_growth_gap": dict(label="Revenue–expense growth gap", group="Enhanced: growth", unit="log growth of core revenue minus log growth of expenses", fmt=_loggap),
    "tuition_discount_rate": dict(label="Tuition discount rate", group="Enhanced: revenue", unit="institutional allowances as % of gross tuition", fmt=_pct),
    "enroll_change_3y": dict(label="Fall enrollment change (3-yr)", group="Enhanced: demand", unit="log change (not a percentage)", fmt=_logchg),
    "first_time_change_1y": dict(label="First-time student change (1-yr)", group="Enhanced: demand", unit="log change (not a percentage)", fmt=_logchg),
    "annual_enrollment_change_1y": dict(label="12-month enrollment change (1-yr)", group="Enhanced: demand", unit="log change (not a percentage)", fmt=_logchg),
}
ORDER = list(FEATURES)
AXIS_FORMAT = {_pct: ".0%", _pp: ".0%", _mult: ".1f", _years: ".0f", _usd_k: "$,.0f", _log_endow: ".1f",
               _log_enroll: ".1f", _logchg: ".2f", _loggap: ".2f"}


def axis_format(feature: str) -> str:
    return AXIS_FORMAT[FEATURES[feature]["fmt"]]


# ---- plain-language guide (presentation only; deterministic) ---------------------------------------------
# weak: the direction that is generally financially weaker ("low" / "high"), or None where there is no such
# direction (program mix). prompt: an area for further investigation, never a recommendation.
GUIDE = {
    "operating_margin": dict(weak="low",
        what="The surplus or deficit left after all expenses, as a share of total revenue. Total revenue here includes investment gains and losses.",
        why="Repeated deficits draw down reserves and limit an institution's ability to absorb shocks.",
        limits="Investment returns can swing this margin sharply from year to year; compare it with the core operating margin.",
        prompt="Review the sources of recent operating results, including the role of investment returns, and whether deficits are one-off or recurring."),
    "tuition_dependence": dict(weak="high",
        what="The share of total revenue that comes from net tuition and fees.",
        why="Heavy reliance on tuition makes revenue sensitive to enrollment and pricing pressure.",
        limits="A low share in one year can reflect unusually large gifts or investment gains rather than diversified revenue.",
        prompt="Examine how diversified revenue is and how sensitive it is to changes in enrollment."),
    "log_endowment": dict(weak="low",
        what="The size of the endowment at fiscal year end (shown in dollars; the model uses its logarithm).",
        why="An endowment can provide recurring income and a financial buffer.",
        limits="Much of an endowment may be donor-restricted; size alone does not account for the institution's scale.",
        prompt="Review endowment size and restrictions relative to operating needs."),
    "stem_share": dict(weak=None,
        what="The share of first-major completions in STEM fields.",
        why="Program mix relates to student demand and to cost structure.",
        limits="Program mix is not a measure of quality or financial health; its model contribution is an association only.",
        prompt=""),
    "business_share": dict(weak=None,
        what="The share of first-major completions in business programs.",
        why="Program mix relates to student demand and to cost structure.",
        limits="Program mix is not a measure of quality or financial health; its model contribution is an association only.",
        prompt=""),
    "health_share": dict(weak=None,
        what="The share of first-major completions in health programs.",
        why="Program mix relates to student demand and to cost structure.",
        limits="Program mix is not a measure of quality or financial health; its model contribution is an association only.",
        prompt=""),
    "log_enrollment": dict(weak="low",
        what="Fall headcount enrollment (shown as students; the model uses its logarithm).",
        why="Smaller institutions spread fixed costs over fewer students.",
        limits="Small size is not in itself a sign of distress; many small colleges are financially stable.",
        prompt="Consider how enrollment scale relates to the institution's fixed costs."),
    "enroll_decline_streak": dict(weak="high",
        what="The number of consecutive years in which fall enrollment fell.",
        why="Sustained enrollment decline reduces tuition revenue and can signal weakening demand.",
        limits="A missing year resets the count; small declines count the same as large ones.",
        prompt="Investigate recruitment, retention and market position."),
    "deficit_streak": dict(weak="high",
        what="The number of consecutive years with a total deficit (expenses above total revenue).",
        why="Recurring deficits suggest a structural rather than temporary imbalance.",
        limits="Based on total revenue including investment returns; a missing year resets the count.",
        prompt="Investigate whether deficits are structural (recurring) and what plans exist to address them."),
    "net_tuition_per_student": dict(weak="low",
        what="Net tuition and fee revenue per fall student, in dollars.",
        why="Indicates pricing power and the revenue each student brings after discounts.",
        limits="Varies with mission, program mix and the share of part-time or graduate students.",
        prompt="Review pricing, discounting and net revenue per student."),
    "core_operating_margin": dict(weak="low",
        what="The operating surplus or deficit excluding investment returns, as a share of core revenue: an investment-return-excluded profitability proxy.",
        why="Shows whether day-to-day operations cover their costs without relying on market gains.",
        limits="Gifts and one-time items are still included; a single year can be unusual.",
        prompt="Review recurring operating results excluding investment returns."),
    "core_margin_volatility_3y": dict(weak="high",
        what="How much the core operating margin varied over the last three years (standard deviation, percentage points).",
        why="Unstable results make planning harder and can reflect one-time shocks or structural change.",
        limits="Needs three consecutive years of data; a single unusual year can dominate it.",
        prompt="Examine the stability of operating results over recent years."),
    "cumulative_core_deficit_3y": dict(weak="low",
        what="The sum of the last three years' core surpluses (positive) or deficits (negative), relative to current annual expenses.",
        why="Captures whether operating shortfalls have accumulated over several years.",
        limits="Needs three consecutive years of data; scaled by the current year's expenses.",
        prompt="Investigate the accumulated operating shortfall and how it has been funded."),
    "liabilities_to_assets": dict(weak="high",
        what="Total liabilities as a share of total assets.",
        why="Higher leverage leaves less cushion and can bring debt-service and covenant pressure.",
        limits="Does not distinguish long-term debt from other liabilities or show debt terms.",
        prompt="Review debt levels, other obligations and any covenant exposure."),
    "unrestricted_na_to_expenses": dict(weak="low",
        what="Unrestricted net assets relative to one year of expenses.",
        why="A broad indicator of the resources not restricted by donors, relative to the size of operations.",
        limits="Unrestricted net assets include net buildings and equipment; this is not cash or immediately available liquidity.",
        prompt="Investigate financial flexibility: the liquidity and unrestricted resources available relative to annual spending."),
    "endowment_to_expenses": dict(weak="low",
        what="Endowment relative to one year of expenses.",
        why="Indicates how large the long-term reserve is compared with annual spending.",
        limits="Endowment funds are often restricted and cannot all be spent on operations.",
        prompt="Review reserves and their restrictions relative to annual expenses."),
    "revenue_expense_growth_gap": dict(weak="low",
        what="Growth in core revenue minus growth in expenses over the last year (log-growth difference).",
        why="When expenses grow faster than revenue, margins come under pressure.",
        limits="One year only; a single large expense or revenue item can dominate it.",
        prompt="Examine whether expense growth is outpacing revenue growth."),
    "tuition_discount_rate": dict(weak="high",
        what="Institutional grant aid applied to tuition as a share of gross tuition.",
        why="High discounting reduces the net revenue each student brings.",
        limits="Discounting is also a deliberate enrollment and access strategy; a high rate is not itself a sign of distress.",
        prompt="Review tuition discounting and its effect on net revenue."),
    "enroll_change_3y": dict(weak="low",
        what="Change in fall enrollment over three years (log change; about the percentage change shown alongside).",
        why="Medium-term enrollment trends drive future tuition revenue.",
        limits="Missing if any required year is absent; a log change is not exactly a percentage change.",
        prompt="Investigate recruitment and retention trends over recent years."),
    "first_time_change_1y": dict(weak="low",
        what="One-year change in first-time students (log change).",
        why="Incoming classes are an early signal of future enrollment.",
        limits="Small entering classes can produce large swings.",
        prompt="Review new-student recruitment trends."),
    "annual_enrollment_change_1y": dict(weak="low",
        what="One-year change in 12-month (July–June) headcount (log change).",
        why="Captures enrollment across the whole year, including students not present in the fall.",
        limits="Measured differently from fall enrollment; the two can move apart.",
        prompt="Review total headcount trends across the academic year."),
}
for _k, _g in GUIDE.items():
    FEATURES[_k].update(_g)

# Priority questions (report wording of the prompts above): open questions for further investigation, never
# recommendations. Only indicators with a financially weaker direction have one.
QUESTIONS = {
    "operating_margin": "Are recent overall deficits one-off or recurring, and how much do investment gains or losses drive them?",
    "tuition_dependence": "How diversified is revenue, and how sensitive is it to changes in enrollment or pricing?",
    "log_endowment": "How large is the endowment relative to operating needs, and how much of it is donor-restricted?",
    "log_enrollment": "How does the institution's enrollment scale relate to its fixed costs?",
    "enroll_decline_streak": "What is driving the run of enrollment declines: recruitment, retention or market position?",
    "deficit_streak": "Are the consecutive deficits structural, and what plans exist to address them?",
    "net_tuition_per_student": "How have pricing and discounting affected the net revenue each student brings?",
    "core_operating_margin": "Do day-to-day operations cover their costs without relying on investment returns?",
    "core_margin_volatility_3y": "What explains the instability of operating results over the last three years?",
    "cumulative_core_deficit_3y": "How have accumulated operating shortfalls over the last three years been funded?",
    "liabilities_to_assets": "What are the institution's debt levels, other obligations and covenant exposure?",
    "unrestricted_na_to_expenses": "How much liquid, unrestricted money is actually available relative to annual spending?",
    "endowment_to_expenses": "How large are reserves relative to annual spending, and what restrictions apply to them?",
    "revenue_expense_growth_gap": "Why are expenses growing faster than core revenue, and is the gap persistent?",
    "tuition_discount_rate": "How has tuition discounting changed, and what is its effect on net tuition revenue?",
    "enroll_change_3y": "What lies behind the three-year enrollment trend: new students, retention or program changes?",
    "first_time_change_1y": "What explains the change in the entering class, and is it expected to continue?",
    "annual_enrollment_change_1y": "What explains the change in total headcount across the academic year?",
}
for _k, _q in QUESTIONS.items():
    FEATURES[_k]["question"] = _q
for _k in FEATURES:
    FEATURES[_k].setdefault("question", "")
