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
