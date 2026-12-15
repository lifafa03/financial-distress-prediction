"""Static charts for the PDF reports (matplotlib, Agg backend, PNG bytes).

Every chart is drawn directly from stored institutional values; nothing is smoothed, interpolated or estimated.
Years that were not reported appear as gaps. Series colours follow the validated categorical order (blue, orange,
aqua) and every line is also labelled directly; adverse/favourable colours are used only for the model
contributions and the benchmarking dots (each with a text label as well).

All figures use a fixed geometry (no tight cropping), so text renders at the same size in every chart once the
image is placed at the full text width of the page (180 mm).
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
ADVERSE, FAVORABLE, NEUTRAL = "#C4320A", "#00875F", "#98A2B3"
INK, INK2, GRID = "#1F2A44", "#475569", "#E5E7EB"
MM = 1 / 25.4
WIDTH_MM = 180

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.titlesize": 8.2, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 7, "axes.labelcolor": INK2,
    "axes.labelsize": 7, "axes.edgecolor": "#CBD5E1", "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 6.8, "text.usetex": False})


def short(label: str) -> str:
    """Chart-only short label (the full label appears in the tables)."""
    return label.replace(" (total, incl. investment return)", " (total)")


def esc(s: str) -> str:
    """Escape '$' so matplotlib does not treat it as math markup."""
    return str(s).replace("$", r"\$")


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def _fig(h_mm, **kw):
    return plt.subplots(figsize=(WIDTH_MM * MM, h_mm * MM), **kw)


def _years_axis(ax, years):
    years = sorted(int(y) for y in years)
    step = 1 if len(years) <= 8 else 2
    ticks = years[::-1][::step][::-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(y) for y in ticks])
    ax.set_xlim(min(years) - 0.6, max(years) + 0.6)


def _direct_labels(ax, x_end, items, frac=0.07):
    """items: (last value, text). Labels to the right of the last point, nudged apart so they never overlap."""
    items = [(v, t) for v, t in items if pd.notna(v)]
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = frac * (hi - lo)
    items.sort()
    pos = [items[0][0]]
    for v, _ in items[1:]:
        pos.append(max(v, pos[-1] + gap))
    shift = max(0.0, pos[-1] - (hi - gap / 2))
    for (v, t), p in zip(items, pos):
        ax.text(x_end + 0.35, p - shift, esc(t), va="center", ha="left", fontsize=6.8, color=INK, fontweight="bold",
                clip_on=False)


def _no_data(ax, msg="Not reported for these years"):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def _last(s: pd.Series):
    s = s.dropna()
    return (s.index[-1], s.iloc[-1]) if len(s) else (None, np.nan)


def revenue_expenses(fin: pd.DataFrame) -> bytes:
    d = fin.set_index("year").sort_index()
    yrs = d.index
    fig, (a, b) = _fig(66, ncols=2, gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.31, top=0.88, wspace=0.42)
    rev, core, exp_ = d.total_revenue / 1e6, (d.total_revenue - d.investment_return) / 1e6, d.total_expenses / 1e6
    if rev.notna().any() or exp_.notna().any():
        a.plot(yrs, rev, color=BLUE, lw=2, marker="o", ms=3, label="Total revenue (incl. investment return)")
        a.plot(yrs, core, color=AQUA, lw=1.8, ls=(0, (4, 2)), marker="o", ms=3, label="Revenue excluding investment return")
        a.plot(yrs, exp_, color=ORANGE, lw=2, marker="s", ms=3, label="Total expenses")
        a.set_ylabel("USD millions (nominal)")
        _years_axis(a, yrs)
        a.set_xlim(right=max(yrs) + 2.6)
        _direct_labels(a, max(yrs), [(_last(rev)[1], "Revenue"), (_last(core)[1], "Excl. inv."),
                                     (_last(exp_)[1], "Expenses")])
        a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=1)
    else:
        _no_data(a)
    a.set_title("Revenue and expenses")
    om, cm = d.operating_margin * 100, d.core_operating_margin * 100
    if om.notna().any() or cm.notna().any():
        w = 0.38
        b.bar(yrs - w / 2, om, w, color=BLUE, label="Total margin (incl. investment return)")
        b.bar(yrs + w / 2, cm, w, color=AQUA, label="Core margin (excl. investment return)")
        b.axhline(0, color=INK2, lw=0.8)
        b.set_ylabel("surplus (+) / deficit (−), %")
        _years_axis(b, yrs)
        b.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=1)
    else:
        _no_data(b)
    b.set_title("Operating margin (% of revenue)")
    return _png(fig)


def enrollment(fin: pd.DataFrame) -> bytes:
    d = fin.set_index("year").sort_index()
    yrs = d.index
    fig, a = _fig(58)
    fig.subplots_adjust(left=0.075, right=0.70, bottom=0.14, top=0.86)
    series = [(d.fall_enrollment, BLUE, "o", "-", "Fall enrollment", "Fall total"),
              (d.annual_enrollment, AQUA, "D", (0, (4, 2)), "12-month enrollment", "12-month"),
              (d.fall_first_time, ORANGE, "s", "-", "First-time students", "First-time")]
    if any(s.notna().any() for s, *_ in series):
        for s, c, m, ls, lab, _ in series:
            if s.notna().any():
                a.plot(yrs, s, color=c, lw=2 if ls == "-" else 1.8, ls=ls, marker=m, ms=3, label=lab)
        a.set_ylabel("Students")
        a.set_ylim(bottom=0)
        a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        _years_axis(a, yrs)
        a.set_xlim(right=max(yrs) + 1.8)
        _direct_labels(a, max(yrs), [(_last(s)[1], short) for s, *_, short in series])
        a.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0))
    else:
        _no_data(a)
    a.set_title("Enrollment history (fall term and 12-month headcount)")
    return _png(fig)


def reserves(fin: pd.DataFrame) -> bytes:
    d = fin.set_index("year").sort_index()
    yrs = d.index
    fig, (a, b) = _fig(60, ncols=2)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.29, top=0.87, wspace=0.34)
    una, end = d.unrestricted_net_assets / 1e6, d.endowment_eoy / 1e6
    if una.notna().any() or end.notna().any():
        a.plot(yrs, una, color=BLUE, lw=2, marker="o", ms=3, label="Unrestricted net assets")
        a.plot(yrs, end, color=ORANGE, lw=2, marker="s", ms=3, label="Endowment (end of year)")
        a.axhline(0, color=INK2, lw=0.8)
        a.set_ylabel("USD millions (nominal)")
        _years_axis(a, yrs)
        a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12))
    else:
        _no_data(a)
    a.set_title("Unrestricted net assets and endowment")
    r1, r2 = d.unrestricted_na_to_expenses, d.endowment_to_expenses
    if r1.notna().any() or r2.notna().any():
        b.plot(yrs, r1, color=BLUE, lw=2, marker="o", ms=3, label="Unrestricted net assets ÷ annual expenses")
        b.plot(yrs, r2, color=ORANGE, lw=2, marker="s", ms=3, label="Endowment ÷ annual expenses")
        b.axhline(0, color=INK2, lw=0.8)
        b.set_ylabel("Multiple of annual expenses")
        _years_axis(b, yrs)
        b.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12))
    else:
        _no_data(b)
    b.set_title("Relative to one year of expenses")
    return _png(fig)


def benchmark(rows: pd.DataFrame) -> bytes:
    """Financial-strength position among similar colleges for each indicator with a weaker direction
    (0 = financially weakest, 100 = strongest; mid-rank within the same-forecast-year cohort)."""
    d = rows[rows.directional].iloc[::-1]
    n = len(d)
    h = 19 + 4.7 * n
    fig, a = _fig(h)
    fig.subplots_adjust(left=0.30, right=0.66, bottom=13 / h, top=1 - 7 / h)
    y = np.arange(n)
    a.axvspan(25, 75, color="#F1F5F9", zorder=0)
    a.axvline(50, color=NEUTRAL, lw=1, zorder=1)
    for yi, r in zip(y, d.itertuples()):
        a.plot([0, 100], [yi, yi], color=GRID, lw=0.8, zorder=1)
        if r.imputed or pd.isna(r.strength_pct):
            a.text(50, yi, "not reported", ha="center", va="center", fontsize=6.6, color=INK2, style="italic",
                   bbox=dict(fc="white", ec="none", pad=0.6), zorder=3)
            continue
        c = ADVERSE if r.strength_pct < 50 else (FAVORABLE if r.strength_pct > 50 else NEUTRAL)
        a.scatter([r.strength_pct], [yi], s=40, color=c, edgecolor="white", linewidth=1.2, zorder=4)
        a.text(103, yi, esc(f"{r.plain}   (median {r.peer_plain})"), va="center", fontsize=6.4, color=INK2,
               clip_on=False)
    a.set_yticks(y)
    a.set_yticklabels([short(s) for s in d.label], fontsize=6.8)
    a.set_xlim(-2, 102)
    a.set_ylim(-0.7, n - 0.3)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xticklabels(["0\nweakest", "25", "50\nmedian", "75", "100\nstrongest"])
    a.grid(False)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.text(103, n - 0.3, "This college   (median of similar colleges)", va="bottom", fontsize=6.4, color=INK,
           fontweight="bold", clip_on=False)
    return _png(fig)


def contributions(rows: pd.DataFrame, k: int = 10) -> bytes:
    d = rows[~rows.imputed].copy()
    d = d.reindex(d.contribution.abs().sort_values(ascending=False).index).head(k).iloc[::-1]
    n = max(len(d), 1)
    h = 21 + 5.0 * n
    fig, a = _fig(h)
    fig.subplots_adjust(left=0.31, right=0.96, bottom=13 / h, top=1 - 11 / h)
    if d.empty:
        _no_data(a, "No reported indicators")
        return _png(fig)
    col = [ADVERSE if c >= 0.05 else (FAVORABLE if c <= -0.05 else NEUTRAL) for c in d.contribution]
    y = np.arange(len(d))
    a.barh(y, d.contribution, color=col, height=0.62, edgecolor="white", linewidth=1)
    a.axvline(0, color=INK2, lw=0.9)
    a.set_yticks(y)
    a.set_yticklabels([short(s) for s in d.label], fontsize=6.8)
    a.tick_params(axis="y", length=0)
    a.grid(axis="y", visible=False)
    lim = max(0.3, d.contribution.abs().max() * 1.25)
    a.set_xlim(-lim, lim)
    for yi, c in zip(y, d.contribution):
        a.annotate(f"{c:+.2f}".replace("-", "−"), (c, yi), xytext=(3 if c >= 0 else -3, 0), textcoords="offset points",
                   ha="left" if c >= 0 else "right", va="center", fontsize=6.6, color=INK)
    a.set_xlabel("Contribution to the annual log-odds, relative to the training average")
    a.text(1.0, 1.01, "raises the estimate →", transform=a.transAxes, ha="right", va="bottom", fontsize=6.8, color=ADVERSE)
    a.text(0.0, 1.01, "← lowers the estimate", transform=a.transAxes, ha="left", va="bottom", fontsize=6.8,
           color=FAVORABLE)
    a.set_title("Largest model contributions (10 indicators)", pad=13)
    return _png(fig)
