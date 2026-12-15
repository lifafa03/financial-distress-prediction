"""Plotly figures. Thin marks, recessive grid, one y-axis per chart, direct labels where useful."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from components.ui import ADVERSE, FAVORABLE, NAVY, NEUTRAL, SLATE
from services.explainability import NEUTRAL_LOGODDS
from services.feature_meta import FEATURES

BASE = dict(template="simple_white", font=dict(family="Inter, Helvetica, Arial, sans-serif", size=12, color="#1E293B"),
            margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(bgcolor="white"))
GRID = dict(showgrid=True, gridcolor="#EEF2F6", zeroline=False)


def contribution_chart(c: pd.DataFrame, title: str) -> go.Figure:
    c = c.copy()
    c["label"] = c.feature.map(lambda f: FEATURES[f]["label"])
    c = c.reindex(c.contribution.abs().sort_values().index)
    col = np.where(c.contribution.abs() < NEUTRAL_LOGODDS, NEUTRAL, np.where(c.contribution > 0, ADVERSE, FAVORABLE))
    mark = np.where(c.contribution.abs() < NEUTRAL_LOGODDS, "·", np.where(c.contribution > 0, "▲", "▼"))
    flags = np.where(c.imputed, " (imputed)", "") + np.where(c.winsorized, " (capped)", "")
    vals = [FEATURES[f]["fmt"](v) for f, v in zip(c.feature, c.raw_value)]
    fig = go.Figure(go.Bar(
        x=c.contribution, y=c.label + flags, orientation="h", marker=dict(color=col, line=dict(width=0)),
        text=[f"{m} {v:+.2f}" for m, v in zip(mark, c.contribution)], textposition="outside", cliponaxis=False,
        customdata=np.column_stack([vals, c.z.round(2)]),
        hovertemplate="<b>%{y}</b><br>value: %{customdata[0]}<br>z: %{customdata[1]}<br>contribution: %{x:+.3f} log-odds<extra></extra>"))
    lim = max(0.25, float(c.contribution.abs().max()) * 1.25)
    fig.add_vline(x=0, line=dict(color=SLATE, width=1))
    fig.update_layout(**BASE, title=dict(text=title, font=dict(size=14, color=NAVY)), height=max(320, 26 * len(c) + 80),
                      bargap=0.25, showlegend=False)
    fig.update_xaxes(title="Contribution to annual event log-odds (β·z); ▲ raises, ▼ lowers estimated risk",
                     range=[-lim, lim], **GRID)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11))
    return fig


def trajectory_chart(f: pd.DataFrame, med: pd.DataFrame, cut: pd.DataFrame, event_date=None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=med.origin_year, y=med.median_risk, mode="lines", name="Cohort median",
                             line=dict(color=NEUTRAL, width=2, dash="dot"), hovertemplate="%{x}: %{y:.2%}<extra>cohort median</extra>"))
    fig.add_trace(go.Scatter(x=cut.origin_year, y=cut.cutoff, mode="lines", name="Top-decile threshold",
                             line=dict(color=SLATE, width=1.5, dash="dash"), hovertemplate="%{x}: %{y:.2%}<extra>top-decile threshold</extra>"))
    h = f[f["mode"] == "historical"]
    fig.add_trace(go.Scatter(x=h.origin_year, y=h.display_risk2, mode="lines+markers", name="Historical out-of-time estimate",
                             line=dict(color=NAVY, width=2), marker=dict(size=8),
                             hovertemplate="origin %{x}: %{y:.2%}<extra>historical</extra>"))
    l = f[f["mode"] == "latest"]
    if len(l):
        fig.add_trace(go.Scatter(x=l.origin_year, y=l.display_risk2, mode="markers", name="Application forecast (origin 2026)",
                                 marker=dict(size=11, symbol="diamond", color="white", line=dict(color=NAVY, width=2)),
                                 hovertemplate="origin %{x}: %{y:.2%}<extra>application forecast</extra>"))
    if event_date is not None and pd.notna(event_date):
        ed = pd.Timestamp(event_date)
        x = ed.year + (ed.day_of_year - 1) / 365.25
        fig.add_vline(x=x, line=dict(color=ADVERSE, width=1.5))
        fig.add_annotation(x=x, y=1.0, yref="paper", text=f"verified event {ed.date()}", showarrow=False,
                           xanchor="left", yanchor="bottom", xshift=4, font=dict(size=11, color=ADVERSE))
    fig.update_layout(**{**BASE, "margin": dict(l=10, r=10, t=50, b=10)}, height=380,
                      title=dict(text="Two-year event probability by forecast origin", font=dict(size=14, color=NAVY)),
                      legend=dict(orientation="h", y=-0.28, x=0))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="Cumulative two-year probability", **GRID)
    fig.update_xaxes(dtick=1, title="Forecast origin (1 January)", **GRID)
    return fig


def gap_series(df: pd.DataFrame, years=range(2012, 2025)) -> pd.DataFrame:
    """Reindex to every fiscal year so missing observations appear as gaps, never interpolated."""
    return df.set_index("year").reindex(list(years)).rename_axis("year").reset_index()


def lines(df: pd.DataFrame, cols: dict, title: str, yfmt: str, ytitle: str, scale: float = 1.0, height=290) -> go.Figure:
    d = gap_series(df)
    fig = go.Figure()
    palette = [NAVY, "#3B82B0", "#B07A1E"]
    for (c, name), color in zip(cols.items(), palette):
        fig.add_trace(go.Scatter(x=d.year, y=d[c] * scale, name=name, mode="lines+markers", connectgaps=False,
                                 line=dict(color=color, width=2), marker=dict(size=6)))
    fig.update_layout(**BASE, height=height, title=dict(text=title, font=dict(size=13, color=NAVY)),
                      legend=dict(orientation="h", y=-0.32, x=0), showlegend=len(cols) > 1)
    fig.update_yaxes(tickformat=yfmt, title=ytitle, **GRID)
    fig.update_xaxes(dtick=2, title="Fiscal / fall year", **GRID)
    return fig


def histogram(values: pd.Series, title: str, xfmt: str, marker=None, marker_label="", cutoff=None, xtitle="") -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=40, marker=dict(color="#94A3B8", line=dict(color="white", width=1)),
                                 hovertemplate="%{x}<br>%{y} institutions<extra></extra>"))
    if cutoff is not None:
        fig.add_vline(x=cutoff, line=dict(color=SLATE, dash="dash", width=1.5))
        fig.add_annotation(x=cutoff, y=1, yref="paper", text="top-decile threshold", showarrow=False, xanchor="left",
                           yanchor="top", font=dict(size=11, color=SLATE))
    if marker is not None and pd.notna(marker):
        fig.add_vline(x=marker, line=dict(color=NAVY, width=2))
        fig.add_annotation(x=marker, y=0.85, yref="paper", text=marker_label, showarrow=False, xanchor="left",
                           font=dict(size=11, color=NAVY))
    fig.update_layout(**BASE, height=300, title=dict(text=title, font=dict(size=13, color=NAVY)), bargap=0.04)
    fig.update_xaxes(tickformat=xfmt, title=xtitle, **GRID)
    fig.update_yaxes(title="Institutions", **GRID)
    return fig
