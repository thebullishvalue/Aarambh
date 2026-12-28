"""Valuation figures, drawn in the family's chart grammar (ui.theme).

Conventions shared with the family's engine stacks:
  * the instrument (the actual ratio) is the accent line; fair value, its
    estimate, is Aarambh's violet;
  * colour carries a claim: green is cheap, the BUY side; red is expensive,
    the SELL side; anything that makes neither claim is slate;
  * hairlines sit exactly on the row boundaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from aarambh.analysis import lookback_state
from aarambh.engine import CONVICTION_WEAK, FORWARD_HORIZONS, Z_EXTREME, Z_THRESHOLD
from ui import format as fmt
from ui.theme import _zero_unsigned, chart_color, chart_layout, chart_rgba, grid_rgba, style_axes

ROWS = [0.50, 0.22, 0.28]


def _hairlines(fig: go.Figure, heights: list[float]) -> None:
    cum = 1.0
    for h in heights[:-1]:
        cum -= h
        fig.add_shape(type="line", xref="paper", yref="paper", x0=0, y0=cum, x1=1, y1=cum,
                      line=dict(color=grid_rgba(0.07), width=1))


def _hover(values, spec: str = ".2f") -> dict:
    """A hover in the family's own form ("Name: value", the value finished in Python)."""
    cd = [[_zero_unsigned(f"{float(v):{spec}}".replace("-", "−")) if pd.notna(v) else "—"] for v in values]
    return dict(customdata=cd, hovertemplate="%{fullData.name}: %{customdata[0]}<extra></extra>")


def fair_value_stack(view: pd.DataFrame, name: str, starts: dict[str, pd.Index]) -> go.Figure:
    """Actual against fair value · the gap · conviction. ``starts`` holds the first session of each signal."""
    x = view.index
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=ROWS)

    # Row 1 — the instrument, with the value its predictors imply.
    fig.add_trace(go.Scattergl(x=x, y=view["FairValue"], mode="lines", name="Fair value",
                               line=dict(color=chart_color("violet"), width=1.3), **_hover(view["FairValue"])),
                  row=1, col=1)
    fig.add_trace(go.Scattergl(x=x, y=view["Actual"], mode="lines", name=name,
                               line=dict(color=chart_color("accent"), width=1.8), **_hover(view["Actual"])),
                  row=1, col=1)
    for side, symbol, tone in (("BUY", "triangle-up", "emerald"), ("SELL", "triangle-down", "rose")):
        hit = view.loc[view.index.isin(starts.get(side, []))]
        if len(hit):
            fig.add_trace(go.Scatter(x=hit.index, y=hit["Actual"], mode="markers", name=f"{side} began",
                                     marker=dict(symbol=symbol, size=9, color=chart_color(tone)),
                                     **_hover(hit["Actual"])), row=1, col=1)

    # Row 2 — the gap, coloured by the side of fair value it falls on.
    gap = view["Residual"]
    fig.add_trace(go.Bar(x=x, y=gap, name="Gap", showlegend=False, **_hover(gap, "+.2f"),
                         marker_color=[chart_rgba("emerald", 0.75) if v < 0 else chart_rgba("rose", 0.75)
                                       for v in gap.fillna(0)]), row=2, col=1)

    # Row 3 — conviction against the two signal lines.
    score = view["ConvictionBounded"]
    fig.add_trace(go.Scattergl(x=x, y=score, mode="lines", name="Conviction", showlegend=False,
                               line=dict(color=chart_color("accent"), width=1.6), **_hover(score, "+.0f")),
                  row=3, col=1)

    # Zone bands and lines — after the traces (Plotly skips subplots that are still empty).
    reach = max(45.0, float(np.nanmax(np.abs(score.to_numpy()))) * 1.1)
    for lo, hi, line, tone in ((-reach, -CONVICTION_WEAK, -CONVICTION_WEAK, "emerald"),
                               (CONVICTION_WEAK, reach, CONVICTION_WEAK, "rose")):
        fig.add_hrect(y0=lo, y1=hi, fillcolor=chart_rgba(tone, 0.08), line_width=0, layer="below", row=3, col=1)
        fig.add_hline(y=line, line_color=chart_rgba(tone, 0.55), line_width=1, row=3, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=2, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=3, col=1)

    fig.update_layout(**chart_layout(height=700, show_legend=True), bargap=0.15)
    style_axes(fig, y_title=name, row=1, col=1)
    style_axes(fig, y_title="Gap", row=2, col=1)
    style_axes(fig, y_title="Conviction", y_range=[-reach, reach], row=3, col=1)
    ticks = [t for t in (-80, -60, -40, -20, 0, 20, 40, 60, 80) if abs(t) < reach]
    fig.update_yaxes(tickvals=ticks, ticktext=[f"{t}".replace("-", "−") for t in ticks], row=3, col=1)
    _hairlines(fig, ROWS)
    return fig


def lookback_heatmap(frame: pd.DataFrame, weekly: bool, last: pd.Timestamp | None = None) -> go.Figure:
    """Each lookback's z-score over time: green where it found the gap cheap, red where expensive. A week stands at
    its Friday; ``last``, the newest session, keeps the open week from naming a day that has not come."""
    ends = [fmt.when(min(d, last) if last is not None else d) for d in frame.index] if weekly else list(frame.index)
    edge = Z_EXTREME + 1.0
    pos = lambda z: (z + edge) / (2 * edge)  # noqa: E731
    scale = [[0, chart_color("emerald")], [pos(-Z_THRESHOLD) - 0.001, chart_rgba("emerald", 0.35)],
             [pos(-Z_THRESHOLD), chart_rgba("slate", 0.10)], [pos(Z_THRESHOLD), chart_rgba("slate", 0.10)],
             [pos(Z_THRESHOLD) + 0.001, chart_rgba("rose", 0.35)], [1, chart_color("rose")]]
    fig = go.Figure(go.Heatmap(
        z=frame.T.to_numpy(), x=frame.index, y=list(frame.columns), zmin=-edge, zmax=edge, colorscale=scale,
        colorbar=dict(title=dict(text="σ", font=dict(size=12)), tickvals=[-Z_EXTREME, -Z_THRESHOLD, 0, Z_THRESHOLD, Z_EXTREME],
                      ticktext=["−2", "−1", "0", "+1", "+2"],
                      tickfont=dict(size=12, family="JetBrains Mono, monospace"), thickness=10),
        customdata=[ends] * len(frame.columns),
        text=[[f"{fmt.near(v, (Z_THRESHOLD,))}σ · {lookback_state(v).lower()}" if pd.notna(v) else "" for v in row]
              for row in frame.T.to_numpy()],
        hovertemplate=("<b>%{y}</b><br>" + ("Week to %{customdata}" if weekly else "Row %{x}")
                       + "<br>%{text}<extra></extra>"),
        hoverongaps=False, ygap=2,
    ))
    fig.update_layout(**chart_layout(height=320, show_legend=False))
    fig.update_layout(hovermode="closest")
    style_axes(fig)
    fig.update_yaxes(showgrid=False, zeroline=False, tickfont=dict(size=12), showspikes=False, autorange="reversed")
    fig.update_xaxes(showgrid=False, showspikes=False)
    if weekly:      # the year under its month: beside it, a phone tilted them
        fig.update_xaxes(tickformatstops=[dict(dtickrange=["M1", "M12"], value="%b\n%Y")])
    return fig


def chance_chart(performance: dict) -> go.Figure:
    """Each signal's advantage against the range that chance alone produces."""
    groups = (("BUY", "buy", "emerald"), ("SELL", "sell", "rose"), ("Simple rule", "simple", "accent"))
    fig, order, reach = go.Figure(), [], 0.5
    bars, limits = [], []
    for label, side, _ in groups:
        for h in FORWARD_HORIZONS:
            row = performance[h][side]
            limit = row["luck_limit"] if np.isfinite(row["luck_limit"]) else 0.0
            order.append(f"{label} · {h}")
            bars.append(order[-1])
            limits.append(limit)
            reach = max(reach, limit, abs(row["excess"]))
    fig.add_trace(go.Bar(y=bars, x=[2 * v for v in limits], base=[-v for v in limits], orientation="h", width=0.3,
                         name="Reach of chance", marker=dict(color=chart_rgba("slate", 0.28)),
                         customdata=[[f"{v:.2f}"] for v in limits],
                         hovertemplate="%{y} sessions<br>chance reaches ±%{customdata[0]} pts<extra></extra>"))
    for label, side, tone in groups:
        rows = [performance[h][side] for h in FORWARD_HORIZONS]
        fig.add_trace(go.Scatter(
            y=[f"{label} · {h}" for h in FORWARD_HORIZONS], x=[r["excess"] if r["count"] else None for r in rows],
            mode="markers+text", name=label, marker=dict(size=10, color=chart_color(tone)),
            text=[fmt.signed(r["excess"]) if r["count"] else "" for r in rows], textposition="top center",
            textfont=dict(size=12, family="JetBrains Mono, monospace"), cliponaxis=False,
            customdata=[[fmt.signed(r["excess"]), r["episodes"]] for r in rows],
            hovertemplate="%{y} sessions<br>%{customdata[0]} pts · episodes: %{customdata[1]}<extra></extra>",
        ))
    fig.update_layout(**chart_layout(height=130 + 42 * len(order), show_legend=True))   # room for each figure above its own bar
    fig.update_layout(hovermode="closest")
    style_axes(fig, x_title="Points", y_range=[len(order) - 0.4, -0.7])
    fig.add_vline(x=0, line_color=grid_rgba(0.25), line_width=1)
    fig.update_xaxes(range=[-reach * 1.15, reach * 1.15], showspikes=False)
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=order, showspikes=False)
    return fig


def driver_bars(impacts: dict[str, float]) -> go.Figure:
    """Share of the ensemble's weight on each predictor, largest first."""
    names, values = list(impacts), list(impacts.values())
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", width=0.6, name="Weight", marker=dict(color=chart_rgba("violet", 0.75)),
        text=[f"{v:.0f}%" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(size=12, family="JetBrains Mono, monospace"),
        customdata=[[f"{v:.1f}%"] for v in values], hovertemplate="%{y}: %{customdata[0]}<extra></extra>",
    ))
    fig.update_layout(**chart_layout(height=max(260, 26 * len(names) + 80), show_legend=False))
    fig.update_layout(hovermode="closest")
    style_axes(fig, x_title="Weight (%)")
    fig.update_xaxes(range=[0, max(values) * 1.12], showspikes=False)
    fig.update_yaxes(showgrid=False, autorange="reversed", showspikes=False)
    return fig


def gap_projection(recent: pd.Series, projection: pd.DataFrame) -> go.Figure:
    """The gap so far, and where it would go if it kept behaving as it has over the past year."""
    fig = go.Figure()
    band = chart_rgba("violet", 0.12)
    for column, extra in (("Upper", {}), ("Lower", {"fill": "tonexty", "fillcolor": band})):
        fig.add_trace(go.Scatter(x=projection.index, y=projection[column], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip", name=column, **extra))
    fig.add_trace(go.Scatter(x=recent.index, y=recent, mode="lines", name="Gap",
                             line=dict(color=chart_color("accent"), width=1.8), **_hover(recent, "+.2f")))
    fig.add_trace(go.Scatter(x=projection.index, y=projection["Gap"], mode="lines", name="Expected gap",
                             line=dict(color=chart_color("violet"), width=1.4, dash="dot"),
                             **_hover(projection["Gap"], "+.2f")))
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1)
    fig.update_layout(**chart_layout(height=340, show_legend=True))
    # A band filled to the next trace turns Plotly's legend around ("Expected gap · Gap"); it reads in time order.
    fig.update_layout(legend_traceorder="normal")
    style_axes(fig, y_title="Gap")
    return fig
