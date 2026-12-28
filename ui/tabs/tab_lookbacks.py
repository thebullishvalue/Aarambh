"""
Aarambh — Lookbacks: how unusual the gap is, asked five ways.

  1 TRUST   do they agree?              Lookback Agreement
  2 ANCHOR  the pattern over time       Lookbacks, Week by Week
  3 STATE   each lookback now           Lookback Readings
"""

from __future__ import annotations

import pandas as pd

from aarambh.analysis import lookback_table, lookbacks
from aarambh.engine import Z_THRESHOLD
from ui import charts
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_empty_state,
    render_kpi_strip,
    render_section_header,
    render_table_panel,
)


def lookback_cards(a, table: pd.DataFrame) -> list[dict]:
    n = len(table)

    def names(state: str) -> str:
        return ", ".join(v.split()[0] for v in table.loc[table["State"] == state, "Lookback"])

    def card(label: str, state: str, tone: str) -> dict:
        k = int((table["State"] == state).sum())
        return {"label": label, "value": f"{k} of {n}", "subtext": f"{names(state)} sessions" if k else "none",
                "color_class": tone if k else "neutral"}

    z = float(a.signal["avg_z"])
    return [
        card("Cheap", "CHEAP", "success"), card("Normal", "NORMAL", "neutral"), card("Expensive", "EXPENSIVE", "danger"),
        {"label": "Average Distance", "value": f"{fmt.near(z, (Z_THRESHOLD,))}σ",
         "subtext": "from the gap's recent typical level",
         "color_class": "success" if z <= -Z_THRESHOLD else "danger" if z > Z_THRESHOLD else "neutral"},
    ]


def heatmap_frame(a, view: pd.DataFrame) -> pd.DataFrame:
    frame = view[[f"Z_{lb}" for lb in lookbacks(a.ts)]].rename(columns=lambda c: f"{c.removeprefix('Z_')} sessions")
    if a.dated:
        frame = frame.resample("W-FRI").last()
    return frame.dropna(how="all")


def render(a, view: pd.DataFrame, tf: str) -> None:
    table = lookback_table(a)

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "Lookback Agreement",
        "Each lookback compares the latest gap with its own recent past. They share data, so all of them agreeing is "
        "much weaker than separate confirmations.",
        icon="grid", accent="accent",
    )
    render_kpi_strip(lookback_cards(a, table), max_cols=4, key="lookback-cards")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Lookbacks, Week by Week" if a.dated else "Lookbacks Over Time",
        f"Each lookback's reading{' at the end of every week' if a.dated else ''}. Green where it found the gap "
        f"unusually cheap, red where unusually expensive; slate within ±{Z_THRESHOLD:g}σ, σ being the gap's "
        f"usual spread. Shortest at the top.",
        icon="activity",
    )
    frame = heatmap_frame(a, view)
    if frame.empty:
        render_empty_state("No readings in this window", "No lookback has enough history yet. Widen the window on the Fair Value page.",
                           eyebrow="Lookbacks")
    else:
        render_chart_panel(charts.lookback_heatmap(frame, a.dated, a.asof if a.dated else None), key="lookback-heatmap", window=True,
                           footer=f"{len(frame.columns)} lookbacks · {len(frame)} {'week' if a.dated else 'row'}{'s' * (len(frame) != 1)}")

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "Lookback Readings",
        "Every lookback on the latest session and five sessions before, and the share of its whole history it has spent "
        "at each extreme.",
        icon="bar-chart", accent="cyan",
    )
    shown = table.assign(State=table["State"].str.capitalize(), Z=[fmt.near(v, (Z_THRESHOLD,)) for v in table["Z"]],
                         Z_Week_Ago=[fmt.near(v, (Z_THRESHOLD,)) for v in table["Z_Week_Ago"]]).rename(
        columns={"Z": "Distance σ", "Z_Week_Ago": "5 sessions before σ", "Cheap_%": "Cheap, % of history",
                 "Expensive_%": "Expensive, % of history"})
    render_table_panel(shown, key="lookback-table", label_col="Lookback",
                       context=f"{len(shown)} lookbacks · distance from the gap's recent typical level",
                       col_precision={"Cheap, % of history": 0, "Expensive, % of history": 0}, max_height=240)
