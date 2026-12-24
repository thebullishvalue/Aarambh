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
    render_kpi_strip,
    render_note,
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
        {"label": "Average Z", "value": f"{fmt.signed(z)}σ",
         "subtext": "the gap's distance from its recent typical level",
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
        "Each lookback compares today's gap with its own recent past. They share data, so all of them agreeing is "
        "much weaker than separate confirmations.",
        icon="grid", accent="accent",
    )
    render_kpi_strip(lookback_cards(a, table), max_cols=4, key="lookback-cards")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Lookbacks, Week by Week" if a.dated else "Lookbacks Over Time",
        f"Each lookback's reading{' at the end of every week' if a.dated else ''}. Green where it found the gap "
        f"unusually cheap, red where unusually expensive; slate within ±{Z_THRESHOLD:g}σ. Shortest at the top.",
        icon="activity",
    )
    frame = heatmap_frame(a, view)
    if frame.empty:
        render_note("No lookback has enough history in this window.")
    else:
        render_chart_panel(charts.lookback_heatmap(frame, a.dated), key="lookback-heatmap", window=True,
                           footer=f"{len(frame.columns)} lookbacks · {len(frame)} {'weeks' if a.dated else 'rows'}.")

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "Lookback Readings",
        "Every lookback on the latest session and a week before, and the share of its whole history it has spent "
        "at each extreme.",
        icon="bar-chart", accent="cyan",
    )
    shown = table.assign(State=table["State"].str.title(), Z=[fmt.signed(v) for v in table["Z"]],
                         Z_Week_Ago=[fmt.signed(v) for v in table["Z_Week_Ago"]]).rename(
        columns={"Z_Week_Ago": "Z a week ago", "Cheap_%": "Cheap %", "Expensive_%": "Expensive %"})
    render_table_panel(shown, key="lookback-table", label_col="Lookback",
                       context=f"{len(shown)} lookbacks · z-scores of the gap",
                       col_precision={"Cheap %": 0, "Expensive %": 0}, max_height=240)
