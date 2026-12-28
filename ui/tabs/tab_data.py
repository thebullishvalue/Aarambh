"""
Aarambh — Data: the full daily record behind the read.

  1 TRUST   what is it based on?        Coverage
  2 ANCHOR  every session               Daily Fair Value
"""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from aarambh.engine import Z_THRESHOLD
from config import friendly
from ui import format as fmt
from ui.components import render_kpi_strip, render_section_header, render_table_panel
from ui import usage
from ui.verdict import LINES


def daily_table(view: pd.DataFrame, target: str) -> pd.DataFrame:
    """The daily table as the page shows it; the CSV keeps every column raw."""
    out = pd.DataFrame({
        target: view["Actual"], "Fair value": view["FairValue"], "Gap": [fmt.signed(v) for v in view["Residual"]],
        "Average distance σ": [fmt.near(v, (Z_THRESHOLD,)) for v in view["AvgZ"]],
        "Cheap": [f"{v:.0f}%" for v in view["OversoldBreadth"]],
        "Expensive": [f"{v:.0f}%" for v in view["OverboughtBreadth"]],
        "Conviction": [fmt.near(v, LINES, 0) for v in view["ConvictionBounded"]], "Signal": view["Signal"].str.title(),
    }, index=view.index)
    if isinstance(view.index, pd.DatetimeIndex):
        out.index = view.index.date
    out.index.name = "Date"
    return out.iloc[::-1]


def coverage_cards(a, label: str) -> list[dict]:
    c = a.config
    return [
        {"label": "Sessions", "value": f"{len(a.ts):,}", "subtext": f"since {fmt.when(a.ts.index[0])}" if a.dated
         else "no date column · rows in sheet order"},
        {"label": "Predictors", "value": f"{len(a.impacts)} of {len(c.features)}",
         "subtext": "in use at the latest refit · one joins once it has enough history"},
        {"label": "Benchmark", "value": friendly(c.benchmark) if c.benchmark else "None",
         "subtext": "the price that signals are scored against" if c.benchmark
         else "signals are scored on moves in the target", "color_class": "accent" if c.benchmark else "warning"},
        {"label": "Source", "value": label.split(" · ")[0], "subtext": " · ".join(label.split(" · ")[1:]) or "this session"},
    ]


def render(a, view: pd.DataFrame, tf: str, label: str) -> None:
    render_section_header("Coverage", "What every reading in the app is based on.", icon="database", accent="cyan")
    render_kpi_strip(coverage_cards(a, label), max_cols=4, key="data-coverage")

    render_section_header(
        "Daily Fair Value",
        "Every session in the window, newest first. Cheap and Expensive are the shares of lookbacks on which the gap "
        "was unusual.",
        icon="layers",
    )
    name = friendly(a.config.target)
    table = daily_table(view, name)
    safe = re.sub(r"[^A-Za-z0-9]+", "_", a.config.target).strip("_")
    span = f"{view.index[0]:%Y%m%d}_{view.index[-1]:%Y%m%d}" if a.dated else f"{len(view)}_rows"

    def _download() -> None:
        st.download_button("Download CSV", view.to_csv(index_label="Date" if a.dated else "Row").encode("utf-8"),
                           f"{safe}_fair_value_{span}.csv", "text/csv", type="secondary",
                           on_click=lambda: usage.event("export", "ok", "daily table as CSV", rows=len(view)))

    render_table_panel(table, key="data-daily", window=True, index_label="Date" if a.dated else "Row",
                       context=f"{name} · {tf} · {len(table):,} sessions · newest first", max_height=560,
                       footer="The download holds the same sessions and every column the engine computes, under its own names.", actions=_download)
