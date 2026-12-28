"""
Aarambh — cold start: a description of the product, built from the
product's own parts.

Same reading order as the rest of the family:

  1 CLAIM    what is this?              The lede
  2 ANCHOR   what is it made of?        Engines
  3 DETAIL   what does it run on?       Inputs & Scope
  4 OUTCOME  what do I get?             Run Outputs

The grids are plain divs rather than Streamlit containers: everything on them
is static text, and plain divs keep the panels at one height by construction.
"""

from __future__ import annotations

import html as html_mod

import streamlit as st

from aarambh.engine import (
    CONVICTION_WEAK,
    DEFAULT_PREDICTORS,
    FORWARD_HORIZONS,
    LOOKBACK_WINDOWS,
    MAX_TRAIN_SIZE,
    MIN_DATA_POINTS,
    REFIT_INTERVAL,
)
from config import TAGLINE
from ui.components import _phrases, render_header, render_kpi_strip, render_section_header

#: The three engines, in the order the argument runs: the model makes the estimate, the
#: lookbacks say whether the gap to it is unusual, the record checks whether that has mattered.
_SYSTEM_PANELS = (
    ("FAIR VALUE", "Claim · where it should be",
     "Estimates what the NIFTY 50 PE should be, given interest rates, market breadth and related "
     "ratios on the same day. Each estimate comes from models trained only on earlier sessions. "
     "It says what current conditions imply, not where the ratio is going next.",
     (("Built as", "Four models, weighted by error"),
      ("Learns from", f"Up to {MAX_TRAIN_SIZE} earlier sessions"),
      ("Refitted", f"Every {REFIT_INTERVAL} sessions"))),
    ("CONVICTION", "Confirmation · how unusual",
     "Compares today's gap with its own recent past over five lookbacks, and smooths their votes "
     "into one number from −100, cheap, to +100, expensive. Crossing a line gives a BUY or a SELL; "
     "everything between is a HOLD.",
     (("Lookbacks", "/".join(str(lb) for lb in LOOKBACK_WINDOWS) + " sessions"),
      ("Signal", f"Beyond ±{CONVICTION_WEAK}"),
      ("Reads", "Buy · Hold · Sell"))),
    ("RECORD", "Check · what it has been worth",
     "Measures what the index did after every past signal, against any session in the same "
     "history, and against what chance alone would produce. A rule with no model in it is scored "
     "beside it, as the bar to clear.",
     (("Horizons", ", ".join(str(h) for h in FORWARD_HORIZONS) + " sessions"),
      ("Unit", "Separate episodes, not days"),
      ("Baseline", "Any session, same history"))),
)

_OUTCOMES = (
    ("A fair value read",
     "Whether the NIFTY 50 PE is cheap or expensive for current conditions, and the five readings "
     "behind that on one card."),
    ("Its record",
     "What the index has done after every BUY and SELL, with the number of separate episodes and "
     "whether chance could explain it."),
    ("What drives it",
     "Each predictor's share of fair value, how good the estimate is, and how long gaps have "
     "taken to close."),
    ("The full record",
     "Every daily value behind the read, ready to explore or export."),
)


def render_landing_page() -> None:
    render_header("AARAMBH", "Fair Value · Gap · Conviction · Track Record")

    st.markdown(
        """<div class="lede">
  <div class="lede-claim">One model says what the NIFTY 50 PE should be, five lookbacks say how unusual the
    gap is, and the index's own history says whether that has ever mattered.</div>
  <div class="lede-cta">Pick a data source in the rail, then <strong>Run analysis</strong>.</div>
</div>""",
        unsafe_allow_html=True,
    )

    render_section_header(
        "Engines",
        "Three readings of the same ratio, in the order the argument runs: one makes the claim, "
        "one says how unusual it is, one checks the claim against history.",
        icon="cpu",
    )
    st.markdown(
        '<div class="system-grid">'
        + "".join(
            f'<div class="system-panel">'
            f'<div class="panel-hdr"><div class="ph-left">'
            f'<span class="ph-title">{html_mod.escape(name)}</span>'
            f'<span class="ph-context">{_phrases(kicker)}</span>'
            f'</div></div>'
            f'<div class="panel-copy">{html_mod.escape(body)}</div>'
            f'<div class="panel-specs">'
            + "".join(
                f'<div class="lookback-row">'
                f'<span class="lbl">{html_mod.escape(k)}</span>'
                f'<span class="val">{_phrases(v)}</span></div>'
                for k, v in specs
            )
            + "</div></div>"
            for name, kicker, body, specs in _SYSTEM_PANELS
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    render_section_header(
        "Inputs & Scope",
        f"What a run reads, and what it can be pointed at. {TAGLINE}.",
        icon="database",
    )
    render_kpi_strip(
        [
            {"label": "Data", "value": "1 sheet",
             "subtext": "A shared Google Sheet, or a CSV or Excel file, with one row per session"},
            {"label": "Predictors", "value": str(len(DEFAULT_PREDICTORS)),
             "subtext": "Yields, policy rate, inflation, breadth, dividend yield and price to book by default; "
                        "any numeric column can be used"},
            {"label": "Target", "value": "Any ratio",
             "subtext": "The NIFTY 50 PE by default. Signals are scored on the index's returns, not on the ratio"},
            {"label": "History", "value": f"{MIN_DATA_POINTS}+ rows",
             "subtext": "All of it is used. Each reading uses only that session's values and earlier ones"},
        ],
        max_cols=4,
        key="landing-scope",
    )

    render_section_header(
        "Run Outputs",
        "Four things land on screen when a run finishes, each with the evidence behind it.",
        icon="target",
    )
    st.markdown(
        '<div class="outcome-grid">'
        + "".join(
            f'<div class="outcome"><div class="o-t">{html_mod.escape(t)}</div>'
            f'<div class="o-d">{html_mod.escape(d)}</div></div>'
            for t, d in _OUTCOMES
        )
        + "</div>",
        unsafe_allow_html=True,
    )
