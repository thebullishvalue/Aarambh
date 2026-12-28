"""
Aarambh — Method: how every number in the app is made.

One table per layer, in pipeline order: data → fair value → signal → record.
Nothing here is computed; it is the specification, rendered from the same
constants the engine uses so the two cannot drift apart.
"""

from __future__ import annotations

import html as html_mod

import streamlit as st

from aarambh.analysis import SIGNIFICANCE
from aarambh.data import SPIKE_LIMIT
from aarambh.engine import (
    CIRCULARITY_CORR_LIMIT,
    CONVICTION_MODERATE,
    CONVICTION_STRONG,
    CONVICTION_WEAK,
    DDM_LEAK_RATE,
    DECAY_HALF_LIFE,
    DEFINITION_BREAK_LIMIT,
    ENSEMBLE_MEMBERS,
    FORWARD_HORIZONS,
    LOOKBACK_WINDOWS,
    MAX_TRAIN_SIZE,
    MIN_DATA_POINTS,
    OU_WINDOW,
    PERFORMANCE_BURN_IN,
    REFIT_INTERVAL,
    SIMPLE_RULE_HALF_LIFE,
    WEIGHT_WINDOW,
    Z_EXTREME,
    Z_SCALE_WINDOW,
    Z_THRESHOLD,
)
from ui.components import _glue, panel, render_section_header

_lookbacks = ", ".join(str(lb) for lb in LOOKBACK_WINDOWS)
_horizons = ", ".join(str(h) for h in FORWARD_HORIZONS[:-1]) + f" and {FORWARD_HORIZONS[-1]}"


def method_html(rows) -> str:
    """Specification rows as the family's method panel: the term on the left, the rule as wrapping
    prose on the right, stacked on a phone."""
    out = []
    for row in rows:
        term, rule, role = (*row, "")[:3]
        tag = f'<span class="role">{html_mod.escape(role)}</span>' if role else ""
        out.append(f'<div class="lookback-row prose"><span class="lbl">{html_mod.escape(term)}{tag}</span>'
                   f'<span class="val">{_glue(html_mod.escape(rule))}</span></div>')
    return f'<div class="panel-specs method-specs">{"".join(out)}</div>'


def section(key: str, context: str, rows) -> None:
    with panel(key, context=context):
        st.markdown(method_html(rows), unsafe_allow_html=True)


DATA = (
    ("Dates", "Rows are sorted by date, and only the first row for each date is used. A row dated in the future is left out"),
    ("Gaps", "Predictors are filled forwards only, never with values from later on, and a session without a target is left "
             "out. Yields that are not out yet are carried over, so the latest fair value can still move a little"),
    ("Definition changes", f"When a ratio tied to the index price jumps more than {DEFINITION_BREAK_LIMIT:.0%} in a day and "
                           f"the index does not, earlier values are rescaled to the current basis, as for a stock split. "
                           f"NSE changed index PE on 31 Mar 2021 and PB on 29 Sep 2023"),
    ("Slips", f"A benchmark value that leaps more than {SPIKE_LIMIT:.0%} and back the next session is a typo, and the close before "
              f"it stands in"),
    ("Circular predictors", f"A predictor correlated {CIRCULARITY_CORR_LIMIT:g} or more with the target or its "
                            f"reciprocal is the target restated, and stops the run"),
    ("Enough data", f"At least {MIN_DATA_POINTS} rows"),
)

FAIR_VALUE = (
    ("Ensemble", f"{len(ENSEMBLE_MEMBERS)} regressions of the target on the same day's predictors: Ridge, Huber, "
                 f"ElasticNet, and principal components with weighted least squares", "What conditions imply"),
    ("Walk-forward", f"Refitted every {REFIT_INTERVAL} sessions on up to {MAX_TRAIN_SIZE} earlier ones, never on the "
                     f"sessions being valued", "No look-ahead"),
    ("Recency", f"A training session loses half its weight every {DECAY_HALF_LIFE:.0f} sessions", "Old regimes fade"),
    ("Model weights", f"By each model's own out-of-sample error over the last {WEIGHT_WINDOW} sessions",
     "Better models count more"),
    ("Gap", "Actual minus fair value: negative is cheap, positive expensive", "The instrument"),
)

SIGNAL = (
    ("Lookbacks", f"The gap's distance from its typical level over {_lookbacks} sessions, in units of its spread over the "
                  f"last {Z_SCALE_WINDOW}"),
    ("Cheap / expensive", f"A lookback votes once the distance passes {Z_THRESHOLD:g}σ, and counts half as much again past "
                          f"{Z_EXTREME:g}σ"),
    ("Conviction", f"Expensive votes minus cheap votes, as a percentage, smoothed so that each session replaces "
                   f"{DDM_LEAK_RATE:.0%} of the reading, then eased so that it stays inside −100, cheap, and +100, expensive"),
    ("Signal", f"BUY below −{CONVICTION_WEAK}, SELL above +{CONVICTION_WEAK}, HOLD between. Moderate from "
               f"{CONVICTION_MODERATE}, strong from {CONVICTION_STRONG}"),
    ("Half-life", f"How long a gap takes to close by half, estimated over the last {OU_WINDOW} sessions. Either side can "
                  f"do the closing: Gap Behaviour, on the Model page, says whether one does most of it"),
)

RECORD = (
    ("Horizons", f"{_horizons} sessions, entered at the close after the signal"),
    ("Advantage", "The average move after a signal minus the average move after any session. For SELL the sign is "
                  "turned round, so positive always means the signal was right"),
    ("Episodes", "Signals come in runs, so days no further apart than the horizon count as one episode: the honest "
                 "sample size"),
    ("Chance", "The signal history is slid along the returns to every position not close to its own. Each is a placebo with the "
               "same clustering and no information; p is the share that strayed at least as far from the average, either way"),
    ("Adjusted p", f"Holm's correction for judging {2 * len(FORWARD_HORIZONS)} records at once. Below {SIGNIFICANCE} counts "
                   f"as evidence"),
    ("Simple rule", f"Buys when the target is well under its own trailing average, in which a session loses half its weight "
                    f"every {SIMPLE_RULE_HALF_LIFE}, and scored the same way: the bar the model has to clear"),
    ("Not included", f"Trading costs, and the first {PERFORMANCE_BURN_IN} sessions. The thresholds were chosen on this same history"),
)


def render(a) -> None:  # noqa: ARG001 — the specification does not depend on the run
    render_section_header("Data", "How the sheet becomes a clean daily series.", icon="database", accent="cyan")
    section("method-data", f"{len(DATA)} rules · every run", DATA)

    render_section_header("Fair Value", "How the value that conditions imply is estimated.", icon="cpu", accent="violet")
    section("method-fair", f"{len(FAIR_VALUE)} steps · definition and role", FAIR_VALUE)

    render_section_header("The Signal", "How a gap becomes BUY, HOLD or SELL.", icon="target")
    section("method-signal", f"{len(SIGNAL)} steps · the words on every page", SIGNAL)

    render_section_header("The Record", "How 'what it has been worth' is measured.", icon="shield", accent="emerald")
    section("method-record", f"{len(RECORD)} rules · signals, placebos and the verdict", RECORD)
