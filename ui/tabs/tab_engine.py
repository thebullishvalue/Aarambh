"""
Aarambh — Fair Value: the read, and the series it is taken off.

The app's front door. Reading order — the family's house convention:

  1 TRUST   can I lean on it?           The Read
  2 ANCHOR  the instrument itself       Fair Value & The Gap
  3 STATE   what the window contains    Window Statistics
  4 DETAIL  what the read is made of    The Reading
  5 EVENTS  what it has done            Signal Log
"""

from __future__ import annotations

import html as html_mod

import numpy as np
import pandas as pd
import streamlit as st

from aarambh.analysis import HEADLINE_HORIZON, distance_to, lookbacks, who_closes
from aarambh.engine import CONVICTION_WEAK, OU_WINDOW
from config import friendly
from ui import charts
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_empty_state,
    render_hero_card,
    render_interpretation_card,
    render_section_header,
    render_table_panel,
)
from ui.verdict import LINES, build_read, closing_time, gap_phrase, record_sentence

#: Under both lists of signals.
LOG_FOOT = (f"What followed is measured from the close after the signal began. A dash: those {HEADLINE_HORIZON} sessions are not over.")
SIGNAL_TONE = {"BUY": "success", "HOLD": "neutral", "SELL": "danger"}


def _html(text: str) -> str:
    """Escape, then restore the narrative's **bold** as <strong>."""
    out = html_mod.escape(text)
    while "**" in out:
        out = out.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
    return out


def cell_date(value):
    """An index value as a table shows it: a date, or the row number of an undated sheet."""
    return value.date() if isinstance(value, pd.Timestamp) else value


def window_stats(view: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for label, col in ((name, "Actual"), ("Fair value", "FairValue"), ("Gap", "Residual"),
                       ("Conviction", "ConvictionBounded")):
        s = view[col].astype(float)
        if s.notna().sum() == 0:
            continue
        rows.append({"Series": label, "Last": s.iloc[-1], "High": s.max(), "High on": cell_date(s.idxmax()),
                     "Low": s.min(), "Low on": cell_date(s.idxmin()), "Average": s.mean(), "Standard deviation": s.std()})
    return pd.DataFrame(rows)


def signal_log(a, first=None) -> pd.DataFrame:
    """Every signal episode, newest first, optionally only those still running at ``first`` or later."""
    ts, target = a.ts, friendly(a.config.target)
    outcome = f"{friendly(a.config.benchmark) if a.on_returns else target} after {HEADLINE_HORIZON} sessions %"
    rows = []
    for e in a.episodes:
        if first is not None and ts.index[e["end"]] < first:
            continue
        rows.append({
            "Began": cell_date(ts.index[e["start"]]),
            "Ended": "ongoing" if e["end"] == len(ts) - 1 else str(cell_date(ts.index[e["end"]])),
            "Signal": e["signal"], "Signal days": e["days"], f"{target} at start": ts["Actual"].iloc[e["start"]],
            "Gap at start": fmt.signed(ts["Residual"].iloc[e["start"]]),
            outcome: fmt.signed(ts[a.outcome_column].iloc[e["start"]]),
        })
    return pd.DataFrame(rows[::-1])


def reading(a) -> list[str]:
    """The read in words."""
    s, name, n = a.signal, friendly(a.config.target), len(lookbacks(a.ts))
    cheap, dear = (round(s[k] / 100 * n) for k in ("oversold_breadth", "overbought_breadth"))
    looks = lookbacks(a.ts)
    found = (f"the gap is unusually cheap on **{cheap} of {n}** lookbacks and unusually expensive on **{dear} of {n}**"
             if cheap or dear else f"the gap is unusual on **none of the {n}** lookbacks")
    past = a.ts["ConvictionBounded"].iloc[-11] if len(a.ts) > 10 else np.nan
    moved = "" if not np.isfinite(past) else f" Ten sessions ago it was {fmt.near(past, LINES, 0)}."
    how = {"fair": f"Mostly it is fair value that moves to meet {name}. ",
           "target": f"Mostly it is {name} that moves back. ",
           "varies": f"That can be {name} moving back or fair value coming to meet it: neither has done most of it throughout. ",
           }.get(who_closes(s), "")
    return [
        f"{name} is **{s['actual']:,.2f}**, {gap_phrase(a)} the **{s['fair_value']:,.2f}** its "
        f"{len(a.impacts) or len(a.config.features)} predictors imply on the latest session.",
        f"Against its own last {looks[0]} to {looks[-1]} sessions, {found}. Smoothed over the past few weeks, that gives a "
        f"conviction of **{fmt.near(s['conviction_score'], LINES, 0)}** on a scale from −100 (cheap) to +100 (expensive).{moved}",
        (f"Over the past year a gap has taken about **{closing_time(s['ou_half_life'])} sessions** to close by half. {how}"
         if s["ou_half_life"] <= OU_WINDOW else "Over the past year gaps have shown no measurable tendency to close. ")
        + record_sentence(a),
    ]


def watch(a) -> list[str]:
    """What would change the call, how far away it is, and what past signals were followed by."""
    score, call = a.signal["conviction_score"], a.signal["signal"]
    to_buy, to_sell = distance_to(score)
    row = a.performance[HEADLINE_HORIZON]
    measured = friendly(a.config.benchmark) if a.on_returns else friendly(a.config.target)

    def followed(side: str) -> str:
        r = row[side]
        if not r["count"]:
            return f"There has been no {side.upper()} signal in this history."
        return (f"In the {HEADLINE_HORIZON} sessions after a {side.upper()} day ({r['episodes']} past episode{'s' * (r['episodes'] != 1)}), {measured} "
                f"averaged {fmt.signed(r['avg'])}%, against {fmt.signed(row['bench_avg'])}% for any session.")

    if call == "HOLD":
        return [f"**BUY:** conviction would have to fall {fmt.points(to_buy)} points, past −{CONVICTION_WEAK}. {followed('buy')}",
                f"**SELL:** conviction would have to rise {fmt.points(to_sell)} points, past +{CONVICTION_WEAK}. {followed('sell')}"]
    back = abs(score) - CONVICTION_WEAK
    move = "rise" if call == "BUY" else "fall"
    return [f"**Back to HOLD:** conviction would have to {move} {fmt.points(back)} points, inside ±{CONVICTION_WEAK}.",
            f"**This signal:** {followed(call.lower())}"]


def render(a, view: pd.DataFrame, tf: str) -> None:
    call, name = a.signal["signal"], friendly(a.config.target)

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "The Read",
        f"Whether {name} is cheap or expensive for current conditions, whether past signals support leaning on "
        f"that, and the five readings behind it.",
        icon="target", accent="accent",
    )
    render_hero_card(build_read(a))

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Fair Value & The Gap",
        f"{name} against the value its predictors imply; below them the gap between the two, and the conviction "
        f"built from it. Green is below fair value in the gap and the BUY side in conviction; red is above it, and SELL. The two "
        f"can differ: conviction judges the gap beside its own recent past.",
        icon="activity",
    )
    starts = {side: a.ts.index[[e["start"] for e in a.episodes if e["signal"] == side]] for side in ("BUY", "SELL")}
    render_chart_panel(
        charts.fair_value_stack(view, name, starts), key="engine-stack", chip=(call, SIGNAL_TONE[call]), window=True,
        footer=f"{fmt.when(view.index[0])} to {fmt.when(view.index[-1])} · {len(view):,} sessions · BUY and SELL lines at "
               f"±{CONVICTION_WEAK}.",
    )

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "Window Statistics",
        "Each series over the selected window, with the date each extreme was set.",
        icon="bar-chart", accent="cyan",
    )
    render_table_panel(window_stats(view, name), key="engine-stats", label_col="Series", max_height=220)

    # ── 4 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "The Reading",
        "The read in words: where the ratio is against fair value, how unusual that is, and how long gaps last; "
        "then what would change it, and what followed past signals.",
        icon="layers", accent="violet",
    )
    c1, c2 = st.columns(2, gap="small")
    with c1:
        render_interpretation_card(
            f"{call} · CONVICTION {fmt.near(a.signal['conviction_score'], LINES, 0)}",
            "".join(f"<p>{_html(p)}</p>" for p in reading(a)), SIGNAL_TONE[call],
        )
    with c2:
        render_interpretation_card(
            "WHAT WOULD CHANGE IT", "<ul>" + "".join(f"<li>{_html(w)}</li>" for w in watch(a)) + "</ul>", "info",
        )

    # ── 5 · EVENTS ────────────────────────────────────────────────────────
    render_section_header(
        "Signal Log",
        f"Every BUY and SELL episode in this window, newest first, with what followed over the next "
        f"{HEADLINE_HORIZON} sessions.",
        icon="layers", accent="emerald",
    )
    log = signal_log(a, view.index[0])
    if log.empty:
        render_empty_state(f"No signals in this {tf} window", "Widen the window on the chart above to look further back.",
                           eyebrow="Signal log")
    else:
        render_table_panel(log, key="engine-signals", context=f"{tf} window · {len(log)} episode{'s' * (len(log) != 1)}", label_col="Began",
                           sign_color_cols={log.columns[-1]}, max_height=340, footer=LOG_FOOT)
