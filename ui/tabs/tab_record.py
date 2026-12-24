"""
Aarambh — Record: what each signal has been worth.

  1 TRUST   does any signal work?        Signal Record (one card per rule)
  2 ANCHOR  could it have been luck?     Signals Against Chance
  3 STATE   the full comparison          By Horizon
  4 EVENTS  the ledger                   Signal Episodes

Entry is the close after the signal; samples are counted in separate episodes; everything
is compared with any session in the same history.
"""

from __future__ import annotations

import pandas as pd

from aarambh.analysis import HEADLINE_HORIZON, SIGNIFICANCE, judge, reliable_signals
from aarambh.engine import FORWARD_HORIZONS
from config import friendly
from ui import charts
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_kpi_strip,
    render_note,
    render_section_header,
    render_table_panel,
)
from ui.tabs.tab_engine import signal_log

VERDICT = {"RELIABLE": "Reliable", "CONTRARY": "Reliably wrong", "UNPROVEN": "Not beyond chance", "TOO FEW": "Too few cases"}
_TONE = {"RELIABLE": "success", "CONTRARY": "danger"}


def _points(v: float) -> str:
    return f"{fmt.signed(v)} pts"


def signal_cards(a) -> list[dict]:
    row = a.performance[HEADLINE_HORIZON]
    cards = []
    for label, side, tip in (
        ("BUY", "buy", "Average advantage in the sessions after a BUY signal, against any session."),
        ("SELL", "sell", "Signed so that positive means the signal was right: the index did worse than usual."),
    ):
        r, verdict = row[side], judge(row[side])
        cards.append({"label": f"{label} · {HEADLINE_HORIZON} sessions", "value": _points(r["excess"]) if r["count"] else "—",
                      "subtext": f"{VERDICT[verdict]} · {r['episodes']} episodes",
                      "color_class": _TONE.get(verdict, "neutral"), "tooltip": tip})
    r = row["simple"]
    cards.append({"label": f"Simple rule · {HEADLINE_HORIZON} sessions", "value": _points(r["excess"]) if r["count"] else "—",
                  "subtext": f"no model in it · {r['episodes']} episodes", "color_class": "neutral",
                  "tooltip": "Buys when the target is well under its own trailing average. If the model cannot beat "
                             "this, its complexity is not earning anything."})
    cards.append({"label": "Any session", "value": f"{fmt.signed(row['bench_avg'])}%",
                  "subtext": f"the baseline · average {HEADLINE_HORIZON}-session move", "color_class": "accent"})
    return cards


def horizon_table(a) -> pd.DataFrame:
    rows = []
    for label, side in (("BUY", "buy"), ("SELL", "sell"), ("Simple rule", "simple")):
        for h in FORWARD_HORIZONS:
            r, has = a.performance[h][side], a.performance[h][side]["count"] > 0
            rows.append({
                "Signal": label, "Sessions ahead": h, "Episodes": r["episodes"], "Signal days": r["count"],
                "Average %": fmt.signed(r["avg"]) if has else fmt.DASH,
                "Any session %": fmt.signed(a.performance[h]["bench_avg"]),
                "Advantage": fmt.signed(r["excess"]) if has else fmt.DASH,
                "p": fmt.pvalue(r["p_value"]) if has else fmt.DASH,
                "Adjusted p": fmt.pvalue(r["p_adjusted"]) if has and "p_adjusted" in r else fmt.DASH,
                "Verdict": VERDICT[judge(r)] if "p_adjusted" in r else "Yardstick",
            })
    return pd.DataFrame(rows)


def comparison(a) -> str:
    """BUY against the rule with no model in it, in one sentence."""
    model, simple = (a.performance[HEADLINE_HORIZON][k] for k in ("buy", "simple"))
    if not (model["count"] and simple["count"]):
        return ""
    return (f" Over {HEADLINE_HORIZON} sessions BUY was worth {_points(model['excess'])} and a simple rule with no model "
            f"in it {_points(simple['excess'])}.")


def render(a) -> None:
    since = fmt.when(a.ts.index[0], "%b %Y") if a.dated else "the first row"
    measured = friendly(a.config.benchmark) if a.on_returns else friendly(a.config.target)
    ctx = f"{measured} · since {since} · {len(a.ts):,} sessions"
    works = reliable_signals(a.performance)

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    answer = (f"The record supports {' and '.join(f'{side.upper()} over {h} sessions' for side, h in works)}."
              if works else "No signal has reliably worked.")
    render_section_header(
        "Signal Record",
        f"{answer}{comparison(a)} Points are percentage points of {measured}, above or below its usual move.",
        icon="shield", accent="emerald",
    )
    render_kpi_strip(signal_cards(a), max_cols=4, key="record-signals")
    if not a.on_returns:
        render_note(f"No benchmark is selected, so this measures moves in {measured}, not returns: a PE falls when "
                    f"earnings rise even if the price does not move. Pick a benchmark in the rail.")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Signals Against Chance",
        "Dots are each signal's average advantage, positive meaning the signal was right. The grey bars are how far "
        "chance alone can take it: a dot inside its bar is not evidence.",
        icon="activity",
    )
    render_chart_panel(charts.chance_chart(a.performance), key="record-chance",
                       context=f"{measured} · advantage by sessions ahead",
                       footer="Grey bars come from sliding the signal history along the returns to every other position.")

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "By Horizon",
        f"Every signal at every horizon. Adjusted p allows for judging six at once; below {SIGNIFICANCE} counts as "
        f"evidence.",
        icon="crosshair", accent="cyan",
    )
    render_table_panel(horizon_table(a), key="record-horizons", context=ctx, label_col="Signal",
                       sign_color_cols={"Advantage"}, max_height=320)

    # ── 4 · EVENTS ────────────────────────────────────────────────────────
    render_section_header(
        "Signal Episodes",
        f"Every BUY and SELL since {since}, newest first. Signal days at most {HEADLINE_HORIZON} sessions apart are "
        f"one episode.",
        icon="layers", accent="emerald",
    )
    log = signal_log(a)
    if log.empty:
        render_note("There has been no signal in this history.")
    else:
        render_table_panel(log, key="record-episodes", context=f"{len(log)} episodes", label_col="Began",
                           sign_color_cols={log.columns[-1]}, max_height=420)
    render_note("Trading costs are not included. Past patterns are evidence, not a guarantee.")
