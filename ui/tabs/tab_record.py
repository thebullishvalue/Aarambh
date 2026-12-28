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

from aarambh.analysis import HEADLINE_HORIZON, MIN_EPISODES, SIGNIFICANCE, judge, reliable_signals
from aarambh.engine import FORWARD_HORIZONS, PERFORMANCE_BURN_IN
from config import friendly
from ui import charts
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_empty_state,
    render_kpi_strip,
    render_section_header,
    render_table_panel,
)
from ui.tabs.tab_engine import LOG_FOOT, signal_log

_horizons = ", ".join(str(h) for h in FORWARD_HORIZONS[:-1]) + f" or {FORWARD_HORIZONS[-1]}"

VERDICT = {"RELIABLE": "Reliable", "CONTRARY": "Reliably wrong", "UNPROVEN": "Unproven", "TOO FEW": "Too few cases"}
_TONE = {"RELIABLE": "success", "CONTRARY": "danger"}


def _points(v: float) -> str:
    return f"{fmt.signed(v)} pts"


def _episodes(row: dict) -> str:
    return f"{row['episodes']} episode{'s' * (row['episodes'] != 1)}"


def signal_cards(a) -> list[dict]:
    row = a.performance[HEADLINE_HORIZON]
    cards = []
    for label, side, tip in (
        ("BUY", "buy", f"The average move in the {HEADLINE_HORIZON} sessions after a BUY day less the average after any session, in "
                        "percentage points."),
        ("SELL", "sell", "The same for SELL, with the sign turned round: positive means the signal was right, and what followed was worse "
                          "than usual."),
    ):
        r, verdict = row[side], judge(row[side])
        cards.append({"label": f"{label} · {HEADLINE_HORIZON} sessions", "value": _points(r["excess"]) if r["count"] else "—",
                      "subtext": f"{VERDICT[verdict]} · {_episodes(r)}",
                      "color_class": _TONE.get(verdict, "neutral"), "tooltip": tip})
    r = row["simple"]
    cards.append({"label": f"Simple rule · {HEADLINE_HORIZON} sessions", "value": _points(r["excess"]) if r["count"] else "—",
                  "subtext": f"no model in it · {_episodes(r)}", "color_class": "neutral",
                  "tooltip": "Buys when the target is well under its own recent average. If the model cannot beat this, its "
                             "complexity earns nothing."})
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
                "Advantage pts": fmt.signed(r["excess"]) if has else fmt.DASH,
                "p": fmt.pvalue(r["p_value"]) if has else fmt.DASH,
                "Adjusted p": fmt.pvalue(r["p_adjusted"]) if has and "p_adjusted" in r else fmt.DASH,
                "Verdict": VERDICT[judge(r)] if "p_adjusted" in r else "Not judged",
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
    untested = any(a.performance[h][s]["episodes"] < MIN_EPISODES for h in FORWARD_HORIZONS for s in ("buy", "sell", "simple"))
    render_section_header(
        "Signal Record",
        f"{answer}{comparison(a)} Points are percentage points of {measured}, above or below its usual move.",
        icon="shield", accent="emerald",
    )
    render_kpi_strip(signal_cards(a), max_cols=4, key="record-signals")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Signals Against Chance",
        f"Each dot is a signal's average advantage over the {_horizons} sessions that followed; above 0 the signal was right. "
        "Its grey bar is how far chance alone can take it: a dot inside is not evidence.",
        icon="activity",
    )
    render_chart_panel(charts.chance_chart(a.performance), key="record-chance",
                       context=f"{measured} · points against any session",
                       footer="The bars come from sliding the signal history along the returns, to every position not close to "
                              "its own." + (f" No bar: fewer than {MIN_EPISODES} episodes to test." if untested else ""))

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "By Horizon",
        f"Every signal over every horizon. p is how often chance alone strays as far; adjusted p allows for judging "
        f"six at once, and counts as evidence below {SIGNIFICANCE}. The simple rule is there to compare with.",
        icon="crosshair", accent="cyan",
    )
    render_table_panel(horizon_table(a), key="record-horizons", context=ctx, label_col="Signal",
                       sign_color_cols={"Advantage pts"}, max_height=320,
                       footer=f"Trading costs are not included. The first {PERFORMANCE_BURN_IN} sessions are not scored.")

    # ── 4 · EVENTS ────────────────────────────────────────────────────────
    render_section_header(
        "Signal Episodes",
        f"Every BUY and SELL since {since}, newest first. Signal days at most {HEADLINE_HORIZON} sessions apart are "
        f"one episode.",
        icon="layers", accent="emerald",
    )
    log = signal_log(a)
    if log.empty:
        render_empty_state("No signals yet", "Conviction has not crossed a signal line in this history.", eyebrow="Record")
    else:
        render_table_panel(log, key="record-episodes", context=f"{len(log)} episode{'s' * (len(log) != 1)}", label_col="Began",
                           sign_color_cols={log.columns[-1]}, max_height=420, footer=LOG_FOOT)
