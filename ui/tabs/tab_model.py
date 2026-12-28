"""
Aarambh — Model: how fair value is estimated, and how good the estimate is.

  1 TRUST   can the estimate be believed?   Model Quality
  2 ANCHOR  what is it made of?             What Drives Fair Value
  3 DETAIL  how does the gap behave?        Gap Behaviour
  4 AHEAD   where would the gap go?         Gap Projection
"""

from __future__ import annotations

import numpy as np

from aarambh.analysis import HEADLINE_HORIZON, who_closes
from config import friendly
from ui import charts
from ui import format as fmt
from ui.components import render_chart_panel, render_empty_state, render_kpi_strip, render_section_header
from ui.tabs.tab_method import section
from ui.verdict import closing_time


def quality_cards(a) -> list[dict]:
    m, s, name = a.stats, a.signal, friendly(a.config.target)
    skill = m["r2_vs_rw"]
    return [
        {"label": "Typical Miss", "value": f"{m['mae_oos']:.2f}", "color_class": "neutral",
         "subtext": f"average distance between fair value and {name}"},
        {"label": "Skill Over Yesterday", "value": fmt.signed(skill),
         "subtext": (f"below 0: yesterday's {name} was the closer guide" if skill < 0
                     else f"closer than yesterday's {name}"),
         "color_class": "success" if skill > 0 else "danger",
         "tooltip": "How much smaller the squared misses are than from repeating yesterday's value (R²): 1 is no miss, 0 no "
                    "better, below 0 worse. Below 0, fair value should not be read as a forecast."},
        {"label": "Skill Over Average", "value": f"{m['r2_oos']:.2f}", "color_class": "neutral",
         "subtext": "closer than a flat average" if m["r2_oos"] > 0 else "a flat average was the closer guide",
         "tooltip": "The same measure against the average of the whole history. Easy to over-read: anything that follows a "
                    "slow-moving ratio beats a flat line."},
        {"label": "Spread Between Models", "value": f"{s['model_spread']:.2f}", "color_class": "info",
         "subtext": f"on the latest session · on average {m['avg_model_spread']:.2f}"},
        {"label": "Gap Half-Life", "value": f"{closing_time(s['ou_half_life'])} sessions", "color_class": "neutral",
         "subtext": f"over the past year · {closing_time(s['ou_half_life_full'])} over the full history"},
    ]


def closing_words(who: str, name: str) -> str:
    """Which side closes a gap, in words."""
    return {
        "": "Too little history to say.",
        "neither": "Neither: gaps have not tended to close in that time.",
        "fair": f"Mostly fair value, which comes to meet {name}. A gap says little about where {name} goes next.",
        "target": f"Mostly {name}, which moves back towards fair value.",
        "varies": f"It varies: neither {name} nor fair value has done most of it throughout, so a gap alone does not say which "
                  f"will move.",
    }[who]


def gap_rows(a) -> list[tuple[str, str, str]]:
    """The checks on the gap: the question, what the answer means, and the statistic behind it."""
    name, target, fair = friendly(a.config.target), a.signal["target_closes"], a.signal["fair_closes"]
    adf, kpss, hurst = a.signal["adf_pvalue"], a.signal["kpss_pvalue"], a.signal["hurst"]
    settles = (
        "Could not be tested on this data." if not (np.isfinite(adf) and np.isfinite(kpss))
        else "Yes. Both tests agree that the gap returns to a stable level." if adf < 0.05 < kpss
        else "Unclear. The two tests do not settle it." if adf < 0.05 or kpss > 0.05
        else "No. The gap appears to drift."
    )
    reverses = ("They tend to reverse." if hurst < 0.4 else "They tend to persist." if hurst > 0.6
                else "Close to random.")
    stable = ("Yes. The past year's speed is within a factor of two of the full history's."
              if a.signal["theta_stable"] else
              "No. The past year's speed is more than a factor of two away from the full history's.")
    return [
        ("Does it settle back?", settles, f"ADF p {fmt.pvalue(adf)} · KPSS p {fmt.pvalue(kpss)}"),
        ("Do its moves reverse?", reverses, f"Hurst {hurst:.2f} · 0.5 is random"),
        ("Is its speed steady?", stable, f"Half-life {closing_time(a.signal['ou_half_life'])} sessions · {closing_time(a.signal['ou_half_life_full'])} over the full history"),
        ("What closes it?", closing_words(who_closes(a.signal), name),
         f"{HEADLINE_HORIZON} sessions · {name} {fmt.signed(target * 100, 0)}% · fair value {fmt.signed(fair * 100, 0)}%"
         if np.isfinite(target) else ""),
    ]


def render(a) -> None:
    name = friendly(a.config.target)

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    skill = a.stats["r2_vs_rw"]
    render_section_header(
        "Model Quality",
        "Every figure is out of sample: each value was predicted by models trained only on earlier sessions. "
        + (f"Fair value is what conditions imply, not a forecast: yesterday's {name} is a closer guide to today's."
           if skill < 0 else f"Fair value is a closer guide to {name} than its own previous value."),
        icon="shield", accent="emerald",
    )
    render_kpi_strip(quality_cards(a), max_cols=5, key="model-quality")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "What Drives Fair Value",
        "Each predictor's share of the weight across all four models at the latest refit. Related predictors, such as "
        "the yields, split weight between them somewhat arbitrarily: read groups, not single bars.",
        icon="layers", accent="violet",
    )
    if a.impacts:
        render_chart_panel(charts.driver_bars({friendly(k): v for k, v in a.impacts.items()}), key="model-drivers",
                           context=f"{name} · {len(a.impacts)} predictors in use · latest refit")
    else:
        render_empty_state("No predictor in use", "None had enough history at the latest refit, so fair value is a plain average.",
                           eyebrow="Model")

    # ── 3 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "Gap Behaviour",
        "A gap is only worth reading if it closes. Four checks on whether it does, and how.",
        icon="crosshair", accent="cyan",
    )
    section("model-gap", "4 checks · out of sample", gap_rows(a))

    # ── 4 · AHEAD ─────────────────────────────────────────────────────────
    render_section_header(
        "Gap Projection",
        f"Where the gap would go if it kept behaving as it has over the past year. The band would hold "
        f"95 outcomes in 100. "
        f"This is the gap, not {name} or the index.",
        icon="activity",
    )
    render_chart_panel(charts.gap_projection(a.ts["Residual"].tail(126), a.projection), key="model-projection",
                       context=f"{name} gap · last 126 sessions and next {len(a.projection)}")
