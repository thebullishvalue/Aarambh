"""The read card's content, built from an Analysis. Pure data in and out.

The family's anatomy, applied to valuation: one statement (the signal), whether that
signal's own record licenses leaning on it, and the readings behind the statement, each
placed in its own history. The rows are evidence, not votes: nothing is added up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aarambh.analysis import distance_to, lookbacks, reliable_signals, side_verdict
from aarambh.engine import CONVICTION_MODERATE, CONVICTION_STRONG, CONVICTION_WEAK, DIVERGENCE_RECENT_ROWS, OU_WINDOW, Z_THRESHOLD
from config import friendly
from ui import format as fmt

#: The lines conviction is judged against, for printing it on the right side of them.
LINES = (CONVICTION_WEAK, CONVICTION_MODERATE, CONVICTION_STRONG)
_CLASS = {"BUY": "buy", "SELL": "sell"}
_TIER = {"RELIABLE": "favourable", "CONTRARY": "unfavourable", "UNPROVEN": "normal", "TOO FEW": "norecord"}


def position(series: pd.Series) -> float:
    """Where the latest value sits in the series' own history, 0..1."""
    s = pd.Series(series).dropna()
    if len(s) < 2:
        return 0.5
    return float((s.iloc[:-1] < s.iloc[-1]).mean())


def _ordinal(p: float) -> str:
    n = min(max(int(round(p * 100)), 1), 99)          # "0th" and "100th" are the lowest and highest readings
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} percentile"


def rank_phrase(p: float) -> str:
    """'lowest' / 'highest' at the extremes, where an ordinal ('0th percentile') reads as an error."""
    if p <= 0.0:
        return "lowest reading"
    if p >= 1.0:
        return "highest reading"
    return _ordinal(p)


def _tone(x: float, band: float) -> str:
    """Below its band is cheap (supports buying), above is expensive (argues against)."""
    if not np.isfinite(x) or abs(x) <= band:
        return "neutral"
    return "supports" if x < 0 else "against"


def record_word(a) -> str:
    """The record in one word, for the command bar."""
    if reliable_signals(a.performance):
        return "Reliable"
    verdicts = {side_verdict(a.performance, side)[0] for side in ("buy", "sell")}
    return "Reliably wrong" if "CONTRARY" in verdicts else "Too few cases" if verdicts == {"TOO FEW"} else "Unproven"


def closing_time(half_life: float) -> str:
    """A half-life as a reader can use it. Longer than the year it is measured on, it is the ceiling of the
    estimate, not a time: "693 sessions" meant that no closing could be seen."""
    return f"over {OU_WINDOW}" if half_life > OU_WINDOW else f"{half_life:.0f}"


def rival(a) -> str:
    """What the record is measured against, in words."""
    return f"the usual move in {friendly(a.config.benchmark if a.on_returns else a.config.target)}"


def gap_phrase(a) -> str:
    """'0.9% below' — the gap as a reader says it."""
    actual, fair = a.signal["actual"], a.signal["fair_value"]
    gap = actual - fair
    size = f"{abs(gap / fair):.1%}" if abs(fair) > 1e-9 else f"{abs(gap):.2f}"
    if float(size.rstrip("%")) == 0:
        return "level with"
    return f"{size} {'below' if gap < 0 else 'above'}"


def record_sentence(a) -> str:
    """What the record says about both signals, in one sentence."""
    works = reliable_signals(a.performance)
    if works:
        listed = " and ".join(f"{side.upper()} over {h} sessions" for side, h in works)
        return f"The record supports {listed}, against {rival(a)}."
    wrong = [side.upper() for side in ("buy", "sell") if side_verdict(a.performance, side)[0] == "CONTRARY"]
    if wrong:
        return (f"What followed past {' and '.join(wrong)} signals was reliably the opposite of what they say, so this is a "
                f"gauge of valuation, not a trade.")
    return (f"What followed past BUY and SELL signals cannot be told from {rival(a)}, so this is a gauge of valuation, "
            f"not a trade.")


def _record(a, call: str) -> tuple[dict, dict]:
    """The card's right-hand corner: how far the record supports acting on this call."""
    if call == "HOLD":
        return ({"tier": "norecord", "chip": f"NO SIGNAL · NEEDS ±{CONVICTION_WEAK}"},
                {"level": "norecord", "label": "NOTHING TO ACT ON",
                 "prose": "conviction is between the two signal lines"})
    side = call.lower()
    verdict, h = side_verdict(a.performance, side)
    row, tier = a.performance[h][side], _TIER[verdict]
    n = row["episodes"]
    chip = f"{n} PAST EPISODE{'S' * (n != 1)}"
    if verdict != "TOO FEW":
        chip += f" · {fmt.signed(row['excess'])} PTS OVER {h} SESSIONS"
    label, prose = {
        "RELIABLE": ("RECORD SUPPORTS IT", f"what followed past {call} signals was reliably better than {rival(a)}"
                     if call == "BUY" else f"what followed past {call} signals was reliably worse than {rival(a)}"),
        "CONTRARY": ("RECORD IS AGAINST IT", f"what followed past {call} signals was reliably the opposite of what they say"),
        "UNPROVEN": ("UNPROVEN", f"what followed past {call} signals cannot be told from {rival(a)}"),
        "TOO FEW": ("TOO FEW CASES", f"too few past {call} signals to judge"),
    }[verdict]
    return {"tier": tier, "chip": chip}, {"level": tier, "label": label, "prose": prose}


def build_read(a) -> dict:
    """``a`` is an ``aarambh.analysis.Analysis``."""
    ts, s = a.ts, a.signal
    call, score, name = s["signal"], s["conviction_score"], friendly(a.config.target)
    since = fmt.when(ts.index[0], "%b %Y") if a.dated else "the first row"
    n = len(lookbacks(ts))
    cheap, dear = (round(s[k] / 100 * n) for k in ("oversold_breadth", "overbought_breadth"))

    gap, gap_pos = float(s["residual"]), position(ts["Residual"])
    size = ts["Residual"].abs()
    before = float(ts["Residual"].iloc[-6]) if len(ts) > 5 else float("nan")
    moved = "Widening" if abs(gap) > abs(before) else "Narrowing" if np.isfinite(before) else "Too new to say"
    to_buy, to_sell = distance_to(score)
    spread, usual = float(s["model_spread"]), a.stats["avg_model_spread"]
    z = float(s["avg_z"])

    evidence = [
        {"title": "Gap", "value": gap_pos, "tone": _tone(z, Z_THRESHOLD),
         "label": f"{fmt.signed(gap)} · {'Level' if gap_phrase(a) == 'level with' else 'Below' if gap < 0 else 'Above'}",
         "detail": f"{gap_phrase(a)} fair value · {rank_phrase(gap_pos)} since {since}"},
        {"title": "Lookbacks", "value": position(ts["AvgZ"]),
         "tone": "supports" if cheap > dear else "against" if dear > cheap else "neutral",
         "label": f"Average {fmt.near(z, (Z_THRESHOLD,))}σ",
         "detail": f"unusually cheap on {cheap} of {n} · unusually expensive on {dear} of {n}"},
        {"title": "Conviction", "value": position(ts["ConvictionBounded"]), "tone": _tone(score, CONVICTION_WEAK),
         "label": f"{fmt.near(score, LINES, 0)} · {call.title()}",
         "detail": (f"{fmt.points(to_buy)} above the BUY line · {fmt.points(to_sell)} below the SELL line" if call == "HOLD"
                    else f"{fmt.points(abs(score) - CONVICTION_WEAK)} beyond the {call} line · {s['strength'].lower()} signal")},
        {"title": "Direction", "value": position(size), "tone": "neutral",
         "label": moved,
         "detail": f"the gap was {fmt.signed(before)} five sessions ago" if np.isfinite(before) else "fewer than six sessions"},
        {"title": "Model agreement", "value": position(ts["ModelSpread"]), "tone": "neutral",
         "label": f"Spread {spread:.2f}",
         "detail": f"between the four models · on average {usual:.2f}"},
    ]

    found = [f"{k} of {n} lookbacks find{'s' * (k == 1)} it unusually {word}"
             for k, word in ((cheap, "cheap"), (dear, "expensive")) if k]
    unusual = f"Beside its recent past, {' and '.join(found)}" if found else f"None of the {n} lookbacks finds that unusual"
    trust, action = _record(a, call)
    seen = [word for word, key in (("bullish", "has_bullish_div"), ("bearish", "has_bearish_div")) if s[key]]

    return {
        "eyebrow": f"{name} · fair value read",
        "signal": call,
        "signal_class": _CLASS.get(call, "hold"),
        "headline": f"{name} is {gap_phrase(a)} the {s['fair_value']:,.2f} its predictors imply. {unusual}.",
        "limit": record_sentence(a),
        "evidence": evidence,
        "risk": None,
        "note": (" ".join(f"A {word} divergence was confirmed in the last {DIVERGENCE_RECENT_ROWS} sessions: {name} made a "
                          f"{'lower low' if word == 'bullish' else 'higher high'} and the gap did not." for word in seen)
                 or None),
        "caveat": (None if a.on_returns else
                   f"No benchmark is selected, so the record measures moves in {name}, which are not returns."),
        "trust": trust,
        "action": action,
        "foot": f"Bars place each reading in its own history since {since}. Evidence is shown, not added into a score.",
    }
