"""
Arthagati — financial display formatting.

One place decides how a number reaches the screen. Before this module the
same quantity appeared as ``{:.2f}``, ``{:+.1f}`` and ``{:,.0f}`` in three
different views, and a missing value rendered as ``0.00``, ``nan`` or an
empty cell depending on which f-string it passed through.

Rules encoded here:

* signed quantities always carry their sign — ``+1.24``, ``-0.86``
* precision follows the quantity, not the caller
* missing is an em dash, never a blank and never a zero
* large counts abbreviate only above a threshold where the digits stop
  being readable, and never inside a column that must be compared
* percentages carry the unit; correlations and z-scores do not
"""

from __future__ import annotations

import math
from datetime import date, datetime

import pandas as pd

DASH = "—"


def _isnull(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def num(v, dp: int = 2, signed: bool = False) -> str:
    """A plain decimal. ``signed`` forces an explicit + on positives."""
    if _isnull(v):
        return DASH
    return f"{float(v):{'+' if signed else ''}.{dp}f}"


def signed(v, dp: int = 2) -> str:
    """A change as a table shows it: ``+1.23`` or ``−0.64`` (a typographic minus, the width of a
    plus); a value that rounds to zero carries no sign, and a missing one is a dash."""
    if _isnull(v):
        return DASH
    s = f"{float(v):+,.{dp}f}"
    if float(s.replace(",", "")) == 0:
        return f"{0:.{dp}f}"
    return s.replace("-", "−")


def near(v, limits, dp: int = 2) -> str:
    """``signed``, with the decimals that show which side of a limit it stands: a conviction of −19.7 is a HOLD
    and −20.3 a BUY, and both printed as −20."""
    if _isnull(v):
        return DASH
    for d in range(dp, dp + 4):
        if not any(round(abs(float(v)), d) == limit != abs(float(v)) for limit in limits):
            break
    return signed(v, d)


def points(v) -> str:
    """A distance to a line, never "0" while there is one."""
    v = abs(float(v))
    return f"{v:.0f}" if v >= 1 else f"{v:.1f}" if v >= 0.05 else "less than 0.1"


def pct(v, dp: int = 1, signed: bool = True) -> str:
    """A percentage that already arrives in percent units (12.4 → +12.4%)."""
    if _isnull(v):
        return DASH
    return f"{float(v):{'+' if signed else ''}.{dp}f}%"


def ratio_pct(v, dp: int = 1) -> str:
    """A 0–1 fraction rendered as a percentage (0.834 → 83.4%)."""
    if _isnull(v):
        return DASH
    return f"{float(v) * 100:.{dp}f}%"


def price(v, dp: int = 0) -> str:
    """An index level or price — grouped, fixed precision, never abbreviated.

    Levels are compared against each other down the column, so 21,732 stays
    21,732; it does not become 21.7K.
    """
    if _isnull(v):
        return DASH
    return f"{float(v):,.{dp}f}"


def compact(v, dp: int = 1) -> str:
    """Abbreviate a magnitude for a KPI slot where the column is one cell wide."""
    if _isnull(v):
        return DASH
    n = float(v)
    sign = "-" if n < 0 else ""
    n = abs(n)
    for cutoff, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= cutoff:
            return f"{sign}{n / cutoff:.{dp}f}{suffix}"
    return f"{sign}{n:,.0f}"


def rho(v, dp: int = 3) -> str:
    """A correlation or Spearman rho — signed, three places, unitless."""
    return num(v, dp, signed=True)


def pvalue(v) -> str:
    """A p-value. Below the resolution of the permutation grid, say so; beside the limit, show which side."""
    if _isnull(v):
        return DASH
    p = float(v)
    return "< 0.001" if p < 0.001 else near(p, (0.05,), 3).lstrip("+")


def days(v) -> str:
    if _isnull(v):
        return DASH
    return f"{float(v):.0f}d"


def when(v, fmt: str = "%d %b %Y") -> str:
    """A date. Unambiguous by construction — day, abbreviated month, year."""
    if _isnull(v):
        return DASH
    if isinstance(v, (datetime, date, pd.Timestamp)):
        return v.strftime(fmt)
    return str(v)


def tone_of(v, invert: bool = False) -> str:
    """Semantic tone for a signed number: ``pos`` / ``neg`` / ``""``.

    ``invert`` is for quantities where up is bad — a spread that reads
    overbought, a drawdown, an error rate.
    """
    if _isnull(v):
        return ""
    n = float(v)
    if n == 0:
        return ""
    up = "neg" if invert else "pos"
    dn = "pos" if invert else "neg"
    return up if n > 0 else dn


#: Closed sessions without a new row after which the data is called stale, on the badge and in the notice alike.
STALE_AFTER = 3


def age_label(sessions_behind: int) -> tuple[str, str]:
    """Data freshness → (label, tone). Stale data is labelled, never hidden.

    Counted in NSE sessions that are over since the data's date (``ui.market_days``): in calendar days,
    Thursday's close read "T-3" on a Sunday after a holiday, with nothing newer to be had."""
    if sessions_behind <= 0:
        return "CURRENT", "pos"
    if sessions_behind <= STALE_AFTER:
        return f"T-{sessions_behind}", "info"
    if sessions_behind <= 10:
        return f"STALE {sessions_behind}D", "warn"
    return f"STALE {sessions_behind}D", "neg"
