"""
NSE's trading days: Monday to Friday, less the exchange's holidays (``nse_holidays.csv``).

The list is Nishkarsh's (its ``data/nse_holidays.csv``, which a scheduled job there keeps from NSE's
circular and archive), copied here; it runs to the end of 2027. A year it does not cover counts every
weekday, so an old list can only overstate how far behind the data is.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["HOLIDAYS_CSV", "SESSION_FINAL_IST", "nse_holidays", "sessions_between", "last_closed_day"]

HOLIDAYS_CSV = Path(__file__).with_name("nse_holidays.csv")
#: NSE closes at 15:30 IST; the closing session and the feeds' delay follow.
SESSION_FINAL_IST = pd.Timedelta(hours=16)


@lru_cache(maxsize=1)
def nse_holidays() -> np.ndarray:
    """The listed weekday holidays, sorted (``datetime64[D]``); empty when the list is unreadable."""
    try:
        d = pd.to_datetime(pd.read_csv(HOLIDAYS_CSV)["date"], format="%Y-%m-%d")
        return np.unique(d.to_numpy().astype("datetime64[D]"))
    except (OSError, KeyError, ValueError):
        return np.array([], dtype="datetime64[D]")


def sessions_between(after, through) -> int:
    """Trading days later than ``after``, up to and including ``through`` (0 when none)."""
    a, t = pd.Timestamp(after).date(), pd.Timestamp(through).date()
    if t <= a:
        return 0
    return int(np.busday_count(np.datetime64(a) + 1, np.datetime64(t) + 1, holidays=nse_holidays()))


def last_closed_day(now=None) -> date:
    """The latest calendar day whose session, if it had one, is over: today from 16:00 IST,
    yesterday before that."""
    t = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Kolkata").tz_localize(None)
    return (t if t - t.normalize() >= SESSION_FINAL_IST else t - pd.Timedelta(days=1)).date()
