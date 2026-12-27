"""The header's age counts NSE sessions, not calendar days."""

import pandas as pd

from ui import format as fmt
from ui.market_days import last_closed_day, nse_holidays, sessions_between


def test_a_weekend_and_a_holiday_are_not_days_behind():
    assert len(nse_holidays()) > 100
    # Thursday 24 Dec 2026, read on the Sunday after Christmas: nothing newer exists
    assert sessions_between("2026-12-24", "2026-12-27") == 0
    assert fmt.age_label(sessions_between("2026-12-24", "2026-12-27")) == ("CURRENT", "pos")
    # a day counts once its session is over
    assert str(last_closed_day(pd.Timestamp("2026-12-28 11:00", tz="Asia/Kolkata"))) == "2026-12-27"
    assert fmt.age_label(sessions_between("2026-12-24", last_closed_day(pd.Timestamp("2026-12-28 17:00", tz="Asia/Kolkata"))))[0] == "T-1"


def test_old_data_is_stale():
    assert fmt.age_label(4) == ("STALE 4D", "warn") and fmt.age_label(11)[1] == "neg"
