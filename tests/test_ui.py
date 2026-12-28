"""The interface: every page renders in every state, and the read says what the engine found."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["GOOGLE_SHEET_URL"] = ""

import correl
from aarambh.analysis import Config, build_analysis, judge, lookback_state, prepare, run_engine
from ui import charts
from ui import format as fmt
from ui.tabs import tab_data, tab_engine, tab_lookbacks, tab_method, tab_model, tab_record
from ui.verdict import build_read, record_word


def _frame(n: int = 420, dated: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    price = 20000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.009))
    df = pd.DataFrame({
        "PE": price / 1000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.002)), "NIFTY": price,
        "IN10Y": 7 + np.cumsum(rng.standard_normal(n) * 0.02), "AD_RATIO": 1 + rng.standard_normal(n) * 0.1})
    if dated:
        df.insert(0, "DATE", pd.bdate_range(end="2026-12-24", periods=n).strftime("%d/%m/%Y"))
    return df


def _analysis(dated: bool = True, benchmark: str | None = "NIFTY", n: int = 420):
    config = Config(target="PE", date="DATE" if dated else None, benchmark=benchmark, features=("IN10Y", "AD_RATIO"))
    prepared = prepare(_frame(n, dated), config)
    return build_analysis(prepared, run_engine(prepared, lambda *_: None))


@pytest.fixture(scope="module", params=["dated", "undated", "short"])
def a(request):
    return {"dated": lambda: _analysis(), "undated": lambda: _analysis(False, None),
            "short": lambda: _analysis(n=90)}[request.param]()


def test_every_page_renders_at_every_window(a):
    for tf in ("1M", "6M", "YTD", "MAX"):
        view = correl.window_view(a, tf)
        assert len(view) >= 2
        tab_engine.render(a, view, tf)
        tab_lookbacks.render(a, view, tf)
        tab_data.render(a, view, tf, "File · 420 rows")
    tab_record.render(a)
    tab_model.render(a)
    tab_method.render(a)


def test_the_read_matches_the_engine(a):
    read = build_read(a)
    assert read["signal"] == a.signal["signal"]
    assert f"{a.signal['fair_value']:,.2f}" in read["headline"]
    assert ("below" if a.signal["residual"] < 0 else "above") in read["headline"] or "level with" in read["headline"]
    titles = [row["title"] for row in read["evidence"]]
    assert titles == ["Gap", "Lookbacks", "Conviction", "Direction", "Model agreement"]
    assert all(0 <= row["value"] <= 1 for row in read["evidence"])
    assert (read["caveat"] is None) == a.on_returns
    assert record_word(a) in tab_record.VERDICT.values()


@pytest.mark.parametrize("call, score, css", [("BUY", -47.0, "buy"), ("SELL", 47.0, "sell"), ("HOLD", 0.0, "hold")])
def test_each_call_reads_as_itself(call, score, css):
    a = _analysis()
    a.signal.update(signal=call, conviction_score=score)
    read = build_read(a)
    assert read["signal_class"] == css
    if call == "HOLD":
        assert read["trust"]["tier"] == "norecord"
    else:
        assert "PAST EPISODE" in read["trust"]["chip"]
    assert len(tab_engine.watch(a)) == 2


def test_lookback_states_use_the_engines_thresholds():
    assert [lookback_state(z) for z in (-1.0, -0.99, 1.0, 1.01)] == ["CHEAP", "NORMAL", "NORMAL", "EXPENSIVE"]


def test_unreliable_records_are_never_called_reliable():
    base = {"count": 100, "episodes": 30, "excess": 1.4, "p_value": 0.04}
    assert judge(base | {"p_adjusted": 0.29}) == "UNPROVEN"
    assert judge(base | {"p_adjusted": 0.01}) == "RELIABLE"
    assert judge(base | {"p_adjusted": 0.01, "excess": -1.4}) == "CONTRARY"


def test_gap_bars_are_green_when_cheap():
    a = _analysis()
    fig = charts.fair_value_stack(a.ts, "PE", {})
    bars = next(t for t in fig.data if t.type == "bar")
    colours = {np.sign(v): c for v, c in zip(a.ts["Residual"], bars.marker.color, strict=True) if v}
    assert colours[-1] == charts.chart_rgba("emerald", 0.75) and colours[1] == charts.chart_rgba("rose", 0.75)


def test_progress_only_moves_forward_through_the_phases():
    points = [correl.progress_point(f, "x · y")[0] for f in (0.0, 0.3, 0.95, 0.96, 0.98, 1.0)]
    assert points == sorted(points) and points[0] >= 10 and points[-1] == 100


def test_notices_escape_names_from_the_sheet():
    df = _frame().rename(columns={"PE": "<b>PE</b>"})
    prepared = prepare(df, Config(target="<b>PE</b>", date="DATE", benchmark=None, features=("IN10Y",)))
    a = build_analysis(prepared, run_engine(prepared, lambda *_: None))
    notices = correl.notices_for(a, pd.Timestamp("2027-01-10").date())
    assert {"Older data", "No benchmark"} <= {n["title"] for n in notices}
    assert all("<b>" not in n["body"] for n in notices)


def test_notices_say_what_was_rescaled_and_what_stopped():
    df = _frame()
    df["PB"] = df["NIFTY"] / 5000
    df.loc[:200, "PB"] *= 1.3
    df.loc[df.index[-9:], "IN10Y"] = np.nan
    prepared = prepare(df, Config(target="PE", date="DATE", benchmark="NIFTY", features=("IN10Y", "PB")))
    bodies = {n["title"]: n["body"] for n in correl.notices_for(
        build_analysis(prepared, run_engine(prepared, lambda *_: None)), pd.Timestamp("2026-12-24").date())}
    assert "PB on" in bodies["Rescaled history"] and "(9 sessions)" in bodies["Predictors not updated"]


def test_the_tape_leaves_off_what_the_sheet_stopped_keeping():
    df = _frame().assign(INDIAVIX=15.0)
    df.loc[df.index[-9:], "INDIAVIX"] = np.nan
    assert "INDIA VIX" not in correl.tape_frame(df, Config("PE", "DATE", "NIFTY", ("IN10Y",)))


def test_the_tape_shows_a_blank_cell_as_the_last_move_not_as_no_change():
    df = _frame().assign(INDIAVIX=15.0)
    df.loc[df.index[-3:], "INDIAVIX"] = [16.0, 20.0, np.nan]
    tape = correl.tape_frame(df, Config("PE", "DATE", "NIFTY", ("IN10Y",)))
    shown = [tape[c].tolist() for c in tape]
    assert [16.0, 20.0] in shown and df["NIFTY"].tail(2).tolist() in shown


def test_the_model_page_says_which_side_closes_the_gap():
    words = tab_model.closing_words
    for who, start in (("fair", "Mostly fair value"), ("target", "Mostly PE"), ("neither", "Neither"),
                       ("varies", "It varies"), ("", "Too little")):
        assert words(who, "PE").startswith(start)


def _notices(df, today="2026-12-24"):
    config = Config(target="PE", date="DATE", benchmark="NIFTY", features=("IN10Y",))
    prepared = prepare(df, config)
    return {n["title"]: n for n in correl.notices_for(
        build_analysis(prepared, run_engine(prepared, lambda *_: None)), pd.Timestamp(today).date())}


def test_a_date_in_the_future_is_left_out_and_named():
    df = _frame()
    df.loc[300, "DATE"] = "05/01/2099"
    assert "05/01/2099" in _notices(df)["A date in the future"]["body"]


def test_a_mistyped_index_close_is_named_and_nothing_else_is_blamed():
    df = _frame()
    df.loc[300, "NIFTY"] /= 10
    n = _notices(df)
    assert "NIFTY 50 on" in n["A benchmark value out of line"]["body"]
    assert "A value out of line" not in n and "Rescaled history" not in n


def test_a_mistyped_value_is_told_from_a_change_of_definition():
    df = _frame()
    df.loc[:200, "PE"] *= 1.3
    df.loc[300, "PE"] /= 10
    n = _notices(df)
    assert fmt.when(pd.to_datetime(df["DATE"][300], dayfirst=True)) in n["A value out of line"]["body"]
    assert n["Rescaled history"]["kind"] == "info" and n["Rescaled history"]["body"].count(" 20") == 1
    df = _frame()
    df.loc[df.index[-1], "PE"] *= 1.4
    assert _notices(df)["Rescaled history"]["kind"] == "warning"


def test_a_half_life_beyond_its_window_is_not_given_as_a_time():
    a = _analysis()
    a.signal["ou_half_life"] = 692.8
    said = " ".join(tab_engine.reading(a)) + str(tab_model.quality_cards(a)) + str(tab_model.gap_rows(a))
    assert "693" not in said and "no measurable tendency" in said and "over 252 sessions" in said
    a.signal["ou_half_life"] = 9.2
    assert "**9 sessions**" in " ".join(tab_engine.reading(a))


def test_a_long_weekend_is_not_older_data():
    assert "Older data" not in _notices(_frame(), "2026-12-25") and "Older data" in _notices(_frame(), "2027-01-10")
