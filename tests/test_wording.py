"""4.7.0: every line stands in a box, and the page says what the code does."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_ui import _analysis, _frame

import correl
from aarambh.analysis import Config, InputError, prepare
from aarambh.engine import CONVICTION_WEAK, classify_conviction
from ui import charts
from ui import format as fmt
from ui.tabs import tab_engine, tab_lookbacks, tab_method, tab_model, tab_record
from ui.verdict import LINES, build_read, gap_phrase, position, rank_phrase, record_sentence

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "correl.py", ROOT / "ui/verdict.py", ROOT / "ui/charts.py", ROOT / "aarambh/analysis.py",
         *sorted((ROOT / "ui/tabs").glob("*.py"))]


def said(path: Path) -> list[str]:
    """Every string in the code that is not a docstring, an f-string's fixed parts included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


BANNED = re.compile(r"\|r\||\b(gap|values?|imply|models) today\b|\bZ-score|z-scores?\b|Average Z\b|Yardstick|"
                    r"Not beyond chance|[Tt]wo weeks|hourly cache|beaten holding|package is not installed")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_no_code_or_short_form_reaches_the_page(path):
    found = [s for s in said(path) if BANNED.search(s)]
    assert not found, found


def test_the_scan_can_fail(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('"""Average Z in a docstring is not shown."""\nx = 3\ny = f"Average Z is {x}"\n', encoding="utf-8")
    assert [s for s in said(bad) if BANNED.search(s)] == ["Average Z is "]


def test_no_note_is_drawn_on_the_bare_page():
    calls = [p.name for p in FILES if "tabs" in str(p) and "render_note(" in p.read_text(encoding="utf-8")]
    assert not calls, calls


def test_every_input_has_a_help_text():
    tree = ast.parse((ROOT / "correl.py").read_text(encoding="utf-8"))
    inputs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr in {"selectbox", "multiselect", "text_input", "file_uploader"}]
    assert len(inputs) == 7 and all("help" in {k.arg for k in n.keywords} for n in inputs)


@pytest.mark.parametrize("score", [-60.3, -40.2, -20.4, -20.001, -19.7, -3.0, 19.96, 20.3, 39.8, 60.4])
def test_a_conviction_is_printed_on_its_own_side_of_every_line(score):
    shown = float(fmt.near(score, LINES, 0).replace("−", "-"))
    assert classify_conviction(shown)[:2] == classify_conviction(score)[:2]


def test_a_figure_away_from_its_line_keeps_its_places():
    assert fmt.near(1.463, LINES, 0) == "+1" and fmt.near(-20.0, LINES, 0) == "−20"
    assert fmt.near(-0.996, (1,)) == "−0.996" and fmt.pvalue(0.04996) == "0.04996" and fmt.pvalue(0.05) == "0.050"
    assert (fmt.points(0.3), fmt.points(21.4), fmt.points(0.01)) == ("0.3", "21", "less than 0.1")


def _at(a, i: int):
    """``a`` as it stood at row ``i``: the same record, that session's reading."""
    from dataclasses import replace
    ts = a.ts.iloc[:i + 1]
    row = ts.iloc[-1]
    call, strength, *_ = classify_conviction(row["ConvictionBounded"])
    signal = {**a.signal, "signal": call, "strength": strength, "conviction_score": float(row["ConvictionBounded"]),
              "residual": row["Residual"], "fair_value": row["FairValue"], "actual": row["Actual"], "avg_z": row["AvgZ"],
              "oversold_breadth": row["OversoldBreadth"], "overbought_breadth": row["OverboughtBreadth"],
              "model_spread": row["ModelSpread"]}
    return replace(a, ts=ts, signal=signal)


@pytest.fixture(scope="module")
def a():
    return _analysis()


def test_the_sentences_are_true_on_every_session(a):
    calls = set()
    for i in range(3, len(a.ts)):
        if not np.isfinite(a.ts[["FairValue", "AvgZ"]].iloc[i]).all():
            continue
        past = _at(a, i)
        read, gap = build_read(past), past.signal["residual"]
        calls.add(read["signal"])
        said_side = gap_phrase(past)
        assert said_side == "level with" or ("below" in said_side) == (gap < 0)
        assert "0.0% " not in read["headline"] and "nan" not in str(read).lower()
        words = " ".join(tab_engine.reading(past) + tab_engine.watch(past))
        assert "nan" not in words and " 0 points" not in words
        if read["signal"] != "HOLD":
            shown = float(re.search(r"conviction of \*\*(.\d[\d.]*)\*\*", words)[1].replace("−", "-"))
            assert abs(shown) > CONVICTION_WEAK
    assert {"HOLD"} < calls, "the replay met a signal as well as none"


def test_a_ranking_is_never_the_0th_or_the_100th():
    s = pd.Series([*range(1000)], dtype=float)
    assert rank_phrase(position(pd.concat([s, pd.Series([0.5])]))) == "1st percentile"
    assert rank_phrase(0.999) == "99th percentile" and rank_phrase(0.0) == "lowest reading"


def test_the_record_is_worded_for_the_side_it_is_about(a):
    for side, word in (("buy", "better"), ("sell", "worse")):
        b = _analysis()
        b.signal.update(signal=side.upper(), conviction_score=-47.0 if side == "buy" else 47.0)
        for h in b.performance:
            b.performance[h][side].update(count=50, episodes=9, excess=1.2, p_adjusted=0.01)
        assert f"reliably {word} than the usual move in NIFTY 50" in build_read(b)["action"]["prose"]
        for h in b.performance:
            b.performance[h][side].update(excess=-1.2)
        assert "reliably the opposite" in build_read(b)["action"]["prose"]
        assert f"past {side.upper()} signals was reliably the opposite" in record_sentence(b)


def test_one_verdict_has_one_name(a):
    from ui.verdict import record_word
    assert record_word(a) in tab_record.VERDICT.values()


def test_the_age_notice_and_the_badge_agree(a):
    from ui.market_days import sessions_between
    for day in pd.date_range("2026-12-25", "2027-01-20"):
        told = "Older data" in {n["title"] for n in correl.notices_for(a, day.date())}
        assert told == fmt.age_label(sessions_between(a.asof, day.date()))[0].startswith("STALE")


@pytest.mark.parametrize("error, word", [
    ("empty response | HTTP Error 401: Unauthorized", "Share it"), ("<urlopen error timed out>", "could not be reached"),
    ("HTTP Error 404: Not Found", "no sheet"), ("Error tokenizing data. C error: line 3", "read as a table")])
def test_an_error_is_told_in_plain_words(error, word):
    shown = correl.source_problem(ValueError(error))
    assert word in shown and "rror" not in shown
    assert correl.source_problem(InputError("The data needs two columns.")) == "The data needs two columns."


def test_a_circular_predictor_is_named_with_what_to_do():
    df = _frame().assign(COPY=lambda d: d["PE"] * 2)
    with pytest.raises(InputError, match="correlation 1.000.*Take it out"):
        prepare(df, Config("PE", "DATE", "NIFTY", ("IN10Y", "COPY")))


def test_the_open_week_does_not_name_a_day_that_has_not_come():
    from types import SimpleNamespace
    days = pd.bdate_range(end="2026-12-28", periods=60)                     # a Monday
    ts = pd.DataFrame({"Z_5": np.linspace(-2, 2, 60)}, index=days)
    frame = tab_lookbacks.heatmap_frame(SimpleNamespace(ts=ts, dated=True), ts)
    ends = charts.lookback_heatmap(frame, True, days[-1]).data[0].customdata[0]
    assert ends[-1] == "28 Dec 2026" and ends[-2] == "25 Dec 2026"


def test_the_method_page_gives_the_engines_own_limits():
    from aarambh.data import SPIKE_LIMIT
    from aarambh.engine import PERFORMANCE_BURN_IN
    said_all = " ".join(rule for part in (tab_method.DATA, tab_method.SIGNAL, tab_method.RECORD) for _, rule, *_ in part)
    for limit in (f"{SPIKE_LIMIT:.0%}", f"first {PERFORMANCE_BURN_IN} sessions"):
        assert limit in said_all
    assert "{" not in said_all


def test_neither_side_named_when_neither_did_most_of_the_closing():
    assert "neither PE nor fair value" in tab_model.closing_words("varies", "PE")
