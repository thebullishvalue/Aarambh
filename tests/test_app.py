"""App-flow tests: one analysis per configuration, however often the script reruns.

Streamlit restarts the script on every interaction. These drive the real app through
its test harness and count engine runs.
"""
from __future__ import annotations

import io
import os
import sys
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["GOOGLE_SHEET_URL"] = ""

from aarambh.jobs import AnalysisJob, JobRegistry

SHEET = "https://docs.google.com/spreadsheets/d/test-sheet/edit"
# The harness reads a single-choice segmented control as a list of characters.
ButtonGroup.indices = property(
    lambda self: [self.options.index(self.format_func(v))
                  for v in ([self.value] if isinstance(self.value, str) else self.value)]
)
ENGINE_RUN = "FAIR VALUE ANALYSIS"


def _sheet() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 260
    price = 20000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.008))
    pe = price / 1000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.001))
    return pd.DataFrame({
        "DATE": pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=n).strftime("%d/%m/%Y"),
        "NIFTY50_PE": pe, "NIFTY": price,
        "NIFTY50_EY": [f"{100 / v:.4f}%" for v in pe],
        "IN10Y": 7 + np.cumsum(rng.standard_normal(n) * 0.02),
        "AD_RATIO": 1 + rng.standard_normal(n) * 0.1,
    })


@pytest.fixture
def app(monkeypatch, capsys):
    import streamlit as st

    sheet = _sheet().to_csv(index=False).encode()
    fetches = []

    def urlopen(url, timeout=None):
        assert url.startswith("https://docs.google.com") and timeout
        fetches.append(url)
        return io.BytesIO(sheet)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("GOOGLE_SHEET_URL", SHEET)
    st.cache_data.clear()
    st.cache_resource.clear()

    class App:
        def __init__(self):
            self.fetches = fetches
            self.open()

        def open(self):
            self.at = AppTest.from_file(os.path.join(ROOT, "correl.py"), default_timeout=120)
            return self.runs(self.at.run)

        def runs(self, action) -> int:
            capsys.readouterr()
            action()
            assert not self.at.exception, self.at.exception
            return capsys.readouterr().out.count(ENGINE_RUN)

        def click(self, label) -> int:
            button = next(b for b in self.at.button if label in b.label)
            assert not button.disabled
            return self.runs(lambda: button.click().run())

        def select(self, label, value) -> int:
            box = next(s for s in self.at.selectbox if label in s.label)
            return self.runs(lambda: box.select(value).run())

        def page(self) -> str:
            return "\n".join(m.value for m in self.at.markdown)

    return App()


def test_one_run_per_configuration(app):
    assert app.click("Run analysis") == 1
    period = app.at.main.get("button_group")[0]
    assert app.runs(lambda: period.set_value(["1Y"]).run()) == 0, "changing the period must not refit"
    assert app.select("Benchmark", "None") == 0, "a staged change must wait for Run"
    assert app.click("Run →") == 1
    assert app.select("Benchmark", "NIFTY") == 0
    assert app.click("Run →") == 0, "going back to an earlier configuration reuses its result"


def test_refresh_reuses_the_result(app):
    app.click("Run analysis")
    assert app.open() == 0
    assert app.click("Run analysis") == 0, "a new session must reuse the finished analysis"


def test_refresh_data_fetches_and_start_over_clears(app):
    app.click("Run analysis")
    assert app.click("Refresh data") == 0, "an unchanged sheet reuses its result"
    assert len(app.fetches) == 2
    assert app.click("Start over") == 0 and "Run analysis" in app.page(), "back to the opening page"
    assert app.click("Run analysis") == 0


def test_target_change_waits_for_run(app):
    app.click("Run analysis")
    assert app.select("Target", "AD_RATIO") == 0
    assert app.click("Run →") == 1


def test_circular_predictor_blocks_the_run(app):
    app.click("Run analysis")
    features = app.at.multiselect[0]
    assert app.runs(lambda: features.set_value(["IN10Y", "NIFTY50_EY"]).run()) == 0
    assert app.click("Run →") == 0
    assert "NIFTY50_EY" in app.page() and "cannot be analysed" in app.page()


def test_header_states_the_numbers_and_the_evidence(app):
    """The first thing on screen must be the reading, its inputs, and how far to trust it."""
    app.click("Run analysis")
    page, last = app.page(), _sheet()["NIFTY50_PE"].iloc[-1]
    assert f"{last:,.2f}" in page and "its predictors imply" in page and "hero-card" in page
    for reading in ("Gap", "Lookbacks", "Conviction", "Direction", "Model agreement"):
        assert reading in page
    assert "Record" in page and "gauge of valuation" in page


def test_works_without_dates_or_benchmark(app):
    app.click("Run analysis")
    app.select("Date", "None")
    app.select("Benchmark", "None")
    assert app.click("Run →") == 1
    assert "No benchmark" in app.page() and "UNDATED" in app.page()


def test_failed_refresh_keeps_the_last_good_data(app, monkeypatch):
    app.click("Run analysis")

    def down(*_args, **_kwargs):
        raise OSError("sheet <b>offline</b>")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    assert app.click("Refresh data") == 0
    assert "Refresh failed" in app.page() and "hero-card" in app.page() and "<b>offline" not in app.page()


def test_failed_first_fetch_is_explained_and_not_cached(app, monkeypatch):
    working = urllib.request.urlopen

    def down(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    assert app.click("Run analysis") == 0
    assert "could not be read" in app.page()
    monkeypatch.setattr(urllib.request, "urlopen", working)
    assert app.click("Run analysis") == 1, "the failure must not be remembered"


def test_the_configured_link_is_never_shown(app):
    assert SHEET not in app.page() and not app.at.text_input
    app.click("Run analysis")
    assert SHEET not in app.page()


class TestJobRegistry:
    def test_concurrent_requests_share_one_run(self):
        registry, gate, calls = JobRegistry(), threading.Event(), []

        def run(report):
            calls.append(1)
            report(0.5, "half")
            gate.wait(5)
            return "done"

        first = registry.submit("k", run)
        second = registry.submit("k", run)  # a rerun while the first is still going
        assert first is second and not first.future.done()
        gate.set()
        assert first.future.result(5) == "done" and calls == [1]

    def test_progress_is_monotonic(self):
        job = AnalysisJob()
        for fraction in (0.4, 0.2, 1.7):
            job.report(fraction, "")
        assert job.progress[0] == 1.0
        job.report(0.1, "")
        assert job.progress[0] == 1.0

    def test_failure_is_retried_and_cache_is_bounded(self):
        registry = JobRegistry(max_jobs=2)

        def boom(_report):
            raise ValueError("bad")

        failed = registry.submit("k", boom)
        assert isinstance(failed.future.exception(5), ValueError)
        assert registry.submit("k", lambda _r: 1).future.result(5) == 1
        for key in "abcd":
            registry.submit(key, lambda _r: 1).future.result(5)
        assert len(registry._jobs) == 2
