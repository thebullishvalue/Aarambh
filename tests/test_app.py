"""App-flow tests: one analysis per configuration, however often the script reruns.

Streamlit restarts the script on every interaction. These drive the real app through
its test harness and count engine runs.
"""
from __future__ import annotations

import os
import sys
import threading

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["GOOGLE_SHEET_URL"] = ""

import correl  # noqa: E402

SHEET = "https://docs.google.com/spreadsheets/d/test-sheet/edit"
# The harness reads a single-choice segmented control as a list of characters.
ButtonGroup.indices = property(
    lambda self: [self.options.index(self.format_func(v))
                  for v in ([self.value] if isinstance(self.value, str) else self.value)]
)
ENGINE_RUN = "Fair Value Breadth Engine"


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

    sheet, real_read = _sheet(), pd.read_csv
    fetches = []

    def read_csv(source, *args, **kwargs):
        if str(source).startswith("https://docs.google.com"):
            fetches.append(source)
            return sheet.copy()
        return real_read(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", read_csv)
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

        def labels(self):
            return [b.label for b in self.at.button]

    return App()


def test_one_run_per_configuration(app):
    assert app.click("Run Analysis") == 1
    period = app.at.main.get("button_group")[0]
    assert app.runs(lambda: period.set_value(["6M"]).run()) == 0, "changing the period must not refit"
    assert app.select("Benchmark", "None") == 0, "a staged change must wait for Apply"
    assert app.click("Apply") == 1
    assert app.select("Benchmark", "NIFTY") == 0
    assert app.click("Apply") == 0, "going back to an earlier configuration reuses its result"


def test_refresh_reuses_the_result(app):
    app.click("Run Analysis")
    assert app.open() == 0
    assert app.click("Run Analysis") == 0, "a new session must reuse the finished analysis"


def test_reset_fetches_fresh_data(app):
    app.click("Run Analysis")
    app.click("Reset")
    app.click("Run Analysis")
    assert len(app.fetches) == 2


def test_target_change_waits_for_apply(app):
    app.click("Run Analysis")
    assert app.select("Target", "AD_RATIO") == 0
    assert app.click("Apply") == 1


def test_circular_predictor_blocks_the_run(app):
    app.click("Run Analysis")
    features = app.at.multiselect[0]
    assert app.runs(lambda: features.set_value(["IN10Y", "NIFTY50_EY"]).run()) == 0
    assert app.click("Apply") == 0
    assert any("NIFTY50_EY" in e.value for e in app.at.error)


def test_header_states_the_numbers_and_the_evidence(app):
    """The first thing on screen must be the reading, its inputs, and how far to trust it."""
    app.click("Run Analysis")
    header = next(m.value for m in app.at.markdown if 'class="hero"' in m.value)
    last = _sheet()["NIFTY50_PE"].iloc[-1]
    assert f"{last:,.2f}" in header
    assert "Fair value" in header and "Conviction" in header and "Track record" in header


def test_works_without_dates_or_benchmark(app):
    app.click("Run Analysis")
    app.select("Date", "None")
    app.select("Benchmark", "None")
    assert app.click("Apply") == 1
    assert any("No benchmark" in w.value for w in app.at.warning)


class TestJobRegistry:
    def test_concurrent_requests_share_one_run(self):
        registry, gate, calls = correl.JobRegistry(), threading.Event(), []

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
        job = correl.AnalysisJob()
        for fraction in (0.4, 0.2, 1.7):
            job.report(fraction, "")
        assert job.progress[0] == 1.0
        job.report(0.1, "")
        assert job.progress[0] == 1.0

    def test_failure_is_retried_and_cache_is_bounded(self):
        registry = correl.JobRegistry(max_jobs=2)

        def boom(_report):
            raise ValueError("bad")

        failed = registry.submit("k", boom)
        assert isinstance(failed.future.exception(5), ValueError)
        assert registry.submit("k", lambda _r: 1).future.result(5) == 1
        for key in "abcd":
            registry.submit(key, lambda _r: 1).future.result(5)
        assert len(registry._jobs) == 2
