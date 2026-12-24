"""Regression tests for Aarambh's mathematical primitives and engine.

Each test here corresponds to a defect that shipped to production undetected.
Run with:  pytest tests/ -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("GOOGLE_SHEET_URL", "")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import correl  # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def ar1_series() -> np.ndarray:
    """Autocorrelated residual-like series, the shape the z-scorer really sees."""
    rng = np.random.default_rng(0)
    n = 3000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + rng.standard_normal()
    return x


@pytest.fixture(scope="module")
def iid_series() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.standard_normal(5000)


# ══════════════════════════════════════════════════════════════════════════════
# Conformal z-scores — denominator must be the IQR, not the alpha-level range
# ══════════════════════════════════════════════════════════════════════════════

class TestConformalZScores:
    def test_unit_scale_on_iid_normal(self, iid_series):
        """z should be ~N(0,1) on iid normal input, not shrunk by ~2.9x."""
        z, _, _ = correl.compute_conformal_zscores(iid_series, window=250)
        z = z[np.isfinite(z)]
        assert 0.9 < np.std(z) < 1.15, f"std(z) = {np.std(z):.3f}, expected ~1.0"

    def test_extremes_reachable_at_long_lookbacks(self, ar1_series):
        """|z| > Z_EXTREME must be attainable at 50D and 100D.

        With the alpha-level range as denominator it was 0.00% at both, so
        100% breadth -- the product's whole high-conviction state -- could
        never occur.
        """
        for lb in (50, 100):
            z, _, _ = correl.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            rate = float(np.mean(np.abs(z) > correl.Z_EXTREME))
            assert rate > 0.001, f"{lb}D: |z|>{correl.Z_EXTREME} fires {rate:.4%}"

    def test_lookbacks_comparable_on_iid(self, iid_series):
        """Firing rates must be the same order of magnitude across lookbacks."""
        rates = {}
        for lb in correl.LOOKBACK_WINDOWS:
            z, _, _ = correl.compute_conformal_zscores(iid_series, window=lb)
            z = z[np.isfinite(z)]
            rates[lb] = float(np.mean(np.abs(z) > correl.Z_THRESHOLD))
        spread = max(rates.values()) / max(min(rates.values()), 1e-9)
        assert spread < 2.5, f"firing-rate spread {spread:.1f}x across lookbacks: {rates}"

    def test_lookbacks_comparable_on_autocorrelated(self, ar1_series):
        """The real test: comparability on a persistent series.

        Aggregating five lookbacks into one breadth percentage assumes they are
        in the same units. They were not. With a single window serving as both
        level and scale reference, std(z) ran 5.49 at 5D against 1.12 at 100D --
        five days of a persistent series hold too little independent variation
        to estimate sigma, so the "multi-timeframe" signal was dominated by its
        noisiest member.
        """
        stds = {}
        for lb in correl.LOOKBACK_WINDOWS:
            z, _, _ = correl.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            stds[lb] = float(np.std(z))
        spread = max(stds.values()) / max(min(stds.values()), 1e-9)
        assert spread < 2.5, f"std(z) spread {spread:.1f}x across lookbacks: {stds}"

    def test_extremes_reachable_at_every_lookback(self, ar1_series):
        """No lookback may be structurally unable to reach an extreme."""
        for lb in correl.LOOKBACK_WINDOWS:
            z, _, _ = correl.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            rate = float(np.mean(np.abs(z) > correl.Z_EXTREME))
            assert rate > 0.0005, f"{lb}D: |z|>{correl.Z_EXTREME} fires {rate:.4%}"

    def test_scale_window_is_overridable(self, ar1_series):
        """scale_window=window must recover the coupled single-window behaviour."""
        coupled, _, _ = correl.compute_conformal_zscores(
            ar1_series, window=20, scale_window=20
        )
        decoupled, _, _ = correl.compute_conformal_zscores(ar1_series, window=20)
        assert not np.allclose(
            coupled[np.isfinite(coupled)][:500],
            decoupled[np.isfinite(decoupled)][:500],
        )

    def test_scale_window_excludes_current_point(self, ar1_series):
        """The scale window must also be strictly backward-looking."""
        spiked = ar1_series.copy()
        spiked[1500] = 500.0
        z_base, _, _ = correl.compute_conformal_zscores(ar1_series, window=20)
        z_spiked, _, _ = correl.compute_conformal_zscores(spiked, window=20)
        np.testing.assert_allclose(z_base[:1500], z_spiked[:1500], equal_nan=True)

    def test_no_look_ahead(self):
        """A spike must not affect the z-score of any earlier observation."""
        base = np.ones(300)
        spiked = base.copy()
        spiked[200] = 50.0
        z_base, _, _ = correl.compute_conformal_zscores(base, window=20)
        z_spiked, _, _ = correl.compute_conformal_zscores(spiked, window=20)
        np.testing.assert_allclose(z_base[:200], z_spiked[:200], equal_nan=True)

    def test_conformal_interval_still_alpha_level(self, iid_series):
        """The returned bounds remain the 2.5/97.5 conformal interval."""
        _, lo, hi = correl.compute_conformal_zscores(iid_series, window=500, alpha=0.05)
        valid = np.isfinite(lo) & np.isfinite(hi)
        assert np.all(hi[valid] > lo[valid])
        # ~3.92 sigma wide under normality
        assert 3.0 < float(np.median((hi - lo)[valid])) < 4.8


# ══════════════════════════════════════════════════════════════════════════════
# Leaky integrator — unity steady-state gain, data-responsive bands
# ══════════════════════════════════════════════════════════════════════════════

class TestDriftDiffusionFilter:
    def test_unity_steady_state_gain(self):
        """Constant input c must settle at c, not 1.875c.

        The thresholds (CONVICTION_STRONG = 60, etc.) are expressed on the raw
        0-100 breadth scale, so any gain != 1 silently recalibrates every signal.
        """
        for c in (-80.0, -40.0, 25.0, 60.0):
            obs = np.full(600, c)
            filtered, _, _ = correl.drift_diffusion_filter(obs)
            assert filtered[-1] == pytest.approx(c, rel=1e-3), (
                f"input {c} settled at {filtered[-1]:.2f}"
            )

    def test_documented_recursion(self):
        """Filter must implement s_t = (1-lambda)s_{t-1} + lambda*drift_t."""
        rng = np.random.default_rng(3)
        obs = rng.standard_normal(200) * 30
        filtered, _, _ = correl.drift_diffusion_filter(obs)
        lam, scale = correl.DDM_LEAK_RATE, correl.DDM_DRIFT_SCALE
        expected = filtered[0]
        for i in range(1, len(obs)):
            expected = (1 - lam) * expected + lam * obs[i] * scale
            assert filtered[i] == pytest.approx(expected, abs=1e-9)

    def test_bands_respond_to_dispersion(self):
        """Band width must track how much the raw series fights the smoothed path."""
        calm = np.full(1500, 30.0)
        rng = np.random.default_rng(4)
        noisy = 30.0 + rng.standard_normal(1500) * 40.0

        _, _, var_calm = correl.drift_diffusion_filter(calm)
        _, _, var_noisy = correl.drift_diffusion_filter(noisy)

        tail_calm = float(np.mean(var_calm[-500:]))
        tail_noisy = float(np.mean(var_noisy[-500:]))
        assert tail_noisy > 5 * tail_calm, (
            f"variance barely moved: calm {tail_calm:.3f} vs noisy {tail_noisy:.3f}"
        )

    def test_handles_nan_and_empty(self):
        filtered, _, _ = correl.drift_diffusion_filter(np.array([]))
        assert filtered.size == 0
        obs = np.array([10.0, np.nan, 10.0, np.nan, 10.0])
        filtered, _, var = correl.drift_diffusion_filter(obs)
        assert np.all(np.isfinite(filtered)) and np.all(var > 0)


# ══════════════════════════════════════════════════════════════════════════════
# Significance testing — overlapping windows need HAC standard errors
# ══════════════════════════════════════════════════════════════════════════════

class TestSignificance:
    def test_hac_penalises_overlap(self):
        """Overlapping samples must yield a smaller |t| than the iid assumption."""
        rng = np.random.default_rng(5)
        raw = rng.standard_normal(2000) + 0.1
        overlapped = pd.Series(raw).rolling(20).sum().dropna().to_numpy()

        naive = correl._compute_significance(list(overlapped), overlap=1)
        hac = correl._compute_significance(list(overlapped), overlap=20)

        assert abs(hac["t_stat"]) < abs(naive["t_stat"]), (
            f"HAC t={hac['t_stat']:.2f} not below naive t={naive['t_stat']:.2f}"
        )
        assert hac["p_value"] > naive["p_value"]

    def test_mean_unchanged_by_correction(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        a = correl._compute_significance(vals, overlap=1)
        b = correl._compute_significance(vals, overlap=4)
        assert a["mean"] == pytest.approx(b["mean"])

    def test_degenerate_inputs(self):
        assert correl._compute_significance([], overlap=5)["p_value"] == 1.0
        assert correl._compute_significance([1.0, 2.0], overlap=5)["p_value"] == 1.0
        const = correl._compute_significance([3.0] * 50, overlap=5)
        assert const["p_value"] == 0.0

    def test_p_value_in_range(self):
        rng = np.random.default_rng(6)
        for _ in range(20):
            vals = list(rng.standard_normal(200) * 5)
            out = correl._compute_significance(vals, overlap=20)
            assert 0.0 <= out["p_value"] <= 1.0
            assert np.isfinite(out["t_stat"])


# ══════════════════════════════════════════════════════════════════════════════
# Dependency guards — a dead import must not disable live tests
# ══════════════════════════════════════════════════════════════════════════════

class TestDependencyGuards:
    def test_statsmodels_flag_matches_reality(self):
        """_HAS_STATSMODELS must reflect adfuller/kpss, nothing else.

        These once shared a try block with a Bai-Perron import that can never
        succeed, so ADF, KPSS and the DFA Hurst guard were permanently off.
        """
        try:
            from statsmodels.tsa.stattools import adfuller  # noqa: F401
            available = True
        except ImportError:
            available = False
        assert correl._HAS_STATSMODELS == available

    def test_break_detection_reports_unimplemented(self):
        assert correl._HAS_BREAK_TEST is False
        rng = np.random.default_rng(7)
        series = np.concatenate([rng.standard_normal(200), rng.standard_normal(200) + 10])
        assert correl.detect_structural_breaks(series) == []


# ══════════════════════════════════════════════════════════════════════════════
# Date parsing — one format for the whole column
# ══════════════════════════════════════════════════════════════════════════════

class TestParseDates:
    def test_day_first_column_not_dropped(self):
        """A DD/MM/YYYY column whose first row is ambiguous must parse in full.

        pd.to_datetime inferred MM/DD/YYYY from '08/06/2006' and dropped every
        row with a day above 12 -- 3,054 of 5,042 rows in the default sheet.
        """
        dates = pd.Series(["08/06/2006", "15/06/2006", "22/06/2006", "28/07/2006"])
        parsed = correl.parse_dates(dates)
        assert parsed.notna().all()
        assert parsed.is_monotonic_increasing
        assert parsed.iloc[0] == pd.Timestamp("2006-06-08")
        assert parsed.iloc[3] == pd.Timestamp("2006-07-28")

    def test_iso_column(self):
        parsed = correl.parse_dates(pd.Series(["2020-01-02", "2020-01-03"]))
        assert parsed.iloc[0] == pd.Timestamp("2020-01-02")

    def test_already_datetime_passthrough(self):
        src = pd.Series(pd.to_datetime(["2020-01-02", "2020-01-03"]))
        pd.testing.assert_series_equal(correl.parse_dates(src), src)

    def test_all_empty(self):
        assert correl.parse_dates(pd.Series(["", "", ""])).isna().all()


# ══════════════════════════════════════════════════════════════════════════════
# End-to-end engine
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def synthetic_panel() -> pd.DataFrame:
    """Target driven by macro predictors plus a mean-reverting mispricing term."""
    rng = np.random.default_rng(11)
    n = 900
    dates = pd.bdate_range("2019-01-01", periods=n)

    yield_10y = 6.0 + np.cumsum(rng.standard_normal(n) * 0.02)
    yield_02y = 5.0 + np.cumsum(rng.standard_normal(n) * 0.02)
    ad_ratio = 1.0 + rng.standard_normal(n) * 0.15

    mispricing = np.zeros(n)
    for i in range(1, n):
        mispricing[i] = 0.93 * mispricing[i - 1] + rng.standard_normal() * 0.6

    target = 20.0 - 1.2 * (yield_10y - 6.0) + 0.8 * (ad_ratio - 1.0) + mispricing

    return pd.DataFrame({
        "DATE": dates,
        "NIFTY50_PE": target,
        "IN10Y": yield_10y,
        "IN02Y": yield_02y,
        "AD_RATIO": ad_ratio,
    })


class TestEngineEndToEnd:
    @pytest.fixture(scope="class")
    @staticmethod
    def fitted(synthetic_panel):
        features = ["IN10Y", "IN02Y", "AD_RATIO"]
        X = synthetic_panel[features].to_numpy(dtype=float)
        y = synthetic_panel["NIFTY50_PE"].to_numpy(dtype=float)
        engine = correl.FairValueEngine()
        engine.fit(X, y, feature_names=features)
        return engine

    def test_produces_expected_columns(self, fitted):
        required = {
            "Actual", "FairValue", "Residual", "ModelSpread",
            "ConvictionScore", "ConvictionBounded", "ConvictionUpper",
            "ConvictionLower", "OversoldBreadth", "OverboughtBreadth", "Regime",
        }
        missing = required - set(fitted.ts_data.columns)
        assert not missing, f"missing columns: {sorted(missing)}"

    def test_beats_nothing_silently(self, fitted):
        stats = fitted.get_model_stats()
        assert np.isfinite(stats["r2_oos"])
        assert stats["n_obs"] > 500

    def test_conviction_stays_on_threshold_scale(self, fitted):
        """ConvictionScore must be comparable to CONVICTION_* without rescaling."""
        score = fitted.ts_data["ConvictionScore"].to_numpy()
        score = score[np.isfinite(score)]
        assert np.abs(score).max() <= 160.0, (
            f"conviction reached {np.abs(score).max():.0f}; thresholds assume ~100 scale"
        )

    def test_bands_bracket_the_state(self, fitted):
        ts = fitted.ts_data
        assert (ts["ConvictionUpper"] >= ts["ConvictionBounded"] - 1e-6).all()
        assert (ts["ConvictionLower"] <= ts["ConvictionBounded"] + 1e-6).all()

    def test_signal_is_self_consistent(self, fitted):
        sig = fitted.get_current_signal()
        score = sig["conviction_score"]
        if score < -correl.CONVICTION_WEAK:
            assert sig["signal"] == "BUY"
        elif score > correl.CONVICTION_WEAK:
            assert sig["signal"] == "SELL"
        else:
            assert sig["signal"] == "HOLD"

    @pytest.mark.skipif(not correl._HAS_STATSMODELS, reason="statsmodels unavailable")
    def test_stationarity_tests_actually_run(self, fitted):
        """ADF must produce a real p-value, not the 1.0 fallback.

        While adfuller shared a try block with the dead Bai-Perron import,
        adf_pvalue was always 1.0, which in turn pinned Hurst to exactly 0.5.
        """
        adf_p = fitted.ou_params.get("adf_pvalue", 1.0)
        assert adf_p < 1.0, "ADF p-value is the hardcoded fallback"

    @pytest.mark.skipif(not correl._HAS_STATSMODELS, reason="statsmodels unavailable")
    def test_hurst_is_computed_not_defaulted(self, fitted):
        """On a stationary mean-reverting residual, DFA Hurst must be measured."""
        assert fitted.ou_params.get("adf_pvalue", 1.0) < 0.05
        assert fitted.hurst != 0.5, "Hurst still pinned to the 0.5 default"
        assert 0.0 < fitted.hurst < 1.0

    def test_signal_performance_uses_hac(self, fitted):
        perf = fitted.get_signal_performance()
        for period in (5, 10, 20):
            assert period in perf
            assert 0.0 <= perf[period]["buy_p_value"] <= 1.0
            assert 0.0 <= perf[period]["sell_p_value"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# Circularity guard — catch a predictor that restates the target
# ══════════════════════════════════════════════════════════════════════════════

class TestCircularPredictors:
    @pytest.fixture(scope="class")
    @staticmethod
    def frame() -> pd.DataFrame:
        rng = np.random.default_rng(21)
        n = 600
        pe = 20 + np.cumsum(rng.standard_normal(n) * 0.1)
        roe = 0.13 + np.cumsum(rng.standard_normal(n) * 0.0015)  # drifts like the real thing
        return pd.DataFrame({
            "PE": pe,
            "EY": 100.0 / pe,                      # exact identity: 1/target
            "PB": pe * roe,                        # shares a price term, not an identity
            "YIELD": 6 + rng.standard_normal(n) * 0.3,
        })

    def test_flags_exact_reciprocal(self, frame):
        """An earnings-yield column against a PE target is exactly 1/PE."""
        flagged = dict(correl.find_circular_predictors(frame, "PE", ["EY", "PB", "YIELD"]))
        assert "EY" in flagged
        assert flagged["EY"] > 0.99

    def test_allows_shared_price_term(self, frame):
        """PB shares price with PE but is not a restatement of it.

        Measured on the real 2006-2026 sheet, corr(PE, PB) = 0.28. Flagging it
        would discard a predictor that demonstrably improves the signal.
        """
        flagged = dict(correl.find_circular_predictors(frame, "PE", ["EY", "PB", "YIELD"]))
        assert "PB" not in flagged
        assert "YIELD" not in flagged

    def test_handles_missing_and_short_columns(self, frame):
        assert correl.find_circular_predictors(frame, "NOPE", ["PB"]) == []
        assert correl.find_circular_predictors(frame, "PE", ["ABSENT"]) == []
        assert correl.find_circular_predictors(frame.head(5), "PE", ["EY"]) == []

    def test_target_never_flags_itself(self, frame):
        assert correl.find_circular_predictors(frame, "PE", ["PE"]) == []


# ══════════════════════════════════════════════════════════════════════════════
# Benchmark returns — signals must be scored against buy-and-hold
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def panel_with_benchmark() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    n = 900
    y10 = 6.0 + np.cumsum(rng.standard_normal(n) * 0.02)
    ad = 1.0 + rng.standard_normal(n) * 0.15
    mis = np.zeros(n)
    for i in range(1, n):
        mis[i] = 0.93 * mis[i - 1] + rng.standard_normal() * 0.6
    pe = 20.0 - 1.2 * (y10 - 6.0) + 0.8 * (ad - 1.0) + mis
    # Index with upward drift, so raw returns are positive regardless of signal
    index = 10000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.008 + 0.0004))
    return pd.DataFrame({"NIFTY50_PE": pe, "IN10Y": y10, "AD_RATIO": ad, "NIFTY": index})


class TestBenchmarkPerformance:
    @staticmethod
    def _fit(panel, with_benchmark: bool):
        feats = ["IN10Y", "AD_RATIO"]
        engine = correl.FairValueEngine()
        engine.fit(
            panel[feats].to_numpy(float),
            panel["NIFTY50_PE"].to_numpy(float),
            feature_names=feats,
            benchmark=panel["NIFTY"].to_numpy(float) if with_benchmark else None,
        )
        return engine

    def test_benchmark_produces_return_columns(self, panel_with_benchmark):
        eng = self._fit(panel_with_benchmark, True)
        for h in (5, 10, 20):
            assert f"FwdRet_{h}" in eng.ts_data.columns
            assert f"FwdChg_{h}" in eng.ts_data.columns

    def test_no_benchmark_falls_back_and_says_so(self, panel_with_benchmark):
        eng = self._fit(panel_with_benchmark, False)
        assert "FwdRet_5" not in eng.ts_data.columns
        perf = eng.get_signal_performance()
        assert perf[5]["basis"] == "target change"

    def test_basis_reported_when_benchmark_present(self, panel_with_benchmark):
        perf = self._fit(panel_with_benchmark, True).get_signal_performance()
        assert perf[5]["basis"] == "benchmark return"

    def test_excess_is_return_minus_buy_and_hold(self, panel_with_benchmark):
        """The headline number must be excess, not the drift-inflated raw return."""
        perf = self._fit(panel_with_benchmark, True).get_signal_performance()
        for h in (5, 10, 20):
            p = perf[h]
            if p["buy_count"] > 0:
                assert p["buy_excess"] == pytest.approx(p["buy_avg"] - p["bench_avg"], abs=1e-9)
            if p["sell_count"] > 0:
                assert p["sell_excess"] == pytest.approx(-(p["sell_avg"] - p["bench_avg"]), abs=1e-9)

    def test_drift_alone_yields_no_excess(self, panel_with_benchmark):
        """On an index whose drift is independent of the signal, excess ~ 0.

        Raw returns are positive here by construction; a performance table
        reporting those would imply an edge that does not exist.
        """
        perf = self._fit(panel_with_benchmark, True).get_signal_performance()
        assert perf[20]["bench_avg"] > 0, "fixture should have upward drift"
        for h in (5, 10, 20):
            if perf[h]["buy_count"] > 20:
                assert perf[h]["buy_p_value"] > 0.01, (
                    f"spurious edge at {h}d: p = {perf[h]['buy_p_value']:.4f}"
                )

    def test_benchmark_length_mismatch_ignored(self, panel_with_benchmark):
        feats = ["IN10Y", "AD_RATIO"]
        engine = correl.FairValueEngine()
        engine.fit(
            panel_with_benchmark[feats].to_numpy(float),
            panel_with_benchmark["NIFTY50_PE"].to_numpy(float),
            feature_names=feats,
            benchmark=np.arange(10, dtype=float),
        )
        assert "FwdRet_5" not in engine.ts_data.columns
        assert engine.get_signal_performance()[5]["basis"] == "target change"
