"""Regression tests for Aarambh's mathematical primitives and engine.

Each test here corresponds to a defect that shipped to production undetected.
Run with:  pytest tests/ -q
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ["GOOGLE_SHEET_URL"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aarambh import analysis, data
from aarambh import engine as core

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
        z, _, _ = core.compute_conformal_zscores(iid_series, window=250)
        z = z[np.isfinite(z)]
        assert 0.9 < np.std(z) < 1.15, f"std(z) = {np.std(z):.3f}, expected ~1.0"

    def test_extremes_reachable_at_long_lookbacks(self, ar1_series):
        """|z| > Z_EXTREME must be attainable at 50D and 100D.

        With the alpha-level range as denominator it was 0.00% at both, so
        100% breadth -- the product's whole high-conviction state -- could
        never occur.
        """
        for lb in (50, 100):
            z, _, _ = core.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            rate = float(np.mean(np.abs(z) > core.Z_EXTREME))
            assert rate > 0.001, f"{lb}D: |z|>{core.Z_EXTREME} fires {rate:.4%}"

    def test_lookbacks_comparable_on_iid(self, iid_series):
        """Firing rates must be the same order of magnitude across lookbacks."""
        rates = {}
        for lb in core.LOOKBACK_WINDOWS:
            z, _, _ = core.compute_conformal_zscores(iid_series, window=lb)
            z = z[np.isfinite(z)]
            rates[lb] = float(np.mean(np.abs(z) > core.Z_THRESHOLD))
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
        for lb in core.LOOKBACK_WINDOWS:
            z, _, _ = core.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            stds[lb] = float(np.std(z))
        spread = max(stds.values()) / max(min(stds.values()), 1e-9)
        assert spread < 2.5, f"std(z) spread {spread:.1f}x across lookbacks: {stds}"

    def test_extremes_reachable_at_every_lookback(self, ar1_series):
        """No lookback may be structurally unable to reach an extreme."""
        for lb in core.LOOKBACK_WINDOWS:
            z, _, _ = core.compute_conformal_zscores(ar1_series, window=lb)
            z = z[np.isfinite(z)]
            rate = float(np.mean(np.abs(z) > core.Z_EXTREME))
            assert rate > 0.0005, f"{lb}D: |z|>{core.Z_EXTREME} fires {rate:.4%}"

    def test_scale_window_is_overridable(self, ar1_series):
        """scale_window=window must recover the coupled single-window behaviour."""
        coupled, _, _ = core.compute_conformal_zscores(
            ar1_series, window=20, scale_window=20
        )
        decoupled, _, _ = core.compute_conformal_zscores(ar1_series, window=20)
        assert not np.allclose(
            coupled[np.isfinite(coupled)][:500],
            decoupled[np.isfinite(decoupled)][:500],
        )

    def test_scale_window_excludes_current_point(self, ar1_series):
        """The scale window must also be strictly backward-looking."""
        spiked = ar1_series.copy()
        spiked[1500] = 500.0
        z_base, _, _ = core.compute_conformal_zscores(ar1_series, window=20)
        z_spiked, _, _ = core.compute_conformal_zscores(spiked, window=20)
        np.testing.assert_allclose(z_base[:1500], z_spiked[:1500], equal_nan=True)

    def test_no_look_ahead(self):
        """A spike must not affect the z-score of any earlier observation."""
        base = np.ones(300)
        spiked = base.copy()
        spiked[200] = 50.0
        z_base, _, _ = core.compute_conformal_zscores(base, window=20)
        z_spiked, _, _ = core.compute_conformal_zscores(spiked, window=20)
        np.testing.assert_allclose(z_base[:200], z_spiked[:200], equal_nan=True)

    def test_conformal_interval_still_alpha_level(self, iid_series):
        """The returned bounds remain the 2.5/97.5 conformal interval."""
        _, lo, hi = core.compute_conformal_zscores(iid_series, window=500, alpha=0.05)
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
            filtered, _, _ = core.drift_diffusion_filter(obs)
            assert filtered[-1] == pytest.approx(c, rel=1e-3), (
                f"input {c} settled at {filtered[-1]:.2f}"
            )

    def test_documented_recursion(self):
        """Filter must implement s_t = (1-lambda)s_{t-1} + lambda*drift_t."""
        rng = np.random.default_rng(3)
        obs = rng.standard_normal(200) * 30
        filtered, _, _ = core.drift_diffusion_filter(obs)
        lam, scale = core.DDM_LEAK_RATE, core.DDM_DRIFT_SCALE
        expected = filtered[0]
        for i in range(1, len(obs)):
            expected = (1 - lam) * expected + lam * obs[i] * scale
            assert filtered[i] == pytest.approx(expected, abs=1e-9)

    def test_bands_respond_to_dispersion(self):
        """Band width must track how much the raw series fights the smoothed path."""
        calm = np.full(1500, 30.0)
        rng = np.random.default_rng(4)
        noisy = 30.0 + rng.standard_normal(1500) * 40.0

        _, _, var_calm = core.drift_diffusion_filter(calm)
        _, _, var_noisy = core.drift_diffusion_filter(noisy)

        tail_calm = float(np.mean(var_calm[-500:]))
        tail_noisy = float(np.mean(var_noisy[-500:]))
        assert tail_noisy > 5 * tail_calm, (
            f"variance barely moved: calm {tail_calm:.3f} vs noisy {tail_noisy:.3f}"
        )

    def test_handles_nan_and_empty(self):
        filtered, _, _ = core.drift_diffusion_filter(np.array([]))
        assert filtered.size == 0
        obs = np.array([10.0, np.nan, 10.0, np.nan, 10.0])
        filtered, _, var = core.drift_diffusion_filter(obs)
        assert np.all(np.isfinite(filtered)) and np.all(var > 0)


# ══════════════════════════════════════════════════════════════════════════════
# Signal statistics — the test must respect clustering and be honest under the null
# ══════════════════════════════════════════════════════════════════════════════

def _persistent_signal(rng, n, share=0.16):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.standard_normal()
    return x < np.quantile(x, share)


class TestSignalEdge:
    def test_false_positive_rate_is_controlled(self):
        """Uninformative clustered signals must look significant about 5% of the time."""
        rng = np.random.default_rng(5)
        hits = 0
        for _ in range(200):
            fwd = pd.Series(rng.standard_normal(1520)).rolling(20).sum().dropna().to_numpy()
            hits += core.signal_edge(fwd, _persistent_signal(rng, len(fwd)), 20)["p_value"] < 0.05
        assert hits / 200 < 0.10

    def test_finds_a_planted_edge(self):
        rng = np.random.default_rng(6)
        on = _persistent_signal(rng, 3000)
        fwd = rng.standard_normal(3000) + 1.0 * on
        result = core.signal_edge(fwd, on, 5)
        assert result["p_value"] < 0.01
        assert result["excess"] == pytest.approx(fwd[on].mean() - fwd.mean())

    def test_clustered_days_are_one_episode(self):
        on = np.zeros(500, dtype=bool)
        on[100:140] = on[145:150] = on[300:310] = True
        result = core.signal_edge(np.random.default_rng(0).standard_normal(500), on, 10)
        assert (result["count"], result["episodes"]) == (55, 2)
        assert result["p_value"] == 1.0, "two episodes cannot support a claim"

    def test_degenerate_inputs(self):
        assert core.signal_edge(np.array([]), np.array([]), 5)["p_value"] == 1.0
        assert core.signal_edge(np.full(50, np.nan), np.ones(50), 5)["count"] == 0
        assert core.signal_edge(np.ones(50), np.zeros(50), 5)["excess"] == 0.0

    def test_luck_limit_matches_the_p_value(self):
        """The grey bar on the chart and the p-value must tell the same story."""
        rng = np.random.default_rng(7)
        for strength in (0.0, 0.1, 0.2, 0.3, 0.5):
            on = _persistent_signal(rng, 2000)
            r = core.signal_edge(rng.standard_normal(2000) + strength * on, on, 5)
            assert (abs(r["excess"]) > r["luck_limit"]) == (r["p_value"] < 0.05 / 6)

    def test_the_reach_of_chance_follows_holm(self, monkeypatch):
        """With one side proven, the other's bar is the one its own verdict is judged by."""
        rng = np.random.default_rng(14)
        n = 3000
        level = np.zeros(n)
        score = np.where(_persistent_signal(rng, n), -30.0, 0.0)
        steps = rng.standard_normal(n) * 0.002
        steps[2:] += 0.004 * (score[:-2] < 0)
        engine = core.FairValueEngine()
        price = pd.Series(np.exp(np.cumsum(steps)))
        engine.ts_data = pd.DataFrame({"ConvictionBounded": score, "SimpleRuleConviction": level, **{
            f"FwdRet_{h}": (price.shift(-1 - h) / price.shift(-1) - 1) * 100 for h in core.FORWARD_HORIZONS}})
        rows = [r[s] for r in engine.get_signal_performance().values() for s in ("buy", "sell") if r[s]["count"]]
        assert any(r["p_adjusted"] < 0.05 for r in rows)
        for r in rows:
            assert (abs(r["excess"]) > r["luck_limit"]) == (r["p_adjusted"] < 0.05)

    def test_episodes_group_nearby_days_by_side(self):
        score = np.zeros(200)
        score[10:15] = score[25:30] = -30
        score[60:62] = 45
        assert core.signal_episodes(score) == [
            {"signal": "BUY", "start": 10, "end": 29, "days": 10},
            {"signal": "SELL", "start": 60, "end": 61, "days": 2},
        ]

    def test_holm(self):
        assert core.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
        assert core.holm_adjust([0.9, 0.8]) == pytest.approx([1.0, 1.0])

    def test_one_classification_everywhere(self):
        expected = {-61: ("BUY", "STRONG", "STRONGLY OVERSOLD"), -41: ("BUY", "MODERATE", "OVERSOLD"),
                    -21: ("BUY", "WEAK", "OVERSOLD"), 20: ("HOLD", "NEUTRAL", "NEUTRAL"),
                    21: ("SELL", "WEAK", "OVERBOUGHT"), 61: ("SELL", "STRONG", "STRONGLY OVERBOUGHT")}
        for score, answer in expected.items():
            assert core.classify_conviction(score) == answer
        assert core.classify_conviction(float("nan"))[0] == "HOLD"


# ══════════════════════════════════════════════════════════════════════════════
# Residual dynamics — half-life and Hurst
# ══════════════════════════════════════════════════════════════════════════════

def _ar1(rng, a, n):
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = a * x[i - 1] + rng.standard_normal()
    return x[200:]


class TestResidualDynamics:
    @pytest.mark.parametrize("a", [0.7, 0.9, 0.97])
    def test_ar1_bias_is_removed_not_doubled(self, a):
        """OLS underestimates persistence; the correction must push it back up."""
        rng = np.random.default_rng(1)
        est = np.mean([np.exp(-core.ornstein_uhlenbeck_estimate(_ar1(rng, a, 250))[0]) for _ in range(200)])
        assert est == pytest.approx(a, abs=0.01)

    def test_mean_and_volatility_recovered(self):
        rng = np.random.default_rng(2)
        theta, mu, sigma = core.ornstein_uhlenbeck_estimate(5 + _ar1(rng, 0.9, 20000))
        assert mu == pytest.approx(5, abs=0.3)
        assert sigma / np.sqrt(2 * theta) == pytest.approx(1 / np.sqrt(1 - 0.81), rel=0.05)

    def test_hurst_separates_reverting_from_random_walk(self):
        rng = np.random.default_rng(3)
        assert core.hurst_dfa(_ar1(rng, 0.7, 4000)) < 0.2
        assert core.hurst_dfa(np.cumsum(rng.standard_normal(8000))) == pytest.approx(0.5, abs=0.1)
        trending = np.cumsum(_ar1(rng, 0.995, 4000))
        assert core.hurst_dfa(trending) > 0.7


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
        assert core._HAS_STATSMODELS == available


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
        parsed = data.parse_dates(dates)
        assert parsed.notna().all()
        assert parsed.is_monotonic_increasing
        assert parsed.iloc[0] == pd.Timestamp("2006-06-08")
        assert parsed.iloc[3] == pd.Timestamp("2006-07-28")

    def test_iso_column(self):
        parsed = data.parse_dates(pd.Series(["2020-01-02", "2020-01-03"]))
        assert parsed.iloc[0] == pd.Timestamp("2020-01-02")

    def test_already_datetime_passthrough(self):
        src = pd.Series(pd.to_datetime(["2020-01-02", "2020-01-03"]))
        pd.testing.assert_series_equal(data.parse_dates(src), src)

    def test_all_empty(self):
        assert data.parse_dates(pd.Series(["", "", ""])).isna().all()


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


def _fit_synthetic(panel, features=("IN10Y", "IN02Y", "AD_RATIO"), progress=None):
    features = list(features)
    return core.FairValueEngine().fit(
        panel[features].to_numpy(dtype=float), panel["NIFTY50_PE"].to_numpy(dtype=float),
        feature_names=features, progress_callback=progress,
    )


class TestEngineEndToEnd:
    @pytest.fixture(scope="class")
    @staticmethod
    def fitted(synthetic_panel):
        return _fit_synthetic(synthetic_panel)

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
        if score < -core.CONVICTION_WEAK:
            assert sig["signal"] == "BUY"
        elif score > core.CONVICTION_WEAK:
            assert sig["signal"] == "SELL"
        else:
            assert sig["signal"] == "HOLD"

    @pytest.mark.skipif(not core._HAS_STATSMODELS, reason="statsmodels unavailable")
    def test_stationarity_tests_actually_run(self, fitted):
        """While adfuller shared a try block with a dead import it never ran."""
        assert 0.0 <= fitted.ou_params["adf_pvalue"] < 0.05
        assert np.isfinite(fitted.ou_params["kpss_pvalue"])

    def test_hurst_is_computed_not_defaulted(self, fitted):
        assert 0.0 <= fitted.hurst < 0.45

    def test_deterministic(self, fitted, synthetic_panel):
        """Two runs on the same data must agree exactly."""
        again = _fit_synthetic(synthetic_panel)
        pd.testing.assert_frame_equal(fitted.ts_data, again.ts_data)

    def test_new_data_never_rewrites_the_past(self, fitted, synthetic_panel):
        """Every column except forward outcomes must be fixed once published."""
        shorter = _fit_synthetic(synthetic_panel.iloc[:743]).ts_data
        cols = [c for c in shorter.columns if not c.startswith("Fwd")]
        pd.testing.assert_frame_equal(shorter[cols], fitted.ts_data[cols].iloc[:743])

    def test_elasticnet_is_solved_not_abandoned(self):
        """Its coefficients must satisfy the optimality conditions of the objective it claims to minimise."""
        rng = np.random.default_rng(17)
        base = np.cumsum(rng.standard_normal((500, 3)) * 0.1, axis=0)
        Z = np.column_stack([base, base + rng.standard_normal((500, 3)) * 0.02])      # near-twins, as yields are
        Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
        y = 20 + Z @ np.array([3.0, -2, 1, 0, 2, 0]) + rng.standard_normal(500) * 0.3
        w = 0.5 ** (np.arange(499, -1, -1) / 252)
        coefs, intercepts = core.FairValueEngine._fit_ensemble(Z, y, w)
        row = core.ENSEMBLE_MEMBERS.index("elasticnet")
        from sklearn.linear_model import ElasticNetCV
        exact = ElasticNetCV(l1_ratio=[0.5, 0.9, 1.0], n_alphas=10, cv=2, max_iter=200_000, tol=1e-10).fit(
            Z, y, sample_weight=w)
        np.testing.assert_allclose(Z @ coefs[row] + intercepts[row], exact.predict(Z), atol=0.01)

    def test_late_starting_predictor_joins_without_backfill(self, synthetic_panel):
        """A series that starts mid-sample cannot influence anything before it starts."""
        late = synthetic_panel.assign(LATE=np.nan)
        late.loc[300:, "LATE"] = np.sin(np.arange(600) / 25)
        with_late = _fit_synthetic(late, ["IN10Y", "IN02Y", "AD_RATIO", "LATE"])
        without = _fit_synthetic(late)
        np.testing.assert_array_equal(with_late.predictions[:300], without.predictions[:300])
        assert "LATE" in with_late.latest_feature_impacts
        assert np.isfinite(with_late.predictions[core.MIN_TRAIN_SIZE:]).all()

    def test_progress_never_goes_backwards(self, synthetic_panel):
        seen = []
        _fit_synthetic(synthetic_panel.iloc[:200], progress=lambda f, _t: seen.append(f))
        assert seen == sorted(seen) and seen[-1] == 1.0

    def test_performance_is_scored_with_the_live_rule(self, fitted):
        perf = fitted.get_signal_performance()
        score = fitted.ts_data["ConvictionBounded"].to_numpy()[core.PERFORMANCE_BURN_IN:]
        live = np.array([core.classify_conviction(s)[0] for s in score])
        for h in core.FORWARD_HORIZONS:
            assert perf[h]["buy"]["count"] == (live[: -(h + 1)] == "BUY").sum()
            assert perf[h]["sell"]["count"] == (live[: -(h + 1)] == "SELL").sum()
            assert perf[h]["simple"]["count"] > 0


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
        flagged = dict(core.find_circular_predictors(frame, "PE", ["EY", "PB", "YIELD"]))
        assert "EY" in flagged
        assert flagged["EY"] > 0.99

    def test_allows_shared_price_term(self, frame):
        """PB shares price with PE but is not a restatement of it.

        Measured on the real 2006-2026 sheet, corr(PE, PB) = 0.28.
        """
        flagged = dict(core.find_circular_predictors(frame, "PE", ["EY", "PB", "YIELD"]))
        assert "PB" not in flagged
        assert "YIELD" not in flagged

    def test_a_short_sheet_is_not_refused_for_a_shared_price(self):
        """Over one quiet year PE and PB track each other at 0.95 to 0.99; 1/PE, even rounded, is above 0.998."""
        rng = np.random.default_rng(22)
        price = 20 * np.exp(np.cumsum(rng.standard_normal(250) * 0.008))
        df = pd.DataFrame({"PE": price, "PB": price / 7 * np.exp(np.cumsum(rng.standard_normal(250) * 0.0015)),
                           "EY": (100 / price).round(2)})
        assert 0.95 < df["PE"].corr(df["PB"]) < 0.99
        assert [n for n, _ in core.find_circular_predictors(df, "PE", ["PB", "EY"])] == ["EY"]

    def test_handles_missing_and_short_columns(self, frame):
        assert core.find_circular_predictors(frame, "NOPE", ["PB"]) == []
        assert core.find_circular_predictors(frame, "PE", ["ABSENT"]) == []
        assert core.find_circular_predictors(frame.head(5), "PE", ["EY"]) == []

    def test_target_never_flags_itself(self, frame):
        assert core.find_circular_predictors(frame, "PE", ["PE"]) == []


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
        engine = core.FairValueEngine()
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
        for h in core.FORWARD_HORIZONS:
            p = perf[h]
            assert p["buy"]["count"] and p["sell"]["count"]
            assert p["buy"]["excess"] == pytest.approx(p["buy"]["avg"] - p["bench_avg"], abs=1e-9)
            assert p["sell"]["excess"] == pytest.approx(p["bench_avg"] - p["sell"]["avg"], abs=1e-9)

    def test_drift_alone_rarely_reads_as_evidence(self, panel_with_benchmark):
        """The whole table, under the null: one signal against 200 unrelated drifting indices.

        Any single index can look significant by luck, so measure how often it does.
        The Holm-adjusted table should raise a false alarm about 5% of the time.
        """
        score = self._fit(panel_with_benchmark, False).ts_data["ConvictionBounded"].to_numpy()[80:]
        n, rng, alarms = len(score), np.random.default_rng(0), 0
        for _ in range(200):
            price = np.exp(np.cumsum(rng.standard_normal(n) * 0.008 + 0.0004))
            p_values = []
            for h in core.FORWARD_HORIZONS:
                fwd = np.full(n, np.nan)
                fwd[: n - h - 1] = price[1 + h:] / price[1:-h] - 1
                for on in (score < -core.CONVICTION_WEAK, score > core.CONVICTION_WEAK):
                    p_values.append(core.signal_edge(fwd, on, h)["p_value"])
            alarms += min(core.holm_adjust(p_values)) < 0.05
        assert alarms / 200 <= 0.11

    def test_returns_start_the_day_after_the_signal(self, panel_with_benchmark):
        """Today's close is needed to compute the signal, so it cannot be the entry price."""
        ts = self._fit(panel_with_benchmark, True).ts_data
        price = panel_with_benchmark["NIFTY"].to_numpy()
        assert ts["FwdRet_5"].iloc[100] == pytest.approx((price[106] / price[101] - 1) * 100)
        assert ts["FwdRet_5"].iloc[-6:].isna().all() and np.isfinite(ts["FwdRet_5"].iloc[-7])

    def test_benchmark_length_mismatch_ignored(self, panel_with_benchmark):
        feats = ["IN10Y", "AD_RATIO"]
        engine = core.FairValueEngine()
        engine.fit(
            panel_with_benchmark[feats].to_numpy(float),
            panel_with_benchmark["NIFTY50_PE"].to_numpy(float),
            feature_names=feats,
            benchmark=np.arange(10, dtype=float),
        )
        assert "FwdRet_5" not in engine.ts_data.columns
        assert engine.get_signal_performance()[5]["basis"] == "target change"


# ══════════════════════════════════════════════════════════════════════════════
# Cleaning and splicing
# ══════════════════════════════════════════════════════════════════════════════

class TestCleaning:
    def test_gaps_fill_forwards_only(self):
        df = pd.DataFrame({"PE": [1.0, 2.0, 3.0, 4.0], "Y": [np.nan, np.nan, 7.0, np.nan]})
        out = data.clean_data(df, "PE", ["Y"])
        assert out["PE"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert out["Y"].isna().tolist() == [True, True, False, False]

    def test_a_row_without_a_target_is_dropped_not_invented(self):
        df = pd.DataFrame({"PE": [20.0, np.nan, 22.0, np.nan], "Y": [1.0, 5.0, np.nan, 9.0]})
        out = data.clean_data(df, "PE", ["Y"])
        assert out["PE"].tolist() == [20.0, 22.0]
        assert out["Y"].tolist() == [1.0, 5.0], "a predictor still carries what the dropped row said"

    def test_percent_and_thousands_text_becomes_numeric(self):
        df = pd.DataFrame({"EY": ["4.86%", "-2.1%", None], "P": ["25,280.4", "1", ""],
                           "NOTE": ["a", "b", "3"], "DATE": ["01/02/2024", "02/02/2024", "03/02/2024"]})
        out = data.coerce_numeric_text(df)
        assert out["EY"].iloc[:2].tolist() == [4.86, -2.1]
        assert out["P"].iloc[0] == 25280.4
        assert out["NOTE"].tolist() == ["a", "b", "3"] and out["DATE"].iloc[0] == "01/02/2024"

    def test_definition_break_is_spliced(self):
        rng = np.random.default_rng(8)
        steps = rng.standard_normal(400) * 0.01
        price = 100 * np.exp(np.cumsum(steps))
        pe = price / 5
        pe[250:] *= 0.82
        adjusted, breaks = data.splice_definition_breaks(pe, price)
        assert breaks == [250]
        np.testing.assert_allclose(adjusted[250:], pe[250:])
        np.testing.assert_allclose(adjusted / price, adjusted[-1] / price[-1])

    def test_no_splice_without_a_shared_price(self):
        rng = np.random.default_rng(9)
        price = 100 * np.exp(np.cumsum(rng.standard_normal(400) * 0.01))
        unrelated = np.exp(rng.standard_normal(400))  # jumps constantly, not a price ratio
        assert data.splice_definition_breaks(unrelated, price)[1] == []
        assert data.splice_definition_breaks(price, None)[1] == []

    def test_one_mistyped_value_does_not_switch_the_rescaling_off(self):
        rng = np.random.default_rng(15)
        price = 100 * np.exp(np.cumsum(rng.standard_normal(3000) * 0.01))
        pe = price / 5 * np.exp(rng.standard_normal(3000) * 0.0005)
        broken = pe.copy()
        broken[2000:] *= 0.82
        broken[1000] /= 10
        adjusted, breaks = data.splice_definition_breaks(broken, price)
        assert breaks == [1000, 1001, 2000]
        np.testing.assert_allclose(adjusted, pe * 0.82, rtol=0.01)

    def test_a_mistyped_index_close_is_bridged(self):
        rng = np.random.default_rng(16)
        price = 20000 * np.exp(np.cumsum(rng.standard_normal(600) * 0.01))
        for typed in (0.1, 10, 1.3, 0.75):
            bad = price.copy()
            bad[300] *= typed
            fixed, rows = data.bridge_spikes(bad)
            assert rows == [300] and fixed[300] == price[299]
        crash = price.copy()
        crash[300:] *= 0.7                       # a fall that stays is a fall
        assert data.bridge_spikes(crash)[1] == [] and data.bridge_spikes(price)[1] == []
        assert data.bridge_spikes(np.full(5, np.nan))[1] == []
        df = pd.DataFrame({"PE": price / 1000, "NIFTY": price, "Y": rng.standard_normal(600)})
        df.loc[300, "NIFTY"] /= 10
        p = analysis.prepare(df, analysis.Config("PE", None, "NIFTY", ("Y",)))
        assert p.spikes == [300] and p.breaks == {} and p.y[300] == price[300] / 1000

    def test_dates_with_a_time_zone_and_from_the_future(self):
        zoned = data.parse_dates(pd.Series(["2024-01-01T00:00:00+05:30", "2024-01-02T00:00:00+05:30"]))
        assert zoned.dt.tz is None and zoned.iloc[1] == pd.Timestamp("2024-01-02")
        assert data.parse_dates(zoned.dt.tz_localize("Asia/Kolkata")).dt.tz is None
        df = pd.DataFrame({"D": ["01/02/2024", "02/02/2099", "03/02/2024"], "PE": [1.0, 2.0, 3.0]})
        assert data.clean_data(df, "PE", [], "D")["PE"].tolist() == [1.0, 3.0]

    def test_a_date_column_without_dates_says_so(self):
        df = pd.DataFrame({"D": ["x"] * 200, "PE": np.arange(200.0), "Y": np.arange(200.0) % 7})
        with pytest.raises(analysis.InputError, match="No date could be read in D"):
            analysis.prepare(df, analysis.Config("PE", "D", None, ("Y",)))

    def test_a_series_that_only_leans_on_the_index_is_never_rescaled(self):
        """Market breadth correlates 0.6 with the index, and its ordinary days were spliced 86 times."""
        rng = np.random.default_rng(10)
        steps = rng.standard_normal(1000) * 0.01
        price = 100 * np.exp(np.cumsum(steps))
        breadth = np.exp(np.cumsum(3 * steps + rng.standard_normal(1000) * 0.03))
        moves = np.corrcoef(np.diff(np.log(breadth)), steps[1:])[0, 1]
        assert moves > 0.5 and (np.abs(np.diff(np.log(breadth)) - steps[1:]) > 0.10).any()
        assert data.splice_definition_breaks(breadth, price)[1] == []

    def test_a_predictor_is_spliced_too_even_one_that_starts_late(self):
        """NIFTY PB, 29 Sep 2023: 4.43 to 3.46 while the index rose. Fair value fell 3 points with it."""
        rng = np.random.default_rng(11)
        price = 20000 * np.exp(np.cumsum(rng.standard_normal(600) * 0.009))
        true_pb = price / 5000
        pb = true_pb.copy()
        pb[:400] *= 1.3
        pb[:100] = np.nan
        df = pd.DataFrame({"PE": price / 1000 * np.exp(np.cumsum(rng.standard_normal(600) * 0.001)), "NIFTY": price,
                           "PB": pb, "Y": 7 + np.cumsum(rng.standard_normal(600) * 0.02)})
        p = analysis.prepare(df, analysis.Config("PE", None, "NIFTY", ("PB", "Y")))
        assert p.breaks == {"PB": [400]}
        assert np.isnan(p.X[:100, 0]).all()
        np.testing.assert_allclose(p.X[100:, 0], true_pb[100:], rtol=1e-9)

    def test_predictors_that_stopped_are_named(self):
        rng = np.random.default_rng(12)
        df = pd.DataFrame(rng.standard_normal((200, 4)) + 10, columns=["PE", "A", "B", "C"])
        df.loc[191:, "A"] = np.nan
        df.loc[198:, "B"] = np.nan
        assert analysis.prepare(df, analysis.Config("PE", None, None, ("A", "B", "C"))).stale == {"A": 9}


class TestFetching:
    LINK = "https://docs.google.com/spreadsheets/d/abc123/edit"

    def _answer(self, monkeypatch, body: bytes):
        monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
        return data.load_google_sheet(self.LINK)

    def test_a_sheet(self, monkeypatch):
        df, error = self._answer(monkeypatch, b"DATE,PE\n01/02/2024,20.5\n")
        assert error is None and df["PE"].tolist() == [20.5]

    def test_a_sign_in_page_is_not_a_sheet(self, monkeypatch):
        df, error = self._answer(monkeypatch, b"\n<!DOCTYPE html><html><body>Sign in, please</body></html>")
        assert df is None and error.count("anyone who has the link") == 1

    def test_a_link_to_something_else(self):
        for link in ("https://example.com/x", "https://docs.google.com/spreadsheets/d/e/2PACX-1vQ/pubhtml"):
            assert "not a link to a Google Sheet" in data.load_google_sheet(link)[1]


class TestWhoClosesTheGap:
    def test_each_side_is_told_apart(self):
        rng = np.random.default_rng(13)
        anchor = np.cumsum(rng.standard_normal(4000) * 0.05)
        gap = _ar1(rng, 0.9, 4000)
        closes = 1 - 0.9 ** 20
        assert core.gap_closing(anchor + gap, anchor, 20) == pytest.approx((closes, 0), abs=0.12)
        assert core.gap_closing(anchor, anchor - gap, 20) == pytest.approx((0, closes), abs=0.12)

    def test_a_side_is_named_only_when_every_quarter_agrees(self):
        def who(target, fair, quarters):
            return analysis.who_closes({"target_closes": target, "fair_closes": fair, "closes_by_quarter": quarters})
        assert who(0.05, 0.45, [(0.1, 0.4)] * 4) == "fair" and who(0.4, 0.1, [(0.4, 0.1)] * 4) == "target"
        assert who(0.05, 0.45, [(0.25, 0.18), (0.12, 0.34), (-0.15, 0.57), (0.47, 0.37)]) == "varies"
        assert who(-0.3, 0.1, [(0.1, 0.1)] * 4) == "neither" and who(0.1, 0.4, [(np.nan, 0.1)] * 4) == ""

    def test_too_short_or_no_gap(self):
        assert np.isnan(core.gap_closing(np.arange(10.0), np.zeros(10), 20)).all()
        assert np.isnan(core.gap_closing(np.ones(100), np.ones(100), 20)).all()
