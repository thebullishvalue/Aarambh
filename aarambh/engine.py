"""The fair value engine: no UI, no I/O.

    1. Mathematical primitives   OU estimate, leaky integrator, DFA Hurst, z-scores
    2. Signal statistics         placebo test, Holm adjustment, conviction classes
    3. FairValueEngine           walk-forward ensemble and everything derived from it
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LinearRegression, RidgeCV

from logger_config import console

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning)

# ── Optional Dependencies ────────────────────────────────────────────────────

try:
    from statsmodels.tsa.stattools import adfuller, kpss
    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

# Engine defaults
LOOKBACK_WINDOWS = (5, 10, 20, 50, 100)
MIN_TRAIN_SIZE = 20
MAX_TRAIN_SIZE = 500
REFIT_INTERVAL = 5
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
HUBER_EPSILON = 1.35
HUBER_MAX_ITER = 500
# Tight enough that a tighter one changes nothing. At 1e-2 the fit stopped early, and a
# single fair value was up to 0.8 PE points away from the model it is said to come from.
ELASTICNET_TOL = 1e-6
ELASTICNET_MAX_ITER = 20_000
DECAY_HALF_LIFE = 252.0  # training rows lose half their weight every ~1 year
ENSEMBLE_MEMBERS = ("ridge", "huber", "elasticnet", "pca_wls")
WEIGHT_WINDOW = 60       # trailing out-of-sample rows used to weight members
WEIGHT_MIN_ROWS = 10
WEIGHT_FLOOR = 0.05
OU_PROJECTION_DAYS = 90
OU_WINDOW = 252          # rows behind the "current" half-life
MIN_DATA_POINTS = 80
FORWARD_HORIZONS = (5, 10, 20)
SIGNIFICANCE = 0.05                          # adjusted p-value below which a record counts as evidence
FAMILY_SIZE = 2 * len(FORWARD_HORIZONS)      # BUY and SELL at every horizon are judged together
FAMILY_LEVEL = SIGNIFICANCE / FAMILY_SIZE    # what the first of them has to beat
PERFORMANCE_BURN_IN = 80  # rows skipped before scoring signals
PLACEBO_MIN_SHIFT = 60
SIMPLE_RULE_HALF_LIFE = 60  # model-free yardstick: target vs its own trailing average

# A one-day target move this much larger than the benchmark's is a change in how
# the ratio is defined, not in valuation. On the NIFTY sheet it isolates exactly
# one row: 31 Mar 2021 (PE 40.43 -> 33.20, index -1%), when NSE moved the index PE
# to consolidated earnings. Left alone it produced weeks of false BUY signals.
# NSE did the same to PB on 29 Sep 2023 (4.43 -> 3.46, index +1.7%), which as a predictor
# cut fair value by 3 points overnight and produced six weeks of false SELL signals.
DEFINITION_BREAK_LIMIT = 0.10
# ... and only for a series whose usual daily distance from the benchmark is this many
# times smaller. PE and PB: 0.03% and 0.13% a day. Market breadth: 4% and up.
DEFINITION_BREAK_SIGMAS = 10
DIVERGENCE_RECENT_ROWS = 5

# Signal thresholds (conviction score → signal mapping)
CONVICTION_STRONG = 60
CONVICTION_MODERATE = 40
CONVICTION_WEAK = 20

# Z-score zone boundaries
Z_EXTREME = 2.0
Z_THRESHOLD = 1.0

# Trailing window used to estimate the residual's scale (sigma) for z-scoring.
# Deliberately decoupled from the lookback windows: a lookback sets the reference
# LEVEL (how far is today from its recent typical value) while scale needs many
# observations to estimate. Sharing one window for both made a 5D z-score and a
# 100D z-score incommensurable -- five consecutive days of a persistent series hold
# almost no independent variation, so sigma was tiny and z exploded. One common
# scale puts all lookbacks in the same units, which is what aggregating them into a
# breadth percentage assumes.
Z_SCALE_WINDOW = 250
Z_SCALE_MIN_PERIODS = 60

# Default predictors for NIFTY50 use case, mirroring the source sheet's own picks.
#
# PB and DY share the index price with PE. With them in, fair value moves with
# price, so the gap mostly measures earnings against book value and dividends;
# without them it measures PE against yields and breadth. Neither has a proven
# edge, and the difference between them is not statistically distinguishable
# (20-day BUY excess +1.61% vs +0.82%, p = 0.23). It is a choice of question.
DEFAULT_PREDICTORS = (
    "AD_RATIO", "COUNT", "REL_AD_RATIO", "REL_BREADTH",
    "IN10Y", "IN02Y", "IN30Y", "INIRYY", "REPO",
    "US02Y", "US10Y", "US30Y", "NIFTY50_DY", "NIFTY50_PB",
)

# A predictor correlated with the target or its reciprocal at or above this is the
# target restated (an earnings-yield column is exactly 1/PE), and blocks the run.
# On the source sheet 1/PE, rounded to two decimals, never falls below 0.998 in any
# window of 80 rows or more. PB, which is no restatement, passes 0.95 in a fifth of
# one-year windows and 0.99 in none, so at 0.95 a short sheet was refused for nothing.
CIRCULARITY_CORR_LIMIT = 0.99

# Benchmark price column used to validate signals against forward RETURNS rather
# than forward change in the target. A fair-value signal on a PE ratio is only
# interesting if it says something about the index.
DEFAULT_BENCHMARK = "NIFTY"

# Leaky integrator behind smoothed conviction ("DDM" is its historical name)
DDM_LEAK_RATE = 0.08
# Unity gain: the filter smooths the raw conviction series without rescaling it, so
# ConvictionScore stays on the same 0-100 scale as the CONVICTION_* thresholds above.
# (Was 0.15 against a state update that omitted the leak factor on the drift term,
# which amplified the series ~1.875x and made "STRONG" fire at ~32 raw breadth.)
DDM_DRIFT_SCALE = 1.0
DDM_LONG_RUN_VAR = 100.0  # Seed for the EWMA innovation variance


# ══════════════════════════════════════════════════════════════════════════════
# MATHEMATICAL PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════

def ornstein_uhlenbeck_estimate(
    series: np.ndarray,
    dt: float = 1.0,
) -> tuple[float, float, float]:
    """Estimate OU parameters from a bias-corrected AR(1) regression.

    Model: dx = θ(μ − x)dt + σdW, whose exact discretisation is an AR(1) with
    a = exp(−θ·dt) and innovation variance σ²(1 − a²)/(2θ).

    OLS underestimates ``a`` by about (1 + 3a)/n (Kendall, 1954), so the
    correction ADDS that amount. This is the first-order Kendall correction, not
    Andrews' (1993) exact median-unbiased estimator.

    Returns:
        (theta, mu, sigma) — mean-reversion speed, equilibrium level, volatility.
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x) - 1

    if n < 19:
        scale = float(np.std(x)) if len(x) > 1 else 1.0
        return 0.05, 0.0, max(scale, 1e-6)

    lag, curr = x[:-1], x[1:]
    lag_c = lag - lag.mean()
    denom = float(lag_c @ lag_c)
    if denom < 1e-12:
        return 0.05, float(np.mean(x)), 1e-6

    a_ols = float(lag_c @ (curr - curr.mean())) / denom
    a = float(np.clip(a_ols + (1 + 3 * a_ols) / n, 1e-3, 0.999))
    theta = -np.log(a) / dt

    # The sample mean stays well-behaved as a → 1, where b/(1 − a) explodes.
    mu = float(np.mean(x))
    innovations = (curr - mu) - a * (lag - mu)
    sigma = float(np.std(innovations)) * np.sqrt(2 * theta / (1 - a ** 2))

    return float(theta), mu, max(float(sigma), 1e-6)


def gap_closing(actual: np.ndarray, fair: np.ndarray, horizon: int) -> tuple[float, float]:
    """How a gap closes: the share of it the target covers within ``horizon`` rows by moving to fair
    value, and the share fair value covers by moving to the target.

    A half-life says that a gap closes, not who does the closing, and only the first is what "cheap"
    promises. Each share is the least-squares slope of that side's later move on today's gap; the two
    add up to the closing of the gap itself. Negative means the side moves away.
    """
    y, p = np.asarray(actual, dtype=np.float64), np.asarray(fair, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) <= 2 * horizon:
        return float("nan"), float("nan")
    gap = (y - p)[:-horizon]
    gap = gap - gap.mean()
    size = float(gap @ gap)
    if size < 1e-12:
        return float("nan"), float("nan")
    return (-float(gap @ (y[horizon:] - y[:-horizon])) / size, float(gap @ (p[horizon:] - p[:-horizon])) / size)


def drift_diffusion_filter(
    observations: np.ndarray,
    leak_rate: float = DDM_LEAK_RATE,
    drift_scale: float = DDM_DRIFT_SCALE,
    long_run_var: float = DDM_LONG_RUN_VAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leaky evidence integrator with EWMA innovation variance.

    State (unity steady-state gain)::

        state_t = (1 - λ)·state_{t-1} + λ·drift_t,    drift_t = scale·obs_t

    A constant input c settles at scale·c, so with ``scale = 1`` the filtered
    series stays on the same scale as its input. The previous form omitted λ on
    the drift term, giving a steady-state gain of scale/λ = 1.875 — the filter
    amplified where its own docstring said it normalised.

    Innovation variance (EWMA)::

        σ²_t = (1 - λ)·σ²_{t-1} + λ·(drift_t - state_{t-1})²

    The value returned is the standard error of the exponentially-weighted mean,
    σ²_state = σ²·λ/(2-λ), so ``state ± 1.96·√var`` is an interval for the
    smoothed level that widens when the raw series thrashes around the smoothed
    path and narrows when they agree. The previous recursion converged to
    ``long_run_var`` regardless of the data, making the band a constant-width
    decoration carrying no information.

    Note: this is a leaky integrator, not a sequential probability ratio test.
    There is no likelihood ratio and no decision boundary; ``gains`` is a dummy
    kept for signature compatibility.

    Returns:
        (filtered_state, dummy_gains, state_variances)
    """
    obs = np.asarray(observations, dtype=np.float64)
    n = len(obs)
    if n == 0:
        return np.array([]), np.array([]), np.array([])

    seed = obs[:min(20, n)]
    seed = seed[np.isfinite(seed)]
    state = float(np.mean(seed)) * drift_scale if seed.size else 0.0

    innov_var = float(long_run_var)
    se_factor = leak_rate / (2.0 - leak_rate)  # var of an EWMA of iid innovations

    filtered = np.zeros(n)
    variances = np.zeros(n)
    filtered[0] = state
    variances[0] = max(innov_var * se_factor, 1e-6)

    for i in range(1, n):
        evidence = obs[i] if np.isfinite(obs[i]) else 0.0
        drift = evidence * drift_scale

        innovation = drift - state
        state += leak_rate * innovation  # == (1 - λ)·state + λ·drift
        innov_var = (1.0 - leak_rate) * innov_var + leak_rate * innovation * innovation

        filtered[i] = state
        variances[i] = max(innov_var * se_factor, 1e-6)

    return filtered, np.zeros(n), variances


def hurst_dfa(series: np.ndarray, min_scale: int = 10) -> float:
    """Hurst exponent of a LEVEL series, by Detrended Fluctuation Analysis.

    DFA (Peng et al., 1994) is run on the series' increments, over log-spaced
    window sizes from ``min_scale`` to n/4. Running it on the levels instead makes
    any stationary series read ≈ 0.5, which looks like a random walk.

    Returns:
        H < 0.5 → moves tend to reverse, ≈ 0.5 → random walk, > 0.5 → trending.
        0.5 when the series is too short to say.
    """
    x = np.asarray(series, dtype=np.float64)
    steps = np.diff(x[np.isfinite(x)])
    n = len(steps)
    max_scale = n // 4
    if max_scale < 2 * min_scale:
        return 0.5

    profile = np.cumsum(steps - steps.mean())
    log_scales, log_fluctuations = [], []

    for scale in np.unique(np.geomspace(min_scale, max_scale, 16).astype(int)):
        windows = profile[: n // scale * scale].reshape(-1, scale)
        t = np.arange(scale) - (scale - 1) / 2
        centred = windows - windows.mean(axis=1, keepdims=True)
        slopes = centred @ t / (t @ t)
        fluctuation = np.sqrt(np.mean((centred - np.outer(slopes, t)) ** 2))
        if fluctuation > 1e-12:
            log_scales.append(np.log(scale))
            log_fluctuations.append(np.log(fluctuation))

    if len(log_scales) < 3:
        return 0.5
    slope = stats.linregress(log_scales, log_fluctuations).slope
    return float(np.clip(slope, 0.0, 1.0))




def compute_conformal_zscores(
    series: np.ndarray,
    window: int,
    min_periods: int = 5,
    alpha: float = 0.05,
    scale_window: int = Z_SCALE_WINDOW,
    scale_min_periods: int = Z_SCALE_MIN_PERIODS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conformal prediction-based z-scores with fat-tail adjustment.

    Uses empirical quantiles instead of mean/std for robustness to fat tails.
    Everything is strictly backward-looking: the current point is excluded from
    both the level and the scale window.

    The reference LEVEL comes from the `window` (lookback) and the SCALE from a
    longer common `scale_window`. Keeping them separate is what makes z-scores
    comparable across lookbacks -- see Z_SCALE_WINDOW. Pass
    ``scale_window=window`` to recover the single-window behaviour.

    Returns:
        (z_scores, lower_bound, upper_bound) at conformal level 1-alpha.
    """
    s = pd.Series(np.asarray(series, dtype=np.float64))
    s = s.where(np.isfinite(s))
    n = len(s)
    row = np.arange(n)

    def trailing(size: int):
        return s.rolling(size, min_periods=1)

    def before(values: pd.Series) -> np.ndarray:  # EXCLUDE the current point (no look-ahead)
        return values.shift(1).to_numpy()

    formed = (row >= window) & (np.nan_to_num(before(trailing(window).count())) >= min_periods)

    # Scale from a longer trailing window, expanding until it is filled; the lookback's own
    # window stands in while too few of those rows hold a value.
    scale_rows = np.nan_to_num(before(trailing(scale_window).count()))
    short = scale_rows < np.minimum(scale_min_periods, row)

    def scale_quantile(q: float) -> np.ndarray:
        return np.where(short, before(trailing(window).quantile(q)), before(trailing(scale_window).quantile(q)))

    # The denominator MUST be an interquartile range: IQR / 1.349 is the standard robust
    # estimator of sigma under normality. The alpha-level range (2.5-97.5) spans ~3.92
    # sigma, which shrank every z-score by ~2.9x and by a different amount per lookback.
    iqr = scale_quantile(0.75) - scale_quantile(0.25)
    level = before(trailing(window).median())
    with np.errstate(divide="ignore", invalid="ignore"):
        z_scores = np.where(formed & (iqr > 1e-10), (s.to_numpy() - level) / (iqr / 1.349), np.nan)
    lower_bounds = np.where(formed, before(trailing(window).quantile(alpha / 2)), np.nan)
    upper_bounds = np.where(formed, before(trailing(window).quantile(1 - alpha / 2)), np.nan)

    return z_scores, lower_bounds, upper_bounds


# ══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES (DRY)
# ══════════════════════════════════════════════════════════════════════════════

def _classify_zones(z_scores: np.ndarray) -> np.ndarray:
    """Map z-scores to valuation zone labels."""
    condlist = [
        z_scores > Z_EXTREME,
        z_scores > Z_THRESHOLD,
        z_scores > -Z_THRESHOLD,
        z_scores > -Z_EXTREME
    ]
    choicelist = [
        "Extreme Over",
        "Overvalued",
        "Fair Value",
        "Undervalued"
    ]
    zones = np.select(condlist, choicelist, default="Extreme Under")
    np.putmask(zones, np.isnan(z_scores), "N/A")
    return zones


def _detect_crossover_signals(z_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect z-score threshold crossovers as discrete signals."""
    n = len(z_scores)
    if n < 2:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)

    z_curr = z_scores[1:]
    z_prev = z_scores[:-1]

    valid = np.isfinite(z_curr) & np.isfinite(z_prev)

    buy_cond = valid & (z_curr < -Z_THRESHOLD) & (z_prev >= -Z_THRESHOLD)
    sell_cond = valid & (z_curr > Z_THRESHOLD) & (z_prev <= Z_THRESHOLD)

    buy_signals = np.zeros(n, dtype=bool)
    sell_signals = np.zeros(n, dtype=bool)

    buy_signals[1:] = buy_cond
    sell_signals[1:] = sell_cond

    return buy_signals, sell_signals


def signal_edge(forward: np.ndarray, active: np.ndarray, horizon: int, level: float = FAMILY_LEVEL) -> dict[str, float]:
    """Forward return on signal days versus all days, with a placebo p-value.

    Signals arrive in runs lasting weeks and forward windows overlap, so the day
    count wildly overstates the evidence. The test slides the whole signal history
    along the return history through every offset. Each offset is a placebo with
    exactly the same number of days and the same clustering but no information, and
    the p-value is the share of placebos with an edge at least this large, in
    either direction.

    ``episodes`` counts signal runs more than one horizon apart: the honest
    sample size. ``excess`` is measured against holding throughout.
    ``luck_limit`` is the excess, in either direction, that puts the p-value at
    ``level``: beyond it the p-value is lower, inside it is not.
    """
    f = np.asarray(forward, dtype=np.float64)
    on = np.asarray(active, dtype=bool)
    ok = np.isfinite(f)
    f, on = f[ok], on[ok]
    n, k = len(f), int(on.sum())

    days = np.flatnonzero(on)
    result = {
        "count": k,
        "episodes": int(1 + np.sum(np.diff(days) > horizon)) if k else 0,
        "avg": float(f[on].mean()) if k else 0.0,
        "excess": float(f[on].mean() - f.mean()) if k else 0.0,
        "p_value": 1.0,
        "luck_limit": float("nan"),
    }
    if result["episodes"] < 3 or k == n:
        return result

    # Circular cross-correlation gives the edge at every offset at once.
    spectrum = np.fft.rfft(f - f.mean()) * np.conj(np.fft.rfft(on.astype(float)))
    edges = np.fft.irfft(spectrum, n) / k
    skip = min(PLACEBO_MIN_SHIFT, n // 10)  # near-zero offsets are not placebos
    placebo = np.abs(edges[skip : n - skip + 1])
    result["p_value"] = float((1 + np.sum(placebo >= abs(result["excess"]) - 1e-12)) / (1 + len(placebo)))
    beaten_by = max(int(np.ceil(level * (1 + len(placebo)))) - 2, 0)      # placebos that may do as well
    result["luck_limit"] = float(np.sort(placebo)[::-1][beaten_by])
    return result


def signal_episodes(conviction: np.ndarray, gap: int = FORWARD_HORIZONS[-1]) -> list[dict]:
    """Group BUY and SELL days into episodes, joining days at most `gap` rows apart."""
    calls = np.array([classify_conviction(s)[0] for s in conviction])
    episodes = []
    for side in ("BUY", "SELL"):
        days = np.flatnonzero(calls == side)
        if len(days):
            for run in np.split(days, np.flatnonzero(np.diff(days) > gap) + 1):
                episodes.append({"signal": side, "start": int(run[0]), "end": int(run[-1]), "days": len(run)})
    return sorted(episodes, key=lambda e: e["start"])


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment for testing several hypotheses at once."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted.tolist()


def classify_conviction(score: float) -> tuple[str, str, str]:
    """Map bounded conviction to (signal, strength, regime).

    The single definition used by the signal card, the regime column, the
    interpretation text and the track record, so what is measured is what is shown.
    """
    magnitude = abs(score)
    if not magnitude > CONVICTION_WEAK:
        return "HOLD", "NEUTRAL", "NEUTRAL"
    strength = (
        "STRONG" if magnitude > CONVICTION_STRONG
        else "MODERATE" if magnitude > CONVICTION_MODERATE
        else "WEAK"
    )
    signal, zone = ("BUY", "OVERSOLD") if score < 0 else ("SELL", "OVERBOUGHT")
    return signal, strength, f"STRONGLY {zone}" if strength == "STRONG" else zone


def find_circular_predictors(
    data: pd.DataFrame,
    target: str,
    features: list[str],
    limit: float = CIRCULARITY_CORR_LIMIT,
) -> list[tuple[str, float]]:
    """Flag predictors that restate the target rather than explain it.

    Checks each predictor against the target and against its reciprocal, because
    the common trap is a column that is algebraically the target inverted (an
    earnings-yield column against a PE target is exactly 1/PE). Such a predictor
    produces a fair value that is the target by construction, a near-perfect R²
    that reads as model quality, and a residual that is rounding error.

    Sharing a price term is NOT by itself circular: on the 2006-2026 NIFTY sheet
    corr(PE, PB) = 0.28, because ROE moves over two decades. The threshold is set
    to catch identities, not family resemblance.

    Returns:
        [(feature_name, correlation), ...] for predictors at or above `limit`,
        strongest first.
    """
    if target not in data.columns:
        return []

    y = pd.to_numeric(data[target], errors="coerce")
    flagged: list[tuple[str, float]] = []

    for feat in features:
        if feat not in data.columns or feat == target:
            continue
        x = pd.to_numeric(data[feat], errors="coerce")
        pair = pd.concat([y, x], axis=1).dropna()
        if len(pair) < 30:
            continue
        y_v, x_v = pair.iloc[:, 0], pair.iloc[:, 1]

        corr = abs(y_v.corr(x_v))
        # Also test the reciprocal, guarding against division by ~zero
        if (x_v.abs() > 1e-9).all():
            corr = max(corr, abs(y_v.corr(1.0 / x_v)))

        if np.isfinite(corr) and corr >= limit:
            flagged.append((feat, float(corr)))

    return sorted(flagged, key=lambda t: -t[1])


def _apply_conviction_bounds(score: float, max_bound: float = 100.0) -> float:
    """Apply soft bounds to conviction score via tanh transformation."""
    return max_bound * np.tanh(score / max_bound)


def score_residual(residual: np.ndarray) -> pd.DataFrame:
    """Turn a residual series into z-scores, zones, breadth and conviction."""
    out: dict = {}
    lookbacks = [lb for lb in LOOKBACK_WINDOWS if len(residual) >= lb]
    for lb in lookbacks:
        z, _, _ = compute_conformal_zscores(residual, window=lb, min_periods=max(lb // 2, 5))
        out[f"Z_{lb}"] = z
        out[f"Zone_{lb}"] = _classify_zones(z)
        out[f"Buy_{lb}"], out[f"Sell_{lb}"] = _detect_crossover_signals(z)

    z_all = np.vstack([out[f"Z_{lb}"] for lb in lookbacks])
    share = 100 / len(lookbacks)
    with np.errstate(invalid="ignore"):  # NaN compares False: no history, no vote
        out["OversoldBreadth"] = (z_all <= -Z_THRESHOLD).sum(axis=0) * share
        out["OverboughtBreadth"] = (z_all > Z_THRESHOLD).sum(axis=0) * share
        out["ExtremeOversold"] = (z_all <= -Z_EXTREME).sum(axis=0) * share
        out["ExtremeOverbought"] = (z_all > Z_EXTREME).sum(axis=0) * share
    out["BuySignalBreadth"] = np.sum([out[f"Buy_{lb}"] for lb in lookbacks], axis=0)
    out["SellSignalBreadth"] = np.sum([out[f"Sell_{lb}"] for lb in lookbacks], axis=0)

    seen = np.isfinite(z_all).sum(axis=0)
    out["AvgZ"] = np.nansum(z_all, axis=0) / np.maximum(seen, 1)

    # Breadth already counts extremes once, so 0.5 more weights them 1.5x.
    out["ConvictionRaw"] = (
        out["OverboughtBreadth"] - out["OversoldBreadth"]
        + 0.5 * (out["ExtremeOverbought"] - out["ExtremeOversold"])
    )

    filtered, _gains, variances = drift_diffusion_filter(out["ConvictionRaw"])
    half_width = 1.96 * np.sqrt(np.maximum(variances, 0))
    out["ConvictionScore"] = filtered
    out["ConvictionBounded"] = _apply_conviction_bounds(filtered)
    out["ConvictionUpper"] = _apply_conviction_bounds(filtered + half_width)
    out["ConvictionLower"] = _apply_conviction_bounds(filtered - half_width)
    out["Regime"] = [classify_conviction(s)[2] for s in out["ConvictionBounded"]]
    return pd.DataFrame(out)


# ══════════════════════════════════════════════════════════════════════════════
# FAIR VALUE BREADTH ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class FairValueEngine:
    """Walk-forward fair value engine with multi-lookback breadth analytics.

    Pipeline:
        1. Rolling-window ensemble regression (Ridge, Huber, ElasticNet, PCA+WLS)
        2. Residual scored against five lookbacks: z-scores, zones, breadth
        3. Breadth smoothed into bounded conviction by a leaky integrator
        4. OU half-life and projection, ADF/KPSS, DFA Hurst
        5. Swing-based divergence detection
        6. Track record against forward returns, next to a model-free yardstick
    """

    def __init__(self) -> None:
        self.ts_data: pd.DataFrame = pd.DataFrame()
        self.model_stats: dict = {}
        self.ou_params: dict = {}
        self.ou_projection: np.ndarray = np.array([])
        self.ou_projection_upper: np.ndarray = np.array([])
        self.ou_projection_lower: np.ndarray = np.array([])
        self.hurst: float = 0.5
        self.latest_feature_impacts: dict = {}
        self.benchmark: np.ndarray | None = None

    # ── Public API ────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
        progress_callback=None,
        benchmark: np.ndarray | None = None,
    ) -> FairValueEngine:
        """Run the full walk-forward pipeline. Deterministic: same input, same output.

        Args:
            X: Predictors. NaN means "not available yet"; a predictor joins the
                model once it has a full training window of history.
            progress_callback: Called as ``callback(fraction, text)`` with a
                non-decreasing fraction ending at 1.0.
            benchmark: Optional price level aligned with `y` (e.g. the index close).
                When given, signals are scored against forward RETURNS on it instead
                of against forward change in the target.
        """
        report = progress_callback or (lambda fraction, text: None)

        X = np.asarray(X, dtype=np.float64)
        self.feature_names = feature_names or [f"X{i}" for i in range(X.shape[1])]
        self.n_samples = len(y)
        self.y = np.asarray(y, dtype=np.float64).copy()
        self.benchmark = None if benchmark is None else np.asarray(benchmark, dtype=float).copy()

        self._walk_forward_regression(X, self.y, report)
        self.residuals = self.y - self.predictions

        report(0.96, "Scoring the Signals")
        self._compute_model_stats()
        self._compute_signals()
        self._find_pivots()
        self._compute_divergences()
        self._compute_forward_changes()

        report(0.98, "Running Diagnostics")
        self._compute_ou_diagnostics()
        self.hurst = hurst_dfa(self.residuals)

        report(1.0, "Analysis Complete")
        return self

    def get_current_signal(self) -> dict:
        """Derive the current composite signal from the latest observation."""
        ts = self.ts_data
        current = ts.iloc[-1]
        conviction = float(current["ConvictionBounded"])
        signal, strength, regime = classify_conviction(conviction)

        # "Agreement" is how many lookbacks currently back the call. It is not a
        # probability that the call is right.
        if signal == "HOLD":
            agreement = "HIGH" if abs(conviction) < 10 else "MEDIUM"
        else:
            breadth = current["OversoldBreadth" if signal == "BUY" else "OverboughtBreadth"]
            agreement = "HIGH" if breadth >= 80 else "MEDIUM" if breadth >= 60 else "LOW"

        recent = ts.tail(DIVERGENCE_RECENT_ROWS)
        return {
            "signal": signal,
            "strength": strength,
            "agreement": agreement,
            "conviction_score": conviction,
            "conviction_upper": current["ConvictionUpper"],
            "conviction_lower": current["ConvictionLower"],
            "regime": regime,
            "oversold_breadth": current["OversoldBreadth"],
            "overbought_breadth": current["OverboughtBreadth"],
            "residual": current["Residual"],
            "fair_value": current["FairValue"],
            "actual": current["Actual"],
            "avg_z": current["AvgZ"],
            "model_spread": current["ModelSpread"],
            "has_bullish_div": bool(recent["BullishDiv"].any()),
            "has_bearish_div": bool(recent["BearishDiv"].any()),
            "ou_half_life": self.ou_params["half_life"],
            "ou_half_life_full": self.ou_params["half_life_full"],
            "adf_pvalue": self.ou_params["adf_pvalue"],
            "kpss_pvalue": self.ou_params["kpss_pvalue"],
            "hurst": self.hurst,
            "theta_stable": self.ou_params["theta_stable"],
            "target_closes": self.ou_params["target_closes"],
            "fair_closes": self.ou_params["fair_closes"],
            "closes_by_quarter": self.ou_params["closes_by_quarter"],
        }

    def get_model_stats(self) -> dict:
        return self.model_stats

    def get_signal_performance(self) -> dict:
        """Track record of the live BUY/SELL rule at each forward horizon.

        With a benchmark, figures are benchmark returns; without one they are forward
        changes in the target, a weaker claim, and ``basis`` says which. SELL excess is
        signed so that positive means the signal was right. ``p_adjusted`` is
        Holm-adjusted across all horizons and both sides.

        ``simple`` is the BUY record of a rule with no model in it: the target against
        its own trailing average, scored through the same pipeline. If the model cannot
        beat that, its complexity is not earning anything.
        """
        ts = self.ts_data
        use_returns = f"FwdRet_{FORWARD_HORIZONS[0]}" in ts.columns
        prefix = "FwdRet_" if use_returns else "FwdChg_"
        burn_in = min(PERFORMANCE_BURN_IN, len(ts))

        scores = ts["ConvictionBounded"].to_numpy()[burn_in:]
        simple = ts["SimpleRuleConviction"].to_numpy()[burn_in:]

        results: dict = {}
        for period in FORWARD_HORIZONS:
            fwd = ts[f"{prefix}{period}"].to_numpy()[burn_in:]
            sell = signal_edge(fwd, scores > CONVICTION_WEAK, period)
            sell["excess"] = -sell["excess"]
            results[period] = {
                "basis": "benchmark return" if use_returns else "target change",
                "bench_avg": float(np.nanmean(fwd)) if np.isfinite(fwd).any() else 0.0,
                "buy": signal_edge(fwd, scores < -CONVICTION_WEAK, period),
                "sell": sell,
                "simple": signal_edge(fwd, simple < -CONVICTION_WEAK, period),
            }

        sides = [results[h][side] for h in FORWARD_HORIZONS for side in ("buy", "sell")]
        for side, adjusted in zip(sides, holm_adjust([s["p_value"] for s in sides]), strict=True):
            side["p_adjusted"] = adjusted

        # Holm asks less of the rest once some have passed. The reach of chance that is drawn
        # follows it, so that a dot beyond its bar and a verdict of "reliable" are the same thing.
        passed = sum(s["p_adjusted"] < SIGNIFICANCE for s in sides)
        if passed:
            level = SIGNIFICANCE / max(FAMILY_SIZE - passed, 1)
            for period in FORWARD_HORIZONS:
                fwd = ts[f"{prefix}{period}"].to_numpy()[burn_in:]
                for side, active in (("buy", scores < -CONVICTION_WEAK), ("sell", scores > CONVICTION_WEAK)):
                    results[period][side]["luck_limit"] = signal_edge(fwd, active, period, level)["luck_limit"]
        return results

    # ── Private: Walk-Forward Regression ──────────────────────────────────

    def _walk_forward_regression(self, X: np.ndarray, y: np.ndarray, report) -> None:
        """Rolling-window ensemble, refit every REFIT_INTERVAL rows.

        Each block of rows is predicted by models trained only on earlier rows. The
        refit schedule is fixed rather than derived from the sample length, so adding
        a new day never changes past fair values.
        """
        n = self.n_samples
        self.predictions = np.full(n, np.nan)
        self.model_spread = np.full(n, np.nan)
        member_preds = np.full((n, len(ENSEMBLE_MEMBERS)), np.nan)

        ages = np.arange(MAX_TRAIN_SIZE - 1, -1, -1)
        decay = np.exp(-np.log(2) / DECAY_HALF_LIFE * ages)

        starts = range(MIN_TRAIN_SIZE, n, REFIT_INTERVAL)
        for i, start in enumerate(starts):
            end = min(start + REFIT_INTERVAL, n)
            lo = max(0, start - MAX_TRAIN_SIZE)

            # A series that starts late joins once it covers enough of the window,
            # and the window is then trimmed to the rows where all are present.
            history = np.isfinite(X[lo:start]).sum(axis=0)
            needed = max(MIN_TRAIN_SIZE, (start - lo) // 2)
            usable = (history >= needed) & np.isfinite(X[start:end]).all(axis=0)
            if usable.any():
                lo = start - int(history[usable].min())
            X_train, y_train = X[lo:start], y[lo:start]
            usable[usable] = X_train[:, usable].std(axis=0) > 1e-8
            if usable.any():
                centre = X_train[:, usable].mean(axis=0)
                scale = X_train[:, usable].std(axis=0)
                coefs, intercepts = self._fit_ensemble(
                    (X_train[:, usable] - centre) / scale, y_train, decay[-len(y_train):]
                )
                member_preds[start:end] = (X[start:end, usable] - centre) / scale @ coefs.T + intercepts
                weights = self._ensemble_weights(member_preds, y, start)
                weights = np.where(np.isfinite(intercepts), weights, 0.0)

                if weights.sum() > 0:
                    weights /= weights.sum()
                    live = weights > 0
                    block = member_preds[start:end][:, live]
                    self.predictions[start:end] = block @ weights[live]
                    self.model_spread[start:end] = block.std(axis=1)
                    self._record_feature_impacts(start, usable, weights[live] @ coefs[live])

            # A block no model could fit falls back to the training mean.
            missing = np.arange(start, end)[~np.isfinite(self.predictions[start:end])]
            self.predictions[missing] = y_train.mean()
            self.model_spread[missing] = 0.0

            if i % 20 == 0:
                report(0.95 * (end / n), f"Walking Forward · {end:,} of {n:,} rows")

    @staticmethod
    def _ensemble_weights(member_preds: np.ndarray, y: np.ndarray, start: int) -> np.ndarray:
        """Inverse-MAE weights from each member's own past out-of-sample errors.

        Scoring members on rows they were trained on would reward overfitting. Weights
        are equal until WEIGHT_MIN_ROWS out-of-sample errors exist, and every member
        keeps at least WEIGHT_FLOOR.
        """
        lo = max(MIN_TRAIN_SIZE, start - WEIGHT_WINDOW)
        errors = np.abs(member_preds[lo:start] - y[lo:start, None])
        errors = errors[np.isfinite(errors).all(axis=1)]
        k = member_preds.shape[1]
        if len(errors) < WEIGHT_MIN_ROWS:
            return np.full(k, 1.0 / k)
        inverse = 1.0 / np.maximum(errors.mean(axis=0), 1e-6)
        return WEIGHT_FLOOR + (1 - k * WEIGHT_FLOOR) * inverse / inverse.sum()

    @staticmethod
    def _fit_ensemble(
        Z: np.ndarray, y: np.ndarray, weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit every ensemble member on standardised predictors.

        All members are linear, so each reduces to a coefficient row and an intercept.
        A member that fails to fit gets a NaN intercept and is given zero weight.

        Returns:
            (coefficients [member × predictor], intercepts [member]).
        """
        def ridge():
            m = RidgeCV(alphas=list(RIDGE_ALPHAS)).fit(Z, y, sample_weight=weights)
            return m.coef_, m.intercept_

        def huber():
            m = HuberRegressor(epsilon=HUBER_EPSILON, max_iter=HUBER_MAX_ITER, tol=1e-3)
            m.fit(Z, y, sample_weight=weights)
            return m.coef_, m.intercept_

        def elasticnet():
            # Cyclic coordinate descent: "random" selection made results differ per run.
            m = ElasticNetCV(l1_ratio=[0.5, 0.9, 1.0], n_alphas=10, cv=2,
                             max_iter=ELASTICNET_MAX_ITER, tol=ELASTICNET_TOL, selection="cyclic")
            m.fit(Z, y, sample_weight=weights)
            return m.coef_, m.intercept_

        def pca_wls():
            pca = PCA(n_components=0.95, svd_solver="full")
            scores = pca.fit_transform(Z)
            m = LinearRegression().fit(scores, y, sample_weight=weights)
            coef = m.coef_ @ pca.components_
            return coef, m.intercept_ - coef @ pca.mean_

        fitters = {"ridge": ridge, "huber": huber, "elasticnet": elasticnet, "pca_wls": pca_wls}
        coefs = np.zeros((len(ENSEMBLE_MEMBERS), Z.shape[1]))
        intercepts = np.full(len(ENSEMBLE_MEMBERS), np.nan)

        for row, name in enumerate(ENSEMBLE_MEMBERS):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    coef, intercept = fitters[name]()
                if np.isfinite(coef).all() and np.isfinite(intercept):
                    coefs[row], intercepts[row] = coef, intercept
            except (ValueError, np.linalg.LinAlgError) as e:
                console.warning(f"{name} fit failed: {e}")
        return coefs, intercepts


    def _record_feature_impacts(self, row: int, usable: np.ndarray, coefs: np.ndarray) -> None:
        """Store each predictor's share of the ensemble's standardised coefficients."""
        magnitude = np.abs(coefs)
        if magnitude.sum() < 1e-12:
            return
        names = np.asarray(self.feature_names)[usable]
        impacts = {str(k): float(v) for k, v in zip(names, magnitude / magnitude.sum() * 100, strict=True)}
        self.latest_feature_impacts = dict(sorted(impacts.items(), key=lambda kv: -kv[1]))

    # ── Private: Analytics Pipeline ───────────────────────────────────────

    def _compute_model_stats(self) -> None:
        """Fit statistics over the walk-forward rows only."""
        y, p = self.y[MIN_TRAIN_SIZE:], self.predictions[MIN_TRAIN_SIZE:]
        sse = float(np.sum((y - p) ** 2))
        persistence = self.y[MIN_TRAIN_SIZE - 1 : -1]

        self.model_stats = {
            "r2_oos": 1 - sse / max(float(np.sum((y - y.mean()) ** 2)), 1e-10),
            # Fair value uses SAME-DAY predictors, so losing to yesterday's value
            # (Welch & Goyal's benchmark) is not excused by it being a harder task.
            "r2_vs_rw": 1 - sse / max(float(np.sum((y - persistence) ** 2)), 1e-10),
            "rmse_oos": float(np.sqrt(np.mean((y - p) ** 2))),
            "mae_oos": float(np.mean(np.abs(y - p))),
            "n_obs": len(y),
            "n_features": len(self.feature_names),
            "avg_model_spread": float(np.mean(self.model_spread[MIN_TRAIN_SIZE:])),
        }

    def _compute_signals(self) -> None:
        """Score the residual, and score a model-free yardstick the same way."""
        self.ts_data = pd.concat([
            pd.DataFrame({
                "Actual": self.y,
                "FairValue": self.predictions,
                "Residual": self.residuals,
                "ModelSpread": self.model_spread,
            }),
            score_residual(self.residuals),
        ], axis=1)

        trailing = pd.Series(self.y).ewm(halflife=SIMPLE_RULE_HALF_LIFE).mean().shift()
        simple = score_residual((self.y - trailing).to_numpy())
        self.ts_data["SimpleRuleConviction"] = simple["ConvictionBounded"]

    def _compute_divergences(self) -> None:
        """Swing-based divergence detection between target and residual."""
        n = len(self.ts_data)
        bull_div = np.zeros(n, dtype=bool)
        bear_div = np.zeros(n, dtype=bool)

        order = 5
        if n < order * 3:
            self.ts_data["BullishDiv"] = bull_div
            self.ts_data["BearishDiv"] = bear_div
            return

        price = np.asarray(self.y)
        residual = np.asarray(self.residuals)

        last_low_idx = -1
        last_high_idx = -1

        expanding_std = pd.Series(residual).expanding(min_periods=min(20, max(2, len(residual) // 3))).std().values

        for i in range(order * 2, n):
            window_price = price[i - 2 * order : i + 1]

            if np.argmin(window_price) == order:
                curr_low = i - order
                if last_low_idx != -1 and price[curr_low] < price[last_low_idx] \
                        and residual[curr_low] > residual[last_low_idx]:
                    if residual[curr_low] < -expanding_std[curr_low] * 0.5:
                        bull_div[i] = True
                last_low_idx = curr_low

            if np.argmax(window_price) == order:
                curr_high = i - order
                if last_high_idx != -1 and price[curr_high] > price[last_high_idx] \
                        and residual[curr_high] < residual[last_high_idx]:
                    if residual[curr_high] > expanding_std[curr_high] * 0.5:
                        bear_div[i] = True
                last_high_idx = curr_high

        self.ts_data["BullishDiv"] = bull_div
        self.ts_data["BearishDiv"] = bear_div

    def _find_pivots(self, order: int = 5) -> None:
        """Flag residual swing highs and lows on the day they are CONFIRMED.

        A swing needs ``order`` later rows to confirm, so the flag sits that many rows
        after the extreme itself. Marking the extreme would be look-ahead.
        """
        r = np.asarray(self.residuals)
        tops = np.zeros(len(r), dtype=bool)
        bottoms = np.zeros(len(r), dtype=bool)
        for i in range(MIN_TRAIN_SIZE + order * 2, len(r)):
            window = r[i - 2 * order : i + 1]
            tops[i] = np.argmax(window) == order
            bottoms[i] = np.argmin(window) == order
        self.ts_data["IsPivotTop"] = tops
        self.ts_data["IsPivotBottom"] = bottoms

    def _compute_forward_changes(self) -> None:
        """Forward % change from the NEXT row's close, so signals are tradable.

        The signal needs today's close to compute, so today's close is not a price
        anyone could have acted on. Entry is one row later.

        `FwdChg_*` is the change in the TARGET. It is not a return: PE falls on an
        earnings upgrade with price unchanged. `FwdRet_*` is the benchmark return.
        """
        n = len(self.ts_data)

        def _forward_pct(series: np.ndarray, period: int) -> np.ndarray:
            fwd = np.full(n, np.nan)
            if n > period + 1:
                entry, exit_ = series[1:-period], series[1 + period:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    change = (exit_ - entry) / np.abs(entry) * 100
                fwd[: len(change)] = np.where(np.isfinite(change), np.clip(change, -100, 100), np.nan)
            return fwd

        for period in FORWARD_HORIZONS:
            self.ts_data[f"FwdChg_{period}"] = _forward_pct(self.y, period)
            if self.benchmark is not None and len(self.benchmark) == n:
                self.ts_data[f"FwdRet_{period}"] = _forward_pct(self.benchmark, period)

    def _compute_ou_diagnostics(self) -> None:
        """Residual half-life, stationarity tests and the OU projection."""
        r = self.residuals[MIN_TRAIN_SIZE:]
        recent = r[-OU_WINDOW:]
        theta_full, _, _ = ornstein_uhlenbeck_estimate(r)
        theta, mu, sigma = ornstein_uhlenbeck_estimate(recent)

        adf_pvalue = kpss_pvalue = float("nan")
        if _HAS_STATSMODELS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # KPSS p-values are clipped to a table
                try:
                    adf_pvalue = float(adfuller(r, autolag="AIC")[1])
                    kpss_pvalue = float(kpss(r, regression="c", nlags="auto")[1])
                except (ValueError, np.linalg.LinAlgError) as e:
                    console.warning(f"Stationarity tests: {e}")

        ratio = theta / theta_full
        horizon = FORWARD_HORIZONS[-1]
        target_closes, fair_closes = gap_closing(self.y, self.predictions, horizon)
        quarters = np.array_split(np.arange(MIN_TRAIN_SIZE, self.n_samples), 4)
        self.ou_params = {
            "target_closes": target_closes, "fair_closes": fair_closes,
            "closes_by_quarter": [gap_closing(self.y[q], self.predictions[q], horizon) for q in quarters],
            "theta": theta, "mu": mu, "sigma": sigma,
            "half_life": np.log(2) / theta,
            "half_life_full": np.log(2) / theta_full,
            "theta_stable": 0.5 <= ratio <= 2.0,
            "adf_pvalue": adf_pvalue,
            "kpss_pvalue": kpss_pvalue,
        }

        # Exact OU predictive distribution: diffusion, not parameter error, dominates.
        h = np.arange(1, OU_PROJECTION_DAYS + 1)
        spread = 1.96 * sigma * np.sqrt((1 - np.exp(-2 * theta * h)) / (2 * theta))
        self.ou_projection = mu + (float(r[-1]) - mu) * np.exp(-theta * h)
        self.ou_projection_upper = self.ou_projection + spread
        self.ou_projection_lower = self.ou_projection - spread
