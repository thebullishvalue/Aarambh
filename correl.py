# -*- coding: utf-8 -*-
"""
AARAMBH (आरंभ) — Fair Value Breadth | A @thebullishvalue Product

Compares a target (by default the NIFTY 50 PE) with what its predictors imply,
measures how unusual the gap is across five lookbacks, and shows what the index
actually did after similar readings.

Layout of this file:
    1. Mathematical primitives   — OU estimate, leaky integrator, DFA Hurst, z-scores
    2. Signal statistics         — placebo test, Holm adjustment, conviction classes
    3. FairValueEngine           — walk-forward ensemble and everything derived from it
    4. Data utilities            — sheet loader, date parsing, cleaning, splicing
    5. Background analysis jobs  — one engine run per distinct input, shared by sessions
    6. UI rendering and main()
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import re
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LinearRegression, RidgeCV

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

VERSION = "3.6.0"
PRODUCT_NAME = "Aarambh"
COMPANY = "@thebullishvalue"

# Engine defaults
LOOKBACK_WINDOWS = (5, 10, 20, 50, 100)
MIN_TRAIN_SIZE = 20
MAX_TRAIN_SIZE = 500
REFIT_INTERVAL = 5
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
HUBER_EPSILON = 1.35
HUBER_MAX_ITER = 500
DECAY_HALF_LIFE = 252.0  # training rows lose half their weight every ~1 year
ENSEMBLE_MEMBERS = ("ridge", "huber", "elasticnet", "pca_wls")
WEIGHT_WINDOW = 60       # trailing out-of-sample rows used to weight members
WEIGHT_MIN_ROWS = 10
WEIGHT_FLOOR = 0.05
OU_PROJECTION_DAYS = 90
OU_WINDOW = 252          # rows behind the "current" half-life
MIN_DATA_POINTS = 80
FORWARD_HORIZONS = (5, 10, 20)
PERFORMANCE_BURN_IN = 80  # rows skipped before scoring signals
PLACEBO_MIN_SHIFT = 60
SIMPLE_RULE_HALF_LIFE = 60  # model-free yardstick: target vs its own trailing average

# A one-day target move this much larger than the benchmark's is a change in how
# the ratio is defined, not in valuation. On the NIFTY sheet it isolates exactly
# one row: 31 Mar 2021 (PE 40.43 -> 33.20, index -1%), when NSE moved the index PE
# to consolidated earnings. Left alone it produced weeks of false BUY signals.
DEFINITION_BREAK_LIMIT = 0.10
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

# Staleness
STALENESS_DAYS = 3

# Timeframe choices: label -> (calendar offset, trading rows when there are no dates)
TIMEFRAMES = {
    "1M": (pd.DateOffset(months=1), 21), "6M": (pd.DateOffset(months=6), 126),
    "1Y": (pd.DateOffset(years=1), 252), "2Y": (pd.DateOffset(years=2), 504),
    "5Y": (pd.DateOffset(years=5), 1260), "All": (None, None),
}

# Default predictors for NIFTY50 use case, mirroring the source sheet's own picks.
#
# PB and DY share the index price with PE. With them in, fair value moves with
# price, so the gap mostly measures earnings against book value and dividends;
# without them it measures PE against yields and breadth. Neither has a proven
# edge, and the difference between them is not statistically distinguishable
# (20-day BUY excess +1.41% vs +0.79%, p = 0.34). It is a choice of question.
DEFAULT_PREDICTORS = (
    "AD_RATIO", "COUNT", "REL_AD_RATIO", "REL_BREADTH",
    "IN10Y", "IN02Y", "IN30Y", "INIRYY", "REPO",
    "US02Y", "US10Y", "US30Y", "NIFTY50_DY", "NIFTY50_PB",
)

# A predictor correlated with the target or its reciprocal at or above this is the
# target restated (an earnings-yield column is exactly 1/PE), and blocks the run.
CIRCULARITY_CORR_LIMIT = 0.95

# Benchmark price column used to validate signals against forward RETURNS rather
# than forward change in the target. A fair-value signal on a PE ratio is only
# interesting if it says something about the index.
DEFAULT_BENCHMARK = "NIFTY"

# Colours. Blue and red mean cheap and expensive, everywhere, and nothing else: model
# quality is never coloured, so a flattering statistic cannot look like good news.
# The pair stays distinguishable under every common form of colour blindness.
COLOR_SURFACE = "#1A1A1A"
COLOR_GRID = "#2A2A2A"
COLOR_TEXT = "#EAEAEA"
COLOR_MUTED = "#A0A0A0"
COLOR_ACTUAL = "#FFC300"
COLOR_FAIR = "#C4C7CC"
COLOR_CHEAP = "#4C9BE8"
COLOR_EXPENSIVE = "#E5604D"
CHEAP_FILL = "rgba(76,155,232,0.35)"
EXPENSIVE_FILL = "rgba(229,96,77,0.35)"

# Lookback states from extreme cheap to extreme expensive, as (label, colour)
ZONE_SCALE = (
    ("Very cheap", "#4C9BE8"), ("Cheap", "#2C5274"), ("Normal", "#242424"),
    ("Expensive", "#74392F"), ("Very expensive", "#E5604D"),
)

FRIENDLY_NAMES = {
    "NIFTY50_PE": "NIFTY 50 PE", "NIFTY50_PB": "NIFTY 50 PB", "NIFTY50_DY": "NIFTY 50 dividend yield",
    "NIFTY50_EY": "NIFTY 50 earnings yield", "AD_RATIO": "Advance/decline ratio",
    "REL_AD_RATIO": "Relative advance/decline", "REL_BREADTH": "Relative breadth", "COUNT": "Breadth count",
    "IN02Y": "India 2-year yield", "IN10Y": "India 10-year yield", "IN30Y": "India 30-year yield",
    "INIRYY": "India inflation", "REPO": "RBI repo rate", "US02Y": "US 2-year yield",
    "US10Y": "US 10-year yield", "US30Y": "US 30-year yield",
}

# Leaky integrator behind smoothed conviction ("DDM" is its historical name)
DDM_LEAK_RATE = 0.08
# Unity gain: the filter smooths the raw conviction series without rescaling it, so
# ConvictionScore stays on the same 0-100 scale as the CONVICTION_* thresholds above.
# (Was 0.15 against a state update that omitted the leak factor on the drift term,
# which amplified the series ~1.875x and made "STRONG" fire at ~32 raw breadth.)
DDM_DRIFT_SCALE = 1.0
DDM_LONG_RUN_VAR = 100.0  # Seed for the EWMA innovation variance


# ══════════════════════════════════════════════════════════════════════════════
# LOGGING CONFIGURATION — Claude Code Style Terminal Output
# ══════════════════════════════════════════════════════════════════════════════

class TerminalLogger:
    """Curated terminal logging with Claude Code-style progress indicators."""
    
    def __init__(self):
        self.start_time = None
        self.phase = None
        
    def start(self, phase: str):
        """Mark the start of a processing phase."""
        self.phase = phase
        self.start_time = time.time()
        logging.info(f"\n{'='*80}")
        logging.info(f"  {phase}")
        logging.info(f"{'='*80}")
        
    def checkpoint(self, step: str, details: str = ""):
        """Log a checkpoint within a phase."""
        elapsed = f" ({time.time() - self.start_time:.1f}s)" if self.start_time else ""
        if details:
            logging.info(f"  ✓ {step}: {details}{elapsed}")
        else:
            logging.info(f"  ✓ {step}{elapsed}")
            
    def complete(self, summary: str = ""):
        """Mark phase completion with summary."""
        elapsed = f"{time.time() - self.start_time:.1f}s" if self.start_time else "N/A"
        logging.info(f"\n  ▶ Phase Complete: {summary}")
        logging.info(f"  ▶ Total Time: {elapsed}\n")
        
    def error(self, step: str, error: str):
        """Log an error with context."""
        logging.error(f"  ✗ {step}: {error}")
        
    def warning(self, step: str, warning: str):
        """Log a warning with context."""
        logging.warning(f"  ⚠ {step}: {warning}")

# Global logger instance
logger = TerminalLogger()

# Force flush to ensure logs are visible in Streamlit
class StreamlitLogHandler(logging.Handler):
    """Custom handler to force log output in Streamlit environment."""
    def emit(self, record):
        msg = self.format(record)
        print(msg, flush=True)

# Configure logging for detailed terminal output (Streamlit-compatible)
# Remove any existing handlers to prevent duplicates
root_logger = logging.getLogger()
root_logger.handlers = []  # Clear all handlers

# Add single custom handler that forces flush for Streamlit
handler = StreamlitLogHandler()
handler.setFormatter(logging.Formatter("%(message)s", datefmt="%H:%M:%S"))
root_logger.addHandler(handler)
root_logger.setLevel(logging.INFO)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Aarambh | Fair Value Breadth",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --gold: #FFC300; --cheap: #4C9BE8; --expensive: #E5604D;
        --surface: #1A1A1A; --raised: #242424; --line: #2A2A2A;
        --text: #EAEAEA; --muted: #A0A0A0;
    }
    html, body, .stApp, h1, h2, h3, h4, h5, h6, p, li, button, input, label, table,
    .stMarkdown div:not([data-testid="stIconMaterial"]), .stMarkdown span:not([data-testid="stIconMaterial"]) {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    .block-container { max-width: 1240px; padding: 2.5rem 1.5rem 3rem; }
    #MainMenu, footer { visibility: hidden; }

    .topline { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .25rem 1.5rem; font-size: .85rem; color: var(--muted); margin-bottom: .75rem; }
    .topline b { color: var(--gold); letter-spacing: .06em; }

    .hero { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.5rem 1.75rem; display: flex; flex-wrap: wrap; gap: 1.5rem 3rem; }
    .hero > div { flex: 1 1 320px; min-width: 0; }
    .eyebrow { font-size: .8rem; color: var(--muted); }
    .call { font-size: 3.25rem; font-weight: 700; line-height: 1.1; margin: .1rem 0 .6rem; color: var(--text); }
    .call .dot { display: inline-block; width: .5em; height: .5em; border-radius: 50%; margin-right: .3em; vertical-align: .08em; background: #6E6E6E; }
    .call .dot.BUY { background: var(--cheap); } .call .dot.SELL { background: var(--expensive); }
    .hero p { font-size: 1rem; line-height: 1.55; margin: 0 0 .5rem; }
    .evidence { flex-basis: 100% !important; border-top: 1px solid var(--line); padding-top: 1rem; font-size: .92rem; color: var(--muted); line-height: 1.5; }
    .evidence b { color: var(--text); }

    .figures { display: flex; flex-wrap: wrap; gap: 1rem 1.25rem; }
    .figures > div { flex: 1 1 78px; }
    .figures .v { font-size: 1.6rem; font-weight: 600; line-height: 1.25; white-space: nowrap; }
    .key { display: inline-block; width: 14px; height: 3px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }

    .scale { position: relative; height: 10px; border-radius: 5px; margin: 2.75rem 0 .5rem;
             background: linear-gradient(90deg, var(--cheap) 0 calc(40% - 1px), var(--surface) 0 calc(40% + 1px), #4A4A4A 0 calc(60% - 1px), var(--surface) 0 calc(60% + 1px), var(--expensive) 0); }
    .scale i { position: absolute; top: -5px; width: 6px; height: 20px; margin-left: -3px; border-radius: 3px; background: #FFF; box-shadow: 0 0 0 2px var(--surface); }
    .scale span { position: absolute; top: -1.75rem; transform: translateX(-50%); font-size: .85rem; font-weight: 600; white-space: nowrap; }
    .scale-ends { display: grid; grid-template-columns: 2fr 1fr 2fr; font-size: .8rem; color: var(--muted); text-align: center; }
    .scale-ends :first-child { text-align: left; } .scale-ends :last-child { text-align: right; }

    .lead { font-size: 1.05rem; line-height: 1.55; max-width: 46rem; margin: .25rem 0 1rem; }
    .note { color: var(--muted); font-size: .9rem; line-height: 1.55; max-width: 46rem; margin: 0 0 .75rem; }
    .swatches { margin-bottom: 1rem; display: flex; flex-wrap: wrap; gap: .35rem 1.1rem; font-size: .8rem; color: var(--muted); }
    .swatches i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; border: 1px solid #3A3A3A; }

    .checks { width: 100%; border-collapse: collapse; font-size: .92rem; }
    .checks th { text-align: left; color: var(--muted); font-weight: 500; font-size: .8rem; }
    .checks th, .checks td { padding: .7rem .75rem .7rem 0; border: 0 !important; border-bottom: 1px solid var(--line) !important; vertical-align: top; }
    .checks td:nth-child(2) { font-weight: 600; font-variant-numeric: tabular-nums; }
    .checks td:nth-child(3) { color: var(--muted); }

    .steps { display: flex; flex-wrap: wrap; gap: 1.25rem 2rem; margin-top: 2rem; }
    .steps > div { flex: 1 1 200px; font-size: .9rem; line-height: 1.55; color: var(--muted); }
    .steps b { display: block; color: var(--text); margin-bottom: .25rem; }

    .stTabs [data-baseweb="tab-list"] { gap: 1.75rem; }
    .stTabs [data-baseweb="tab"] p { font-size: 1rem; font-weight: 600; }
    .stButton > button { border-radius: 8px; font-weight: 600; }
    .stButton > button[kind="primary"] { color: #1A1A1A; }
    [data-baseweb="tag"] { background: #2A2A2A !important; } [data-baseweb="tag"] * { color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)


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
    n = len(series)
    z_scores = np.full(n, np.nan)
    lower_bounds = np.full(n, np.nan)
    upper_bounds = np.full(n, np.nan)

    for i in range(window, n):
        window_data = series[i - window : i]  # EXCLUDE current point (no look-ahead)

        if np.sum(np.isfinite(window_data)) < min_periods:
            continue

        # Scale from a longer trailing window, expanding until it is filled
        scale_start = max(i - scale_window, 0)
        scale_data = series[scale_start:i]
        if np.sum(np.isfinite(scale_data)) < min(scale_min_periods, i):
            scale_data = window_data
        
        # Empirical quantiles for the conformal prediction interval
        q_lower = np.nanpercentile(window_data, alpha / 2 * 100)
        q_upper = np.nanpercentile(window_data, (1 - alpha / 2) * 100)
        q_median = np.nanmedian(window_data)

        # Z-score via quantile normalization (robust to outliers).
        # The denominator MUST be an interquartile range: IQR / 1.349 is the
        # standard robust estimator of sigma under normality. Using the
        # alpha-level conformal range (2.5-97.5) here instead spans ~3.92 sigma,
        # which shrank every z-score by ~2.9x AND made the shrinkage depend on
        # window length (longer windows have wider empirical tails) -- so the
        # five lookbacks were not on a comparable scale and |z| > Z_EXTREME was
        # unreachable at 50D and 100D.
        q25 = np.nanpercentile(scale_data, 25)
        q75 = np.nanpercentile(scale_data, 75)
        iqr = q75 - q25
        if iqr > 1e-10:
            z_scores[i] = (series[i] - q_median) / (iqr / 1.349)  # 1.349 = normal IQR/sigma
        
        lower_bounds[i] = q_lower
        upper_bounds[i] = q_upper
    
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


def signal_edge(forward: np.ndarray, active: np.ndarray, horizon: int) -> dict[str, float]:
    """Forward return on signal days versus all days, with a placebo p-value.

    Signals arrive in runs lasting weeks and forward windows overlap, so the day
    count wildly overstates the evidence. The test slides the whole signal history
    along the return history through every offset. Each offset is a placebo with
    exactly the same number of days and the same clustering but no information, and
    the p-value is the share of placebos with an edge at least this large, in
    either direction.

    ``episodes`` counts signal runs more than one horizon apart: the honest
    sample size. ``excess`` is measured against holding throughout.
    ``luck_limit`` is the excess, in either direction, that placebos exceed only
    0.05/6 of the time.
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
    placebo = np.abs(edges[skip : n - skip])
    result["p_value"] = float((1 + np.sum(placebo >= abs(result["excess"]) - 1e-12)) / (1 + len(placebo)))
    # The edge a signal must exceed to count once all six tests are allowed for.
    result["luck_limit"] = float(np.quantile(placebo, 1 - 0.05 / (2 * len(FORWARD_HORIZONS))))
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
        start_time = time.time()
        report = progress_callback or (lambda fraction, text: None)

        X = np.asarray(X, dtype=np.float64)
        self.feature_names = feature_names or [f"X{i}" for i in range(X.shape[1])]
        self.n_samples = len(y)
        self.y = np.asarray(y, dtype=np.float64).copy()
        self.benchmark = None if benchmark is None else np.asarray(benchmark, dtype=float).copy()

        logger.start(f"AARAMBH v{VERSION} — Fair Value Breadth Engine")
        logger.checkpoint("Initialization", f"{self.n_samples} observations, {len(self.feature_names)} features")

        self._walk_forward_regression(X, self.y, report)
        self.residuals = self.y - self.predictions
        logger.checkpoint("Walk-Forward Regression", f"rolling window of up to {MAX_TRAIN_SIZE} rows")

        report(0.96, "Computing signals...")
        self._compute_model_stats()
        self._compute_signals()
        self._find_pivots()
        self._compute_divergences()
        self._compute_forward_changes()
        logger.checkpoint("Signals", f"lookbacks {LOOKBACK_WINDOWS}")

        report(0.98, "Running diagnostics...")
        self._compute_ou_diagnostics()
        self.hurst = hurst_dfa(self.residuals)
        logger.checkpoint("Diagnostics", "OU half-life, ADF/KPSS, DFA Hurst")

        logger.complete(
            f"Engine ready | OOS R²: {self.model_stats['r2_oos']:.3f} | "
            f"Half-life: {self.ou_params['half_life']:.1f}d | Hurst: {self.hurst:.2f} | "
            f"{time.time() - start_time:.1f}s"
        )
        report(1.0, "Done.")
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
                report(0.95 * (end / n), f"Walking forward... ({end}/{n} rows)")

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
                             max_iter=2000, tol=1e-2, selection="cyclic")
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
                logger.warning(f"{name} fit failed", str(e))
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
                if last_low_idx != -1 and price[curr_low] < price[last_low_idx] and residual[curr_low] > residual[last_low_idx]:
                    if residual[curr_low] < -expanding_std[curr_low] * 0.5:
                        bull_div[i] = True
                last_low_idx = curr_low

            if np.argmax(window_price) == order:
                curr_high = i - order
                if last_high_idx != -1 and price[curr_high] > price[last_high_idx] and residual[curr_high] < residual[last_high_idx]:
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
                    logger.warning("Stationarity tests", str(e))

        ratio = theta / theta_full
        self.ou_params = {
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



# ══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def get_default_sheet_url() -> str:
    """Sheet URL from Streamlit secrets, else the environment.

    Must only be called after st.set_page_config(). Secrets are read only when a
    secrets file exists; otherwise Streamlit prints an error box on the page.
    """
    if st.secrets.load_if_toml_exists():
        value = st.secrets.get("GOOGLE_SHEET_URL")
        if value:
            return str(value)
    return os.environ.get("GOOGLE_SHEET_URL", "")


@st.cache_data(ttl=3600, max_entries=5)
def load_google_sheet(sheet_url: str) -> tuple[pd.DataFrame | None, str | None]:
    """Extract sheet ID and GID from a Google Sheets URL, fetch as CSV.

    Two endpoints are tried. `/export` is the usual one but redirects to a
    rotating `*.googleusercontent.com` shard, which a restricted egress policy
    will refuse even when docs.google.com itself is allowed. `/gviz/tq` serves
    the same rows from docs.google.com directly, so it works behind an
    allowlist; it is the fallback rather than the default because it applies
    Google's own type coercion to the response.
    """
    sheet_id_match = re.search(r"/d/([a-zA-Z0-9-_]+)", sheet_url)
    if not sheet_id_match:
        return None, "Invalid Google Sheets URL — could not extract sheet ID."

    sheet_id = sheet_id_match.group(1)
    gid_match = re.search(r"gid=(\d+)", sheet_url)
    gid = gid_match.group(1) if gid_match else "0"

    endpoints = (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}",
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&gid={gid}",
    )

    errors = []
    for url in endpoints:
        try:
            df = pd.read_csv(url)
            if not df.empty:
                return coerce_numeric_text(df), None
            errors.append("empty response")
        except Exception as e:  # network, auth, parse
            errors.append(str(e))

    return None, " | ".join(errors)


# Candidate formats for text date columns. Order is the tie-break when several
# formats parse equally well: day-first wins over month-first, matching the
# DD/MM/YYYY layout of the default Google Sheet.
DATE_FORMATS = (
    "%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%Y/%m/%d",
    "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y",
    "%d-%b-%Y", "%d %b %Y", "%b %d, %Y", "%d-%b-%y",
    "%d/%m/%y", "%m/%d/%y",
    "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S",
)


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse a date column using one consistent format for every row.

    Plain ``pd.to_datetime`` infers the format from the first value, so a
    DD/MM/YYYY column whose first date is ambiguous (e.g. ``08/06/2006``) is
    read as MM/DD/YYYY: every day > 12 becomes NaT and the rest get day and
    month swapped. Instead, try each candidate format and keep the one that
    parses the most rows, then the one that keeps the series in order, then
    the earlier entry in ``DATE_FORMATS``.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values

    text = values.astype("string").str.strip()
    present = text.notna() & (text != "")
    n_present = int(present.sum())
    if n_present == 0:
        return pd.to_datetime(values, errors="coerce")

    best, best_key = None, None
    for rank, fmt in enumerate(DATE_FORMATS):
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        hits = int(parsed.notna().sum())
        if hits == 0:
            continue
        inversions = int((parsed.dropna().diff() < pd.Timedelta(0)).sum())
        key = (hits, -inversions, -rank)
        if best_key is None or key > best_key:
            best, best_key = parsed, key

    if best is None or best_key[0] < n_present:
        # Leftovers in an unexpected format: parse them one by one, day-first.
        fallback = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
        best = fallback if best is None else best.fillna(fallback)
    return best


def coerce_numeric_text(df: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns such as "4.86%" or "1,234.5" into numbers.

    A column is converted only if at least 90% of its non-blank cells parse, so
    labels and dates are left alone. Percentages keep their face value: "4.86%"
    becomes 4.86, matching how the sheet's yield columns are stored.
    """
    out = df.copy()
    for col in out.select_dtypes(include="object").columns:
        text = out[col].astype("string").str.strip()
        text = text.mask(text == "")
        numbers = pd.to_numeric(text.str.replace(r"[,%\s]", "", regex=True), errors="coerce")
        if text.notna().any() and numbers.notna().sum() >= 0.9 * text.notna().sum():
            out[col] = numbers.astype(float)
    return out


def clean_data(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    date_col: str | None = None,
) -> pd.DataFrame:
    """Select, coerce, and clean numeric columns; optionally parse dates.

    With a date column, rows are sorted chronologically and only the first
    row for each date is kept, so a mistyped duplicate date cannot splice an
    observation into the wrong place in the series.

    Gaps are filled forwards only. A series that starts late keeps its leading
    NaNs: filling them backwards would hand the model values from years ahead.
    """
    features = [f for f in features if f != target]
    cols = [target] + features
    if date_col and date_col in df.columns:
        cols.append(date_col)

    valid_cols = list(dict.fromkeys(c for c in cols if c in df.columns))
    if target not in valid_cols:
        return pd.DataFrame()

    data = df[valid_cols].copy()

    if date_col and date_col in data.columns:
        data[date_col] = parse_dates(data[date_col])
        data = data.dropna(subset=[date_col]).sort_values(date_col, kind="stable")
        data = data.drop_duplicates(subset=[date_col], keep="first")

    numeric_cols = [c for c in valid_cols if c != date_col]
    data[numeric_cols] = (
        data[numeric_cols].apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan).ffill()
    )
    return data.dropna(subset=[target]).reset_index(drop=True)


def splice_definition_breaks(
    target: np.ndarray, benchmark: np.ndarray | None, limit: float = DEFINITION_BREAK_LIMIT,
) -> tuple[np.ndarray, list[int]]:
    """Rescale history across one-day jumps the benchmark does not share.

    Works like a stock-split adjustment: rows before the break are multiplied by a
    constant, so the latest definition is the reference and past signals, which are
    scale-free, are unaffected. Applies only when the target moves with the
    benchmark day to day (as a PE does); otherwise jumps are ordinary behaviour.

    Returns:
        (adjusted target, break rows).
    """
    y = np.asarray(target, dtype=np.float64)
    if benchmark is None or len(y) < MIN_DATA_POINTS or not (y > 0).all():
        return y, []
    price = np.asarray(benchmark, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dy, dp = np.diff(np.log(y)), np.diff(np.log(price))
    ok = np.isfinite(dy) & np.isfinite(dp)
    if ok.sum() < MIN_DATA_POINTS or min(dy[ok].std(), dp[ok].std()) < 1e-12:
        return y, []
    if np.corrcoef(dy[ok], dp[ok])[0, 1] < 0.5:
        return y, []

    gap = np.where(ok, dy - dp, 0.0)
    breaks = np.flatnonzero(np.abs(gap) > limit)
    adjusted = y.copy()
    for i in breaks:
        adjusted[: i + 1] *= np.exp(gap[i])
    return adjusted, [int(i) + 1 for i in breaks]


# ══════════════════════════════════════════════════════════════════════════════
# BACKGROUND ANALYSIS JOBS
# ══════════════════════════════════════════════════════════════════════════════

class AnalysisJob:
    """One engine run. Outlives the browser script run that started it."""

    def __init__(self) -> None:
        self.progress: tuple[float, str] = (0.0, "Queued...")
        self.future: Future | None = None

    def report(self, fraction: float, text: str) -> None:
        self.progress = (max(self.progress[0], min(float(fraction), 1.0)), text)


class JobRegistry:
    """Runs each distinct analysis once per server process.

    Streamlit abandons and restarts the script on every interaction, so an engine
    run living inside the script restarts from zero whenever the user touches a
    control, refreshes, or reconnects. Here the run lives in a worker thread keyed
    by its inputs: every script run asking for the same analysis attaches to the
    same job, whether it is queued, half-way or finished.
    """

    def __init__(self, max_jobs: int = 8, workers: int = 2) -> None:
        self._jobs: OrderedDict[str, AnalysisJob] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aarambh")
        self._max_jobs = max_jobs

    def submit(self, key: str, run) -> AnalysisJob:
        """Return the job for `key`, starting ``run(report)`` if there is none."""
        with self._lock:
            job = self._jobs.get(key)
            failed = job is not None and job.future.done() and job.future.exception()
            if job is None or failed:
                job = AnalysisJob()
                job.future = self._pool.submit(run, job.report)
                self._jobs[key] = job
            self._jobs.move_to_end(key)
            finished = [k for k, j in self._jobs.items() if j.future.done() and k != key]
            for old in finished[: max(len(self._jobs) - self._max_jobs, 0)]:
                del self._jobs[old]
            return job


@st.cache_resource(show_spinner=False)
def get_job_registry() -> JobRegistry:
    return JobRegistry()


def analysis_key(features: list[str], *arrays: np.ndarray | None) -> str:
    """Fingerprint of everything the engine sees, including its own source."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update("\x1f".join(features).encode())
    for array in arrays:
        digest.update(b"-" if array is None else np.ascontiguousarray(array, dtype=float).tobytes())
        digest.update(b"|")
    return digest.hexdigest()


def apply_chart_theme(fig: go.Figure) -> None:
    """House style for every Plotly figure (mutates in place)."""
    fig.update_layout(
        template="plotly_dark", plot_bgcolor=COLOR_SURFACE, paper_bgcolor=COLOR_SURFACE,
        font=dict(family="Inter, sans-serif", size=13, color=COLOR_MUTED),
        margin=dict(t=36, l=16, r=16, b=16), showlegend=False,
        hoverlabel=dict(bgcolor="#242424", bordercolor="#3A3A3A", font=dict(size=13, color=COLOR_TEXT)),
    )
    fig.update_xaxes(gridcolor=COLOR_GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=COLOR_GRID, zeroline=False, automargin=True)


def _show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# UI RENDERING
#
# Three questions, in order: where are we now (the header), how did we get here
# (Valuation), and should you believe it (Track record). How it is computed (Model)
# and the raw rows (Data) come last.
# ══════════════════════════════════════════════════════════════════════════════

def friendly(column: str) -> str:
    return FRIENDLY_NAMES.get(column, column)


def _when(value) -> str:
    return value.strftime("%d %b %Y") if isinstance(value, (pd.Timestamp, datetime)) else f"row {value}"


def record_basis(performance: dict) -> str:
    return performance[FORWARD_HORIZONS[0]]["basis"]


def reliable_signals(performance: dict) -> list[str]:
    """Signals whose record survives the correction for multiple tests."""
    return [
        f"{side.upper()} over {h} days" for h in FORWARD_HORIZONS for side in ("buy", "sell")
        if performance[h][side]["p_adjusted"] < 0.05 and performance[h][side]["excess"] > 0
    ]


def _render_header(signal: dict, performance: dict, target: str, benchmark: str, as_of, n_features: int) -> None:
    """The answer: the call, the numbers behind it, and how far to trust it."""
    esc = html.escape
    name, call, score = esc(friendly(target)), signal["signal"], signal["conviction_score"]
    actual, fair = signal["actual"], signal["fair_value"]
    gap = actual - fair
    pct = f"{abs(gap / fair):.1%}" if abs(fair) > 1e-9 else f"{abs(gap):.2f}"
    side = "below" if gap < 0 else "above"

    n = len(LOOKBACK_WINDOWS)
    cheap = round(signal["oversold_breadth"] / 100 * n)
    dear = round(signal["overbought_breadth"] / 100 * n)
    found = [f"{k} of {n} lookbacks find it unusually {word}" for k, word in ((cheap, "cheap"), (dear, "expensive")) if k]
    lookbacks = " and ".join(found) if found else f"None of the {n} lookbacks finds that unusual"
    threshold = (
        f"A signal needs conviction beyond ±{CONVICTION_WEAK}." if call == "HOLD"
        else f"Conviction is past the {'−' if call == 'BUY' else '+'}{CONVICTION_WEAK} line ({signal['strength'].lower()} signal)."
    )
    divergence = " ".join(
        f"A {word} divergence was confirmed in the last {DIVERGENCE_RECENT_ROWS} days."
        for word, seen in (("bullish", signal["has_bullish_div"]), ("bearish", signal["has_bearish_div"])) if seen
    )

    works = reliable_signals(performance)
    rival = f"holding {esc(benchmark)}" if benchmark != "None" else f"the average move in {name}"
    evidence = (
        f"<b>Reliable so far:</b> {', '.join(works)}, compared with {rival}. See Track record."
        if works else
        f"<b>Read this as a gauge, not a trade.</b> Past BUY and SELL signals have not reliably beaten {rival}. See Track record."
    )

    figures = "".join(
        f'<div><div class="eyebrow">{key}{label}</div><div class="v">{value}</div></div>'
        for key, label, value in (
            (f'<span class="key" style="background:{COLOR_ACTUAL}"></span>', "Actual", f"{actual:,.2f}"),
            (f'<span class="key" style="background:{COLOR_FAIR}"></span>', "Fair value", f"{fair:,.2f}"),
            ("", "Gap", f"{gap:+,.2f}".replace("-", "−")),
        )
    )
    position = min(max((score + 100) / 2, 1), 99)
    label_at = min(max(position, 18), 82)

    st.markdown(
        f'<div class="topline"><span><b>AARAMBH</b> &nbsp;{name}</span>'
        f'<span>{_when(as_of)} · {n_features} predictors · settings in the sidebar</span></div>'
        f'<div class="hero"><div>'
        f'<div class="eyebrow">Signal</div>'
        f'<div class="call"><span class="dot {call}"></span>{call}</div>'
        f'<p>{name} is <b>{pct} {side}</b> its fair value. {lookbacks}.</p>'
        f'<p style="color:var(--muted)">{threshold} {divergence}</p>'
        f'</div><div>'
        f'<div class="figures">{figures}</div>'
        f'<div class="scale" role="img" aria-label="Conviction {score:+.0f} on a scale from minus 100, cheap, to plus 100, expensive">'
        f'<span style="left:{label_at:.1f}%">Conviction {score:+.0f}</span><i style="left:{position:.1f}%"></i></div>'
        f'<div class="scale-ends"><span>Cheap · BUY</span><span>HOLD</span><span>SELL · Expensive</span></div>'
        f'</div><div class="evidence">{evidence}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("")


def _render_valuation(ts: pd.DataFrame, target: str) -> None:
    """One chart on one time axis, following the signal from price to conviction."""
    choice = st.segmented_control(
        "Period", list(TIMEFRAMES), default="1Y", key="timeframe", label_visibility="collapsed",
    ) or "1Y"
    offset, rows = TIMEFRAMES[choice]
    if offset is None:
        view = ts
    elif pd.api.types.is_datetime64_any_dtype(ts["Date"]):
        view = ts[ts["Date"] >= ts["Date"].max() - offset]
    else:
        view = ts.tail(rows)

    x, name = view["Date"], html.escape(friendly(target))
    lookbacks = [lb for lb in LOOKBACK_WINDOWS if f"Z_{lb}" in view.columns]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.075,
                        row_heights=[0.36, 0.2, 0.2, 0.24])

    # 1. Actual against fair value
    fig.add_trace(go.Scatter(x=x, y=view["FairValue"], line=dict(color=COLOR_FAIR, width=1.5),
                             name="Fair value", hovertemplate="%{y:.2f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["Actual"], line=dict(color=COLOR_ACTUAL, width=2),
                             name="Actual", hovertemplate="%{y:.2f}"), row=1, col=1)

    # 2. The gap
    for values, colour in ((view["Residual"].clip(upper=0), CHEAP_FILL), (view["Residual"].clip(lower=0), EXPENSIVE_FILL)):
        fig.add_trace(go.Scatter(x=x, y=values, fill="tozeroy", fillcolor=colour, line=dict(width=0),
                                 hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["Residual"], line=dict(color=COLOR_TEXT, width=1),
                             name="Gap", hovertemplate="%{y:+.2f}"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#5A5A5A", width=1), row=2, col=1)

    # 3. How unusual each lookback finds it
    z = np.vstack([view[f"Z_{lb}"].to_numpy() for lb in lookbacks])
    state = np.select([np.isnan(z), z <= -Z_EXTREME, z <= -Z_THRESHOLD, z <= Z_THRESHOLD, z <= Z_EXTREME],
                      [np.nan, -2, -1, 0, 1], default=2)
    steps = [(edge, colour) for i, (_, colour) in enumerate(ZONE_SCALE) for edge in (i / 5, (i + 1) / 5)]
    fig.add_trace(go.Heatmap(
        x=x, y=[f"{lb}d" for lb in lookbacks], z=state, customdata=z, zmin=-2.5, zmax=2.5,
        colorscale=steps, showscale=False, ygap=2, hoverongaps=False,
        hovertemplate="%{x|%d %b %Y}<br>%{y} lookback: %{customdata:+.2f}σ<extra></extra>",
    ), row=3, col=1)

    # 4. Smoothed conviction, filled only where it crosses into a signal
    score = view["ConvictionBounded"]
    for line, values, colour in ((-CONVICTION_WEAK, score.clip(upper=-CONVICTION_WEAK), CHEAP_FILL),
                                 (CONVICTION_WEAK, score.clip(lower=CONVICTION_WEAK), EXPENSIVE_FILL)):
        fig.add_trace(go.Scatter(x=x, y=np.full(len(view), line), hoverinfo="skip",
                                 line=dict(color=COLOR_MUTED, width=1.5, dash="6px,4px")), row=4, col=1)
        fig.add_trace(go.Scatter(x=x, y=values, fill="tonexty", fillcolor=colour, line=dict(width=0),
                                 hoverinfo="skip"), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=score, line=dict(color=COLOR_TEXT, width=2), name="Conviction",
                             hovertemplate="%{y:+.0f}"), row=4, col=1)

    apply_chart_theme(fig)
    swatch = lambda colour: f'<span style="color:{colour}">━</span>'
    titles = (
        f"<b>{name}</b>   {swatch(COLOR_ACTUAL)} actual   {swatch(COLOR_FAIR)} fair value",
        "<b>Gap</b>   actual minus fair value",
        "<b>How unusual is the gap?</b>   by lookback",
        f"<b>Conviction</b>   BUY below −{CONVICTION_WEAK}, SELL above +{CONVICTION_WEAK}",
    )
    for row, title in enumerate(titles, start=1):
        top = fig.layout["yaxis" if row == 1 else f"yaxis{row}"].domain[1]
        fig.add_annotation(text=title, x=0, y=top, xref="paper", yref="paper", yshift=4, showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=13, color=COLOR_TEXT))
    reach = max(45, float(np.nanmax(np.abs(score))) * 1.1)
    fig.update_yaxes(range=[-reach, reach], tickvals=[-80, -60, -40, -20, 0, 20, 40, 60, 80], row=4, col=1)
    fig.update_yaxes(showgrid=False, autorange="reversed", row=3, col=1)
    fig.update_xaxes(showgrid=False, showspikes=True, spikemode="across", spikethickness=1,
                     spikedash="solid", spikecolor="#6E6E6E")
    fig.update_layout(height=860, hovermode="x unified")
    _show_chart(fig, "valuation")

    swatches = "".join(f'<span><i style="background:{c}"></i>{label}</span>' for label, c in ZONE_SCALE)
    st.markdown(f'<div class="swatches"><span>Lookback colours:</span>{swatches}</div>', unsafe_allow_html=True)
    with st.expander("How to read this"):
        st.markdown(
            "Read it top to bottom. The model estimates a **fair value** from the predictors. The **gap** is how far "
            "the actual value sits from it. Each **lookback** asks whether today's gap is unusual next to its own "
            "last 5, 10, 20, 50 or 100 days. **Conviction** averages those answers over roughly the last two "
            f"weeks, and crossing ±{CONVICTION_WEAK} gives a signal.\n\n"
            "The lookbacks share data, so all five agreeing is much weaker than five separate confirmations."
        )


def _track_record_chart(performance: dict) -> go.Figure:
    """Each signal's advantage against the range luck alone would produce."""
    fig, order, reach = go.Figure(), [], 0.5
    groups = (("BUY", "buy", COLOR_CHEAP), ("SELL", "sell", COLOR_EXPENSIVE), ("Simple rule", "simple", COLOR_FAIR))
    for label, side, colour in groups:
        rows = [performance[h][side] for h in FORWARD_HORIZONS]
        names = [f"{label}, {h} days" for h in FORWARD_HORIZONS]
        limits = [r["luck_limit"] if np.isfinite(r["luck_limit"]) else 0 for r in rows]
        excess = [r["excess"] if r["count"] else np.nan for r in rows]
        reach = max([reach, *limits, *(abs(e) for e in excess if np.isfinite(e))])
        order += names
        fig.add_trace(go.Bar(y=names, x=[2 * v for v in limits], base=[-v for v in limits], orientation="h",
                             width=0.5, marker=dict(color="#3A3A3A", cornerradius=4), hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            y=names, x=excess, mode="markers",
            marker=dict(size=12, color=colour, line=dict(color=COLOR_SURFACE, width=2)),
            customdata=[[v, r["episodes"]] for v, r in zip(limits, rows, strict=True)],
            hovertemplate="%{y}: %{x:+.2f}<br>Luck reaches ±%{customdata[0]:.2f}<br>%{customdata[1]} episodes<extra></extra>",
        ))
        for name, value in zip(names, excess, strict=True):
            fig.add_annotation(x=1, xref="paper", y=name, xanchor="right", showarrow=False,
                               text="no signals" if np.isnan(value) else f"{value:+.2f}",
                               font=dict(size=13, color=COLOR_TEXT))
    apply_chart_theme(fig)
    fig.add_vline(x=0, line=dict(color="#6E6E6E", width=1), layer="below")
    # The extra width on the right is the column of values.
    fig.update_xaxes(range=[-reach * 1.1, reach * 1.75], tickvals=[t for t in range(-20, 21) if abs(t) <= reach * 1.1],
                     title=dict(text="Percentage points vs average", font=dict(size=12)))
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=order[::-1])
    fig.update_layout(height=400, margin=dict(t=16))
    return fig


def _render_track_record(ts: pd.DataFrame, performance: dict, target: str, benchmark: str) -> None:
    """Did past signals work, by how much, and could it have been luck?"""
    on_returns = record_basis(performance) == "benchmark return"
    measured = friendly(benchmark) if on_returns else friendly(target)
    last = FORWARD_HORIZONS[-1]
    model, simple = performance[last]["buy"], performance[last]["simple"]
    works = reliable_signals(performance)

    st.markdown("##### " + (f"Reliable: {', '.join(works)}" if works else "No signal has reliably worked"))
    lead = (
        f"In the {last} days after a BUY signal, {html.escape(measured)} did {abs(model['excess']):.2f} percentage points "
        f"{'better' if model['excess'] >= 0 else 'worse'} than its usual {last}-day move, over {model['episodes']} separate episodes. "
        if model["count"] else "There are no past BUY signals to measure. "
    )
    if simple["count"]:
        lead += (f"A simple rule with no model in it did {abs(simple['excess']):.2f} "
                 f"{'better' if simple['excess'] >= 0 else 'worse'}.")
    st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)
    if not on_returns:
        st.warning("No benchmark is selected, so this measures moves in the target, not returns. A PE falls when "
                   "earnings rise even if the price does not move. Pick a benchmark in the sidebar.", icon="⚠️")

    _show_chart(_track_record_chart(performance), "track_record")
    st.markdown(
        '<p class="note">Dots: average advantage after a signal, with positive meaning the signal was right. '
        'Grey bars: how far luck alone can take it. '
        '<b>A dot inside its grey bar is not evidence.</b> The simple rule buys when the target is well under its '
        'own trailing average.</p>',
        unsafe_allow_html=True,
    )

    with st.expander("Exact figures and how this is tested"):
        rows = []
        for h in FORWARD_HORIZONS:
            for label, side in (("BUY", "buy"), ("SELL", "sell"), ("Simple rule", "simple")):
                r, has = performance[h][side], performance[h][side]["count"] > 0
                rows.append({
                    "Signal": label, "Days ahead": h,
                    "Average, all days": performance[h]["bench_avg"],
                    "Average after signal": r["avg"] if has else None,
                    "Advantage": r["excess"] if has else None,
                    "p": r["p_value"] if has else None,
                    "Adjusted p": r.get("p_adjusted") if has else None,
                    "Episodes": r["episodes"], "Signal days": r["count"],
                })
        percent = st.column_config.NumberColumn(format="%+.2f%%")
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, use_container_width=True,
            column_config={
                "Average, all days": percent, "Average after signal": percent, "Advantage": percent,
                "p": st.column_config.NumberColumn(format="%.3f"),
                "Adjusted p": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.markdown(
            "Entry is at the close of the day **after** the signal. Signals cluster, so days are grouped into "
            "**episodes**, which are the real sample size. The whole signal history is then slid along the return "
            "history to every other position. Each position is a placebo with the same clustering and no information, "
            "and **p** is the share of placebos that did at least as well. **Adjusted p** allows for running six "
            "tests at once; below 0.05 counts as evidence. Trading costs are not included."
        )

    st.markdown("##### Past episodes")
    st.markdown(f'<p class="note">Signal days at most {last} trading days apart are grouped. The last column follows '
                f'{html.escape(measured)} for {last} trading days, starting the day after the first signal.</p>',
                unsafe_allow_html=True)
    ahead = ts[f"{'FwdRet_' if on_returns else 'FwdChg_'}{last}"].to_numpy()
    episodes = [e for e in signal_episodes(ts["ConvictionBounded"].to_numpy()) if e["start"] >= PERFORMANCE_BURN_IN]
    if not episodes:
        st.caption("No signals yet.")
        return
    dates = ts["Date"].dt.date if pd.api.types.is_datetime64_any_dtype(ts["Date"]) else ts["Date"]
    outcome = f"{measured}, next {last} days"
    table = pd.DataFrame([{
        "Signal": e["signal"], "First day": dates.iloc[e["start"]], "Last day": dates.iloc[e["end"]],
        "Signal days": e["days"], f"{friendly(target)} at start": ts["Actual"].iloc[e["start"]],
        outcome: ahead[e["start"]],
    } for e in reversed(episodes)])
    st.dataframe(
        table, hide_index=True, use_container_width=True, height=min(38 + 35 * len(table), 420),
        column_config={
            outcome: st.column_config.NumberColumn(format="%+.2f%%", help="Blank until enough days have passed."),
            f"{friendly(target)} at start": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def _render_model(engine: FairValueEngine, ts: pd.DataFrame, signal: dict, stats_: dict, target: str) -> None:
    """What drives fair value, how good the model is, and how the gap behaves."""
    st.markdown("##### What drives fair value now")
    st.markdown('<p class="note">Share of the weight across all four models at the latest refit. Related predictors, '
                'such as the yields, split weight between them somewhat arbitrarily, so read groups rather than '
                'single bars.</p>', unsafe_allow_html=True)
    impacts = dict(reversed(engine.latest_feature_impacts.items()))
    if impacts:
        fig = go.Figure(go.Bar(
            x=list(impacts.values()), y=[html.escape(friendly(c)) for c in impacts], orientation="h", width=0.55,
            text=[f"{v:.0f}%" for v in impacts.values()], textposition="outside",
            textfont=dict(color=COLOR_TEXT), cliponaxis=False,
            marker=dict(color=COLOR_FAIR, cornerradius=4), hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))
        apply_chart_theme(fig)
        fig.update_xaxes(visible=False, range=[0, max(impacts.values()) * 1.1])
        fig.update_yaxes(showgrid=False)
        fig.update_layout(height=60 + 28 * len(impacts), margin=dict(t=12, r=40))
        _show_chart(fig, "drivers")
    else:
        st.caption("No predictor had enough history to be used.")

    st.markdown("##### How good is it?")
    name = html.escape(friendly(target))
    adf, kpss_p, hurst = signal["adf_pvalue"], signal["kpss_pvalue"], signal["hurst"]
    p_text = lambda p: "n/a" if not np.isfinite(p) else "<0.001" if p < 0.001 else f"{p:.3f}"
    settles = (
        "Could not be tested." if not (np.isfinite(adf) and np.isfinite(kpss_p))
        else "Yes. Both tests agree the gap returns to a stable level." if adf < 0.05 < kpss_p
        else "Unclear. The two tests do not agree." if adf < 0.05 or kpss_p > 0.05
        else "No. The gap appears to drift."
    )
    checks = (
        ("Typical miss", f"{stats_['mae_oos']:.2f}", f"Average distance between fair value and actual {name}."),
        ("Against yesterday's value", f"{stats_['r2_vs_rw']:+.1f}",
         f"Below zero means yesterday's {name} was the closer guide, so fair value is not a forecast."
         if stats_["r2_vs_rw"] < 0 else f"Above zero means fair value is closer than yesterday's {name}."),
        ("Out-of-sample R²", f"{stats_['r2_oos']:.2f}", "Compared with a flat average, which any slow-moving series beats. Easy to over-read."),
        ("Model disagreement today", f"{signal['model_spread']:.2f}", "Spread between the four models."),
        ("Time to close half the gap", f"{signal['ou_half_life']:.0f} days",
         f"Over the past year. {signal['ou_half_life_full']:.0f} days over the full history."),
        ("Does the gap settle back?", f"ADF {p_text(adf)}, KPSS {p_text(kpss_p)}", settles),
        ("Do moves in the gap reverse?", f"Hurst {hurst:.2f}",
         "They tend to reverse." if hurst < 0.4 else "They tend to persist." if hurst > 0.6 else "Close to random."),
    )
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in checks)
    st.markdown(f'<table class="checks"><thead><tr><th>Check</th><th>Result</th><th>What it means</th></tr></thead>'
                f'<tbody>{body}</tbody></table>', unsafe_allow_html=True)
    st.markdown("")

    if pd.api.types.is_datetime64_any_dtype(ts["Date"]):
        st.markdown("##### Where the gap would go from here")
        st.markdown(f'<p class="note">If it keeps behaving as it has over the past year. The band covers 95% of '
                    f'outcomes. This is the gap, not {name} or the index.</p>', unsafe_allow_html=True)
        recent = ts.tail(126)
        ahead = pd.bdate_range(start=ts["Date"].iloc[-1], periods=OU_PROJECTION_DAYS + 1)[1:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ahead, y=engine.ou_projection_upper, line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=ahead, y=engine.ou_projection_lower, line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(196,199,204,0.12)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=recent["Date"], y=recent["Residual"], line=dict(color=COLOR_TEXT, width=2),
                                 name="Gap", hovertemplate="%{y:+.2f}"))
        fig.add_trace(go.Scatter(x=ahead, y=engine.ou_projection, line=dict(color=COLOR_FAIR, width=2, dash="dot"),
                                 name="Expected gap", hovertemplate="%{y:+.2f}"))
        fig.add_hline(y=0, line=dict(color="#5A5A5A", width=1))
        apply_chart_theme(fig)
        fig.update_layout(height=280, hovermode="x unified")
        _show_chart(fig, "projection")


def _render_data(ts: pd.DataFrame, target: str) -> None:
    """Rows, newest first, and the full export."""
    columns = {
        "Date": "Date", "Actual": friendly(target), "FairValue": "Fair value", "Residual": "Gap",
        "AvgZ": "Average z-score", "OversoldBreadth": "Lookbacks cheap", "OverboughtBreadth": "Lookbacks expensive",
        "ConvictionBounded": "Conviction",
    }
    table = ts[list(columns)].iloc[::-1].copy()
    if pd.api.types.is_datetime64_any_dtype(table["Date"]):
        table["Date"] = table["Date"].dt.date
    table.insert(1, "Signal", [classify_conviction(s)[0] for s in table["ConvictionBounded"]])
    number, share = st.column_config.NumberColumn(format="%.2f"), st.column_config.NumberColumn(format="%.0f%%")

    left, right = st.columns([3, 1], vertical_alignment="bottom")
    left.markdown(f'<p class="note" style="margin:0">{len(ts):,} rows, newest first. The download has every computed '
                  f'column.</p>', unsafe_allow_html=True)
    right.download_button(
        "Download CSV", ts.to_csv(index=False).encode("utf-8"),
        f"aarambh_{re.sub(r'[^A-Za-z0-9_-]+', '_', target)}_{datetime.now():%Y%m%d}.csv", "text/csv",
        use_container_width=True,
    )
    st.dataframe(
        table.rename(columns=columns), hide_index=True, use_container_width=True, height=560,
        column_config={
            friendly(target): number, "Fair value": number, "Gap": st.column_config.NumberColumn(format="%+.2f"),
            "Average z-score": st.column_config.NumberColumn(format="%+.2f"),
            "Lookbacks cheap": share, "Lookbacks expensive": share,
            "Conviction": st.column_config.NumberColumn(format="%+.0f"),
        },
    )


def _render_start() -> None:
    """First screen: what this is, and the one thing to do."""
    _, middle, _ = st.columns([1, 4, 1])
    with middle:
        st.markdown(
            '<div class="topline"><span><b>AARAMBH</b> &nbsp;आरंभ</span></div>'
            '<h2 style="padding:0;margin:0 0 .5rem">Is the market cheap or expensive for current conditions?</h2>'
            '<p class="lead">Aarambh estimates what the NIFTY 50 PE should be, given interest rates, market breadth '
            'and related ratios, then shows how unusual the difference is.</p>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            source = st.radio("Data source", ["Google Sheet", "Upload a file"], horizontal=True)
            uploaded_file, sheet_url = None, ""
            if source == "Upload a file":
                uploaded_file = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
            else:
                sheet_url = st.text_input("Sheet link (anyone with the link must be able to view it)",
                                          value=get_default_sheet_url()).strip()

            # Data enters the session only here, so choosing a file or editing the link
            # never starts an analysis by itself.
            if st.button("Run Analysis", type="primary", disabled=not (uploaded_file or sheet_url)):
                error = None
                with st.spinner("Loading data..."):
                    if uploaded_file:
                        label = uploaded_file.name
                        try:
                            reader = pd.read_csv if label.lower().endswith(".csv") else pd.read_excel
                            df = coerce_numeric_text(reader(uploaded_file))
                        except Exception as e:  # any malformed file ends up here
                            df, error = None, str(e)
                    else:
                        label = "Google Sheet"
                        df, error = load_google_sheet(sheet_url)
                if error:
                    st.error(f"Could not load the data: {error}")
                else:
                    st.session_state["data"] = df
                    st.session_state["data_label"] = f"{label} ({len(df):,} rows)"
                    st.rerun()
            st.caption("The first run takes up to a minute. After that, results load at once.")

        st.markdown(
            '<div class="steps">'
            '<div><b>Where are we now?</b>Actual value, fair value, and a BUY, HOLD or SELL reading.</div>'
            '<div><b>How did we get here?</b>The gap to fair value over time, across five lookbacks.</div>'
            '<div><b>Should I believe it?</b>What the index did after every past signal, tested against luck.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        _render_footer()


def _render_footer() -> None:
    now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    st.markdown("")
    st.caption(f"© {now.year} {PRODUCT_NAME} · {COMPANY} · v{VERSION} · {now:%d %b %Y, %H:%M} IST · Not investment advice")


ACTIVE_CONFIG_KEYS = ("active_target", "active_date", "active_benchmark", "active_features")


def _active_configuration(df: pd.DataFrame, numeric_cols: list[str], all_cols: list[str]) -> dict:
    """The configuration the engine runs on, seeded with defaults on first use.

    Seeding matters: with nothing stored, the widgets themselves acted as the active
    configuration, so touching one started an analysis and Apply started another.
    """
    state = st.session_state
    if state.get("active_target") not in numeric_cols:
        state["active_target"] = "NIFTY50_PE" if "NIFTY50_PE" in numeric_cols else numeric_cols[0]
    if state.get("active_date") not in ["None"] + all_cols:
        state["active_date"] = next((c for c in all_cols if "date" in c.lower()), "None")
    if state.get("active_benchmark") not in ["None"] + numeric_cols:
        usable = DEFAULT_BENCHMARK in numeric_cols and state["active_target"] != DEFAULT_BENCHMARK
        state["active_benchmark"] = DEFAULT_BENCHMARK if usable else "None"
    if "active_features" not in state:
        taken = (state["active_target"], state["active_benchmark"])
        available = [c for c in numeric_cols if c not in taken]
        defaults = [p for p in DEFAULT_PREDICTORS if p in available]
        state["active_features"] = tuple(defaults or available[:3])
    return {name: state[f"active_{name}"] for name in ("target", "date", "benchmark", "features")}


def _reset() -> None:
    """Runs before the rerun, so nothing from the old analysis is drawn again."""
    load_google_sheet.clear()
    for key in ("data", "data_label", *ACTIVE_CONFIG_KEYS):
        st.session_state.pop(key, None)


def main() -> None:
    df = st.session_state.get("data")
    if df is None:
        _render_start()
        return

    # ── Sidebar: Model Configuration ──────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Need 2+ numeric columns.")
        return

    with st.sidebar:
        st.markdown("##### Settings")

        # The active configuration is what the engine runs on. The widgets below only
        # stage changes; nothing is recomputed until Apply copies them across.
        active = _active_configuration(df, numeric_cols, all_cols)

        target_col = st.selectbox(
            "Target", numeric_cols, index=numeric_cols.index(active["target"]),
        )
        date_options = ["None"] + all_cols
        date_col = st.selectbox("Date column", date_options, index=date_options.index(active["date"]))

        bench_options = ["None"] + [c for c in numeric_cols if c != target_col]
        benchmark_col = st.selectbox(
            "Benchmark price", bench_options,
            index=bench_options.index(active["benchmark"]) if active["benchmark"] in bench_options else 0,
            help="The index that signals are scored against. Without one, the track record can only "
                 "measure moves in the target, which are not returns.",
        )

        available = [c for c in numeric_cols if c not in (target_col, benchmark_col)]
        staged_features = st.multiselect(
            "Predictors", options=available, default=[f for f in active["features"] if f in available],
        )

        staged = {"target": target_col, "date": date_col, "benchmark": benchmark_col,
                  "features": tuple(staged_features)}
        changed = [name for name in ("target", "date", "benchmark") if staged[name] != active[name]]
        if set(staged_features) != set(active["features"]):
            changed.append("predictors")

        if not staged_features:
            st.warning("Select at least one predictor.")
        elif changed:
            st.caption(f"Not applied yet: {', '.join(changed)}")
        if st.button(
            "Apply changes" if changed else "No changes",
            disabled=not (changed and staged_features),
            type="primary" if changed else "secondary",
        ):
            for name, value in staged.items():
                st.session_state[f"active_{name}"] = value
            st.rerun()

        st.divider()
        st.caption(f"Loaded: {st.session_state['data_label']}")
        st.button("Reset and reload data", on_click=_reset,
                  help="Unload the data and fetch a fresh copy on the next run.")
        st.caption(f"Aarambh v{VERSION}" + ("" if _HAS_STATSMODELS else " · statsmodels missing: ADF and KPSS are off"))

    active_target, active_date = active["target"], active["date"]
    active_features, active_benchmark = list(active["features"]), active["benchmark"]

    # ── Data checks: stale data is urgent, the rest are notes ─────────────
    notes: list[str] = []
    if active_date != "None" and active_date in df.columns:
        dates = parse_dates(df[active_date])
        dup_mask = dates.notna() & dates.duplicated(keep="first")
        if dup_mask.any():
            dup_labels = df.loc[dup_mask, active_date].astype(str).unique().tolist()
            shown = ", ".join(dup_labels[:5]) + (" …" if len(dup_labels) > 5 else "")
            logger.warning("Duplicate Dates", f"{int(dup_mask.sum())} row(s) dropped: {shown}")
            notes.append(
                f"{int(dup_mask.sum())} row(s) in **{active_date}** repeat an earlier date ({shown}). "
                f"Only the first row for each date is used; check the source for a typo."
            )
        dates = dates.dropna()
        if len(dates) > 0:
            latest_date = dates.max().to_pydatetime()
            if latest_date.tzinfo is not None:
                latest_date = latest_date.replace(tzinfo=None)
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            data_age = (now_utc - latest_date).days
            if data_age > STALENESS_DAYS:
                st.warning(f"**The data is {data_age} days old.** The last row is {latest_date:%d %b %Y}, so this "
                           f"reading may be out of date.", icon="⚠️")

    # ── Clean & Fit Engine ────────────────────────────────────────────────
    has_benchmark = active_benchmark != "None"
    data = clean_data(
        df, active_target,
        active_features + ([active_benchmark] if has_benchmark else []),
        active_date if active_date != "None" else None,
    )

    if len(data) < MIN_DATA_POINTS:
        st.error(f"Need {MIN_DATA_POINTS}+ data points for walk-forward analysis.")
        return

    circular = find_circular_predictors(data, active_target, active_features)
    if circular:
        listed = ", ".join(f"**{name}** (|r| = {corr:.3f})" for name, corr in circular)
        st.error(
            f"Analysis stopped: {listed} restates the target rather than explaining it. Fair value "
            f"would equal the target by construction and the gap would be rounding error. "
            f"Deselect it under Predictors in the sidebar and press Apply.",
            icon="⛔",
        )
        return

    X = data[active_features].to_numpy(dtype=float)
    bench_values = data[active_benchmark].to_numpy(dtype=float) if has_benchmark else None
    y, breaks = splice_definition_breaks(data[active_target].to_numpy(dtype=float), bench_values)
    if breaks:
        where = ", ".join(
            data[active_date].iloc[i].strftime("%d %b %Y") if active_date != "None" else f"row {i}"
            for i in breaks
        )
        notes.append(
            f"**{friendly(active_target)}** jumped on {where} while **{friendly(active_benchmark)}** did not, which "
            f"points to a change in how it is calculated (NSE moved index PE to consolidated earnings on 31 Mar 2021). "
            f"Earlier values are rescaled to the current basis so the jump is not read as cheapness."
        )

    # ── Run the engine, or attach to a run already in progress ────────────
    job = get_job_registry().submit(
        analysis_key(active_features, X, y, bench_values),
        lambda report: FairValueEngine().fit(
            X, y, feature_names=active_features, progress_callback=report, benchmark=bench_values,
        ),
    )
    if not job.future.done():
        progress_bar = st.progress(0.0)
        while not job.future.done():
            fraction, text = job.progress
            progress_bar.progress(fraction, text=text)
            time.sleep(0.2)
        progress_bar.empty()
    if job.future.exception() is not None:
        logger.error("Engine", repr(job.future.exception()))
        st.error(f"The analysis failed: {job.future.exception()}")
        return

    engine: FairValueEngine = job.future.result()
    performance = engine.get_signal_performance()
    signal = engine.get_current_signal()
    ts = engine.ts_data.copy()
    ts["Date"] = pd.to_datetime(data[active_date].values) if active_date != "None" else np.arange(len(ts))

    _render_header(signal, performance, active_target, active_benchmark, ts["Date"].iloc[-1], len(active_features))

    valuation, track_record, model, rows = st.tabs(["Valuation", "Track record", "Model", "Data"])
    with valuation:
        _render_valuation(ts, active_target)
    with track_record:
        _render_track_record(ts, performance, active_target, active_benchmark)
    with model:
        _render_model(engine, ts, signal, engine.get_model_stats(), active_target)
    with rows:
        _render_data(ts, active_target)

    if notes:
        with st.expander(f"Data notes ({len(notes)})"):
            st.markdown("\n".join(f"- {note}" for note in notes))
    _render_footer()


if __name__ == "__main__":
    main()
