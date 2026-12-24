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

VERSION = "3.5.0"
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

# Timeframe filter mapping (trading days)
TIMEFRAME_TRADING_DAYS = {"1M": 21, "6M": 126, "1Y": 252, "2Y": 504}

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

# Chart theme
CHART_BG = "#1A1A1A"
CHART_GRID = "#2A2A2A"
CHART_ZEROLINE = "#3A3A3A"
CHART_FONT_COLOR = "#EAEAEA"

# Signal colors
COLOR_GREEN = "#10b981"
COLOR_RED = "#ef4444"
COLOR_GOLD = "#FFC300"
COLOR_CYAN = "#06b6d4"
COLOR_AMBER = "#f59e0b"
COLOR_MUTED = "#888888"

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
    page_title="AARAMBH | Fair Value Breadth",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --primary-color: #FFC300;
        --primary-rgb: 255, 195, 0;
        --background-color: #0F0F0F;
        --secondary-background-color: #1A1A1A;
        --bg-card: #1A1A1A;
        --bg-elevated: #2A2A2A;
        --text-primary: #EAEAEA;
        --text-secondary: #EAEAEA;
        --text-muted: #888888;
        --border-color: #2A2A2A;
        --border-light: #3A3A3A;
        --success-green: #10b981;
        --danger-red: #ef4444;
        --warning-amber: #f59e0b;
        --info-cyan: #06b6d4;
        --purple: #8b5cf6;
        --neutral: #888888;
    }

    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .main, [data-testid="stSidebar"] { background-color: var(--background-color); color: var(--text-primary); }
    .stApp > header { background-color: transparent; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    .block-container { padding-top: 3.5rem; max-width: 90%; padding-left: 2rem; padding-right: 2rem; }

    [data-testid="collapsedControl"] {
        display: flex !important; visibility: visible !important; opacity: 1 !important;
        background-color: var(--secondary-background-color) !important;
        border: 2px solid var(--primary-color) !important; border-radius: 8px !important;
        padding: 10px !important; margin: 12px !important;
        box-shadow: 0 0 15px rgba(var(--primary-rgb), 0.4) !important;
        z-index: 999999 !important; position: fixed !important;
        top: 14px !important; left: 14px !important;
        width: 40px !important; height: 40px !important;
        align-items: center !important; justify-content: center !important;
    }
    [data-testid="collapsedControl"]:hover {
        background-color: rgba(var(--primary-rgb), 0.2) !important;
        box-shadow: 0 0 20px rgba(var(--primary-rgb), 0.6) !important; transform: scale(1.05);
    }
    [data-testid="collapsedControl"] svg { stroke: var(--primary-color) !important; width: 20px !important; height: 20px !important; }
    [data-testid="stSidebar"] button[kind="header"] { background-color: transparent !important; border: none !important; }
    [data-testid="stSidebar"] button[kind="header"] svg { stroke: var(--primary-color) !important; }
    button[kind="header"] { z-index: 999999 !important; }

    .premium-header {
        background: var(--secondary-background-color); padding: 1.25rem 2rem; border-radius: 16px;
        margin-bottom: 1.5rem; box-shadow: 0 0 20px rgba(var(--primary-rgb), 0.1);
        border: 1px solid var(--border-color); position: relative; overflow: hidden; margin-top: 1rem;
    }
    .premium-header::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
        background: radial-gradient(circle at 20% 50%, rgba(var(--primary-rgb),0.08) 0%, transparent 50%);
        pointer-events: none;
    }
    .premium-header h1 { margin: 0; font-size: 2rem; font-weight: 700; color: var(--text-primary); letter-spacing: -0.50px; position: relative; }
    .premium-header .tagline { color: var(--text-muted); font-size: 0.9rem; margin-top: 0.25rem; font-weight: 400; position: relative; }

    .metric-card {
        background-color: var(--bg-card); padding: 1.25rem; border-radius: 12px;
        border: 1px solid var(--border-color); box-shadow: 0 0 15px rgba(var(--primary-rgb), 0.08);
        margin-bottom: 0.5rem; transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative; overflow: hidden; min-height: 160px;
        display: flex; flex-direction: column; justify-content: center;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 30px rgba(0,0,0,0.3); border-color: var(--border-light); }
    .metric-card h4 { color: var(--text-muted); font-size: 0.75rem; margin-bottom: 0.5rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; min-height: 30px; display: flex; align-items: center; }
    .metric-card h3 { color: var(--text-primary); font-size: 1.1rem; font-weight: 700; margin-bottom: 0.5rem; }
    .metric-card p { color: var(--text-muted); font-size: 0.85rem; line-height: 1.5; margin: 0; }
    .metric-card h2 { color: var(--text-primary); font-size: 1.75rem; font-weight: 700; margin: 0; line-height: 1; }
    .metric-card .sub-metric { font-size: 0.75rem; color: var(--text-muted); margin-top: 0.5rem; font-weight: 500; }
    .metric-card.primary h2 { color: var(--primary-color); }
    .metric-card.success h2 { color: var(--success-green); }
    .metric-card.danger h2 { color: var(--danger-red); }
    .metric-card.info h2 { color: var(--info-cyan); }
    .metric-card.warning h2 { color: var(--warning-amber); }
    .metric-card.purple h2 { color: var(--purple); }
    .metric-card.neutral h2 { color: var(--neutral); }

    .signal-card { background: var(--bg-card); border-radius: 16px; border: 2px solid var(--border-color); padding: 1.5rem; position: relative; overflow: hidden; }
    .signal-card.overvalued { border-color: var(--danger-red); box-shadow: 0 0 30px rgba(239, 68, 68, 0.15); }
    .signal-card.undervalued { border-color: var(--success-green); box-shadow: 0 0 30px rgba(16, 185, 129, 0.15); }
    .signal-card.fair { border-color: var(--primary-color); box-shadow: 0 0 30px rgba(255, 195, 0, 0.15); }
    .signal-card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1.5px; color: var(--text-muted); font-weight: 600; margin-bottom: 0.5rem; }
    .signal-card .value { font-size: 2.5rem; font-weight: 700; line-height: 1; }
    .signal-card .subtext { font-size: 0.85rem; color: var(--text-secondary); margin-top: 0.75rem; }
    .signal-card.overvalued .value { color: var(--danger-red); }
    .signal-card.undervalued .value { color: var(--success-green); }
    .signal-card.fair .value { color: var(--primary-color); }

    .guide-box { background: rgba(var(--primary-rgb), 0.05); border-left: 3px solid var(--primary-color); padding: 1rem; border-radius: 8px; margin: 1rem 0; color: var(--text-secondary); font-size: 0.9rem; }
    .guide-box.success { background: rgba(16, 185, 129, 0.05); border-left-color: var(--success-green); }
    .guide-box.danger { background: rgba(239, 68, 68, 0.05); border-left-color: var(--danger-red); }
    .guide-box.warning { background: rgba(245, 158, 11, 0.05); border-left-color: var(--warning-amber); }
    .guide-box.info { background: rgba(6, 182, 212, 0.05); border-left-color: var(--info-cyan); }

    .info-box { background: var(--secondary-background-color); border: 1px solid var(--border-color); padding: 1.25rem; border-radius: 12px; margin: 0.5rem 0; box-shadow: 0 0 15px rgba(var(--primary-rgb), 0.08); }
    .info-box h4 { color: var(--primary-color); margin: 0 0 0.5rem 0; font-size: 1rem; font-weight: 700; }
    .info-box p { color: var(--text-muted); margin: 0; font-size: 0.9rem; line-height: 1.6; }

    .conviction-meter { background: var(--bg-elevated); border-radius: 12px; padding: 1rem; margin: 0.5rem 0; }
    .conviction-bar { height: 8px; border-radius: 4px; background: var(--border-color); overflow: hidden; }
    .conviction-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }

    .section-divider { height: 1px; background: linear-gradient(90deg, transparent 0%, var(--border-color) 50%, transparent 100%); margin: 1.5rem 0; }

    .status-badge { display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.4rem 0.8rem; border-radius: 20px; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; }
    .status-badge.buy { background: rgba(16, 185, 129, 0.15); color: var(--success-green); border: 1px solid rgba(16, 185, 129, 0.3); }
    .status-badge.sell { background: rgba(239, 68, 68, 0.15); color: var(--danger-red); border: 1px solid rgba(239, 68, 68, 0.3); }
    .status-badge.neutral { background: rgba(136, 136, 136, 0.15); color: var(--neutral); border: 1px solid rgba(136, 136, 136, 0.3); }

    .stButton>button { border: 2px solid var(--primary-color); background: transparent; color: var(--primary-color); font-weight: 700; border-radius: 12px; padding: 0.75rem 2rem; transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); text-transform: uppercase; letter-spacing: 0.5px; }
    .stButton>button:hover { box-shadow: 0 0 25px rgba(var(--primary-rgb), 0.6); background: var(--primary-color); color: #1A1A1A; transform: translateY(-2px); }

    .stButton>button[kind="primary"] { background: var(--primary-color); color: #1A1A1A; }
    .stButton>button:disabled { opacity: 0.4; }

    .stTabs [data-baseweb="tab-list"] { gap: 24px; background: transparent; }
    .stTabs [data-baseweb="tab"] { color: var(--text-muted); border-bottom: 2px solid transparent; background: transparent; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: var(--primary-color); border-bottom: 2px solid var(--primary-color); background: transparent !important; }

    .stPlotlyChart { border-radius: 12px; background-color: var(--secondary-background-color); padding: 10px 0; overflow: hidden; border: 1px solid var(--border-color); box-shadow: 0 0 25px rgba(var(--primary-rgb), 0.1); }
    .stDataFrame { border-radius: 12px; background-color: var(--secondary-background-color); border: 1px solid var(--border-color); }
    
    /* Table Styling (Swing System Design) */
    .table-container {
        width: 100%;
        overflow-x: auto;
        border-radius: 12px;
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        padding: 0;
    }
    table.table {
        width: 100%;
        table-layout: auto;
        border-collapse: collapse;
        color: var(--text-primary);
    }
    table.table th, table.table td {
        padding: 1rem 1.2rem;
        text-align: left;
        border-bottom: 1px solid var(--border-color);
    }
    table.table th {
        font-weight: 600;
        color: var(--primary-color);
        background-color: var(--bg-elevated);
        text-transform: uppercase;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
    }
    table.table td {
        font-size: 0.95rem;
    }
    table.table tr:hover {
        background: var(--bg-elevated);
    }
    
    .sidebar-title { font-size: 0.75rem; font-weight: 700; color: var(--primary-color); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.75rem; }
    [data-testid="stSidebar"] { background: var(--secondary-background-color); border-right: 1px solid var(--border-color); }
    .stTextInput > div > div > input { background: var(--bg-elevated) !important; border: 1px solid var(--border-color) !important; border-radius: 8px !important; color: var(--text-primary) !important; }
    .stTextInput > div > div > input:focus { border-color: var(--primary-color) !important; box-shadow: 0 0 0 2px rgba(var(--primary-rgb), 0.2) !important; }
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--background-color); }
    ::-webkit-scrollbar-thumb { background: var(--border-color); border-radius: 3px; }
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
    }
    if result["episodes"] < 3 or k == n:
        return result

    # Circular cross-correlation gives the edge at every offset at once.
    spectrum = np.fft.rfft(f - f.mean()) * np.conj(np.fft.rfft(on.astype(float)))
    edges = np.fft.irfft(spectrum, n) / k
    skip = min(PLACEBO_MIN_SHIFT, n // 10)  # near-zero offsets are not placebos
    placebo = np.abs(edges[skip : n - skip])
    result["p_value"] = float((1 + np.sum(placebo >= abs(result["excess"]) - 1e-12)) / (1 + len(placebo)))
    return result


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
        self.feature_impact_history: list[dict] = []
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

    def get_regime_stats(self) -> dict:
        ts = self.ts_data
        regime_counts = ts["Regime"].value_counts()
        return {
            "strongly_oversold": regime_counts.get("STRONGLY OVERSOLD", 0),
            "oversold": regime_counts.get("OVERSOLD", 0),
            "neutral": regime_counts.get("NEUTRAL", 0),
            "overbought": regime_counts.get("OVERBOUGHT", 0),
            "strongly_overbought": regime_counts.get("STRONGLY OVERBOUGHT", 0),
            "current_regime": ts["Regime"].iloc[-1],
            "total_buy_signals": ts["BuySignalBreadth"].sum(),
            "total_sell_signals": ts["SellSignalBreadth"].sum(),
            "total_bull_div": ts["BullishDiv"].sum(),
            "total_bear_div": ts["BearishDiv"].sum(),
            "total_pivot_tops": ts["IsPivotTop"].sum(),
            "total_pivot_bottoms": ts["IsPivotBottom"].sum(),
        }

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

    def get_feature_impact_history(self) -> pd.DataFrame:
        """Return time-series of feature impacts."""
        if not self.feature_impact_history:
            return pd.DataFrame()
        return pd.DataFrame(self.feature_impact_history)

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
        self.feature_impact_history = []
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
        self.feature_impact_history.append({"index": row, **impacts})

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
    """Apply the @thebullishvalue dark theme to any Plotly figure (mutates in place)."""
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        font=dict(family="Inter", color=CHART_FONT_COLOR),
        margin=dict(t=40, l=20, r=20, b=20),
        hoverlabel=dict(bgcolor=CHART_BG, font_size=12),
    )
    fig.update_xaxes(gridcolor=CHART_GRID, zerolinecolor=CHART_ZEROLINE)
    fig.update_yaxes(gridcolor=CHART_GRID, zerolinecolor=CHART_ZEROLINE)


# ══════════════════════════════════════════════════════════════════════════════
# UI RENDERING
# ══════════════════════════════════════════════════════════════════════════════

def _render_header() -> None:
    st.markdown("""
    <div class="premium-header">
        <h1>AARAMBH : Fair Value Breadth</h1>
        <div class="tagline">Walk-Forward Valuation · OU Mean-Reversion · Breadth Conviction | Quantitative Reversal Analysis</div>
    </div>
    """, unsafe_allow_html=True)


def _render_landing_page() -> None:
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class='metric-card purple' style='min-height: 280px; justify-content: flex-start;'>
            <h3 style='color: var(--purple); margin-bottom: 0.5rem;'>🎯 Walk-Forward Fair Value</h3>
            <p style='color: var(--text-muted); font-size: 0.9rem; line-height: 1.6;'>
                Rolling two-year regression. Every fair value comes from models
                trained only on earlier days.
            </p>
            <br>
            <p style='color: var(--text-secondary); font-size: 0.85rem;'>
                <strong>Ensemble:</strong> Ridge + Huber + ElasticNet + PCA-WLS<br>
                <strong>Validation:</strong> Walk-forward OOS (out-of-sample)<br>
                <strong>Uncertainty:</strong> Disagreement between the four models
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='metric-card info' style='min-height: 280px; justify-content: flex-start;'>
            <h3 style='color: var(--info-cyan); margin-bottom: 0.5rem;'>📉 OU Mean-Reversion</h3>
            <p style='color: var(--text-muted); font-size: 0.9rem; line-height: 1.6;'>
                How fast the gap to fair value has been closing,
                with bias-corrected half-life and a projected range.
            </p>
            <br>
            <p style='color: var(--text-secondary); font-size: 0.85rem;'>
                <strong>Output:</strong> Half-life, past year and full history<br>
                <strong>Projection:</strong> 90-day path with 95% range<br>
                <strong>Validation:</strong> ADF, KPSS and DFA Hurst
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class='metric-card primary' style='min-height: 280px; justify-content: flex-start;'>
            <h3 style='color: var(--primary-color); margin-bottom: 0.5rem;'>📊 Breadth Conviction</h3>
            <p style='color: var(--text-muted); font-size: 0.9rem; line-height: 1.6;'>
                Agreement across five lookbacks, smoothed over about two weeks,
                and scored against what the index did next.
            </p>
            <br>
            <p style='color: var(--text-secondary); font-size: 0.85rem;'>
                <strong>Lookbacks:</strong> 5D, 10D, 20D, 50D, 100D<br>
                <strong>Smoothing:</strong> Leaky integrator (λ = 0.08)<br>
                <strong>Range:</strong> Soft-bounded ±100
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
        <h4>🚀 Getting Started</h4>
        <p>Use the <strong>Sidebar</strong> to load data (CSV/Excel or Google Sheet).
        Select a <strong>Target</strong> and <strong>Predictors</strong>, then click <strong>Run Analysis</strong> to execute the walk-forward engine.</p>
    </div>
    """, unsafe_allow_html=True)


def _render_footer() -> None:
    utc_now = datetime.now(timezone.utc)
    ist_now = utc_now + timedelta(hours=5, minutes=30)
    current_time_ist = ist_now.strftime("%Y-%m-%d %H:%M:%S IST")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.caption(f"© {ist_now.year} {PRODUCT_NAME} | {COMPANY} | v{VERSION} | {current_time_ist}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB RENDERING FUNCTIONS (Phase III - Consolidated)
# ══════════════════════════════════════════════════════════════════════════════

def _render_metric_card(label: str, value: str, subtext: str = "", color_class: str = "neutral") -> None:
    """DRY helper for rendering metric cards consistently."""
    esc = html.escape
    card_class = f"metric-card {esc(color_class)}"
    card_style = 'style="min-height: 120px;"'

    st.markdown(
        f'<div class="{card_class}" {card_style}>'
        f"<h4>{esc(label)}</h4>"
        f"<h2>{esc(value)}</h2>"
        f'{"" if not subtext else f"<div class=\"sub-metric\">{esc(subtext)}</div>"}'
        f'</div>',
        unsafe_allow_html=True,
    )


def _track_record(performance: dict, side: str) -> str:
    """One sentence on how past signals of this kind actually did."""
    horizon = FORWARD_HORIZONS[-1]
    record = performance[horizon][side]
    if record["episodes"] < 3:
        return f"There are too few past {side.upper()} signals to judge."
    on_returns = record_basis(performance) == "benchmark return"
    unit = "return versus buy-and-hold" if on_returns else "change in the target versus its average"
    advantage = record["excess"] if side == "buy" else -record["excess"]
    verdict = (
        "statistically reliable after adjusting for multiple tests"
        if record["p_adjusted"] < 0.05 and record["excess"] > 0
        else "not statistically distinguishable from luck"
    )
    return (
        f"Track record: over the {horizon} trading days after past {side.upper()} days, the {unit} averaged "
        f"{advantage:+.2f}% across {record['episodes']} separate episodes, which is {verdict} "
        f"(adjusted p = {record['p_adjusted']:.2f})."
    )


def record_basis(performance: dict) -> str:
    return performance[FORWARD_HORIZONS[0]]["basis"]


def _render_primary_signal(signal: dict, performance: dict) -> None:
    """Render the signal card, always visible above the tabs."""
    call = signal["signal"]
    signal_class = {"BUY": "undervalued", "SELL": "overvalued"}.get(call, "fair")
    signal_emoji = {"BUY": "🟢", "SELL": "🔴"}.get(call, "🟡")

    badges = ""
    if signal["has_bullish_div"]:
        badges += ' • <span class="status-badge buy">🔔 BULLISH DIVERGENCE</span>'
    if signal["has_bearish_div"]:
        badges += ' • <span class="status-badge sell">🔔 BEARISH DIVERGENCE</span>'

    if call == "HOLD":
        explanation = (
            f"Smoothed conviction is {signal['conviction_score']:+.0f}, inside the neutral zone "
            f"(−{CONVICTION_WEAK} to +{CONVICTION_WEAK}). The gap to fair value is not unusual by its recent history."
        )
    else:
        side, breadth = (
            ("below", signal["oversold_breadth"]) if call == "BUY" else ("above", signal["overbought_breadth"])
        )
        explanation = (
            f"Smoothed conviction is {signal['conviction_score']:+.0f}: the target has been unusually far {side} "
            f"where its predictors put it. Right now {breadth:.0f}% of lookbacks agree. "
            f"{_track_record(performance, call.lower())}"
        )

    st.markdown(
        f'<div class="signal-card {signal_class}" style="padding: 1.5rem;">'
        f'<div class="label">WALK-FORWARD SIGNAL</div>'
        f'<div class="value">{signal_emoji} {call}</div>'
        f'<div class="subtext">'
        f'<strong>{signal["strength"]}</strong> Strength • '
        f'<strong>{signal["agreement"]}</strong> Lookback Agreement • '
        f'Gap half-life <strong>{signal["ou_half_life"]:.0f}d</strong>{badges}'
        f'</div>'
        f'<div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--border-color); font-size: 0.85rem; line-height: 1.5; color: var(--text-secondary);">'
        f'<strong>Why this signal?</strong> {html.escape(explanation)}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")


def _render_tab_dashboard_content(engine, ts_filtered, x_axis, x_title, signal, model_stats, regime_stats, ts, active_target, performance) -> None:
    """Dashboard tab content (excluding Primary Signal which is now above tabs)."""

    # ══════════════════════════════════════════════════════════════════════════════
    # ROW 1: BASE CONVICTION — Full width (the raw signal generator)
    # ══════════════════════════════════════════════════════════════════════════════

    st.markdown("##### Base Conviction Score")
    st.markdown(
        '<p style="color: #888; font-size: 0.85rem;">Overbought% − Oversold% across all lookbacks, with extreme readings weighted 1.5×. '
        'Negative = oversold bias, Positive = overbought bias.</p>',
        unsafe_allow_html=True,
    )

    if "ConvictionRaw" in ts_filtered.columns:
        fig_raw = go.Figure()

        # Area fills for visual clarity
        fig_raw.add_trace(go.Scatter(
            x=x_axis, y=ts_filtered["ConvictionRaw"].clip(lower=0),
            fill="tozeroy", fillcolor="rgba(239,68,68,0.12)", line=dict(width=0), showlegend=False,
        ))
        fig_raw.add_trace(go.Scatter(
            x=x_axis, y=ts_filtered["ConvictionRaw"].clip(upper=0),
            fill="tozeroy", fillcolor="rgba(16,185,129,0.12)", line=dict(width=0), showlegend=False,
        ))

        # Color-coded markers with size variation for threshold emphasis
        conv_colors = []
        marker_sizes = []
        for c in ts_filtered["ConvictionRaw"]:
            if c > 40:
                conv_colors.append(COLOR_RED)
                marker_sizes.append(10)  # Large for extreme overbought
            elif c >= 20:
                conv_colors.append("rgba(239, 68, 68, 0.75)")
                marker_sizes.append(8)  # Smaller size at threshold
            elif c < -40:
                conv_colors.append(COLOR_GREEN)
                marker_sizes.append(10)  # Large for extreme oversold
            elif c <= -20:
                conv_colors.append("rgba(16, 185, 129, 0.75)")
                marker_sizes.append(8)  # Smaller size at threshold
            else:
                conv_colors.append(COLOR_MUTED)
                marker_sizes.append(8)  # Medium for neutral zone

        # Main conviction line with markers
        fig_raw.add_trace(go.Scatter(
            x=x_axis, y=ts_filtered["ConvictionRaw"], mode="lines+markers", name="Raw Conviction",
            line=dict(color=COLOR_GOLD, width=2.0),
            marker=dict(size=marker_sizes, color=conv_colors),
            hovertemplate="Date: %{x}<br>Conviction: %{y:.1f}<extra></extra>"
        ))

        # Reference lines at key thresholds
        fig_raw.add_hline(y=0, line_color="rgba(255,255,255,0.15)", line_width=1)
        fig_raw.add_hline(y=40, line_dash="dash", line_color="rgba(239,68,68,0.25)", line_width=1)
        fig_raw.add_hline(y=20, line_dash="dot", line_color="rgba(239,68,68,0.15)", line_width=1)
        fig_raw.add_hline(y=-20, line_dash="dot", line_color="rgba(16,185,129,0.15)", line_width=1)
        fig_raw.add_hline(y=-40, line_dash="dash", line_color="rgba(16,185,129,0.25)", line_width=1)

        fig_raw.update_layout(
            height=350,
            xaxis_title=None,
            yaxis_title="Conviction",
            yaxis=dict(range=[-155, 155], tickfont=dict(size=10)),
            margin=dict(t=10, l=60, r=20, b=10),
            showlegend=False,
        )
        apply_chart_theme(fig_raw)
        st.plotly_chart(fig_raw)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════════
    # ROW 2: SMOOTHED CONVICTION — Full width (the smoothed, bounded signal)
    # ══════════════════════════════════════════════════════════════════════════════

    st.markdown("##### Smoothed Conviction \u00b7 Leaky Integrator")
    st.markdown(
        '<p style="color: #888; font-size: 0.85rem;">Leaky integration of raw breadth conviction (unity gain). '
        'The band widens when raw breadth thrashes around the smoothed line. It is a stability gauge, not a '
        'confidence interval for the signal.</p>',
        unsafe_allow_html=True,
    )

    fig_conv = go.Figure()

    if "ConvictionUpper" in ts_filtered.columns:
        fig_conv.add_trace(go.Scatter(
            x=x_axis, y=ts_filtered["ConvictionUpper"],
            mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig_conv.add_trace(go.Scatter(
            x=x_axis, y=ts_filtered["ConvictionLower"],
            mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            fill="tonexty", fillcolor="rgba(255,195,0,0.10)", name="Stability Band",
        ))

    # Area fills for conviction zones
    fig_conv.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["ConvictionBounded"].clip(lower=0),
        fill="tozeroy", fillcolor="rgba(239,68,68,0.12)", line=dict(width=0), showlegend=False,
    ))
    fig_conv.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["ConvictionBounded"].clip(upper=0),
        fill="tozeroy", fillcolor="rgba(16,185,129,0.12)", line=dict(width=0), showlegend=False,
    ))

    # Smoothed line
    fig_conv.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["ConvictionBounded"], mode="lines", name="Smoothed Conviction",
        line=dict(color=COLOR_GOLD, width=2.5),
    ))

    for level in (CONVICTION_WEAK, -CONVICTION_WEAK):  # where BUY and SELL begin
        fig_conv.add_hline(y=level, line_dash="dot", line_color="rgba(255,255,255,0.25)", line_width=1)
    fig_conv.add_hline(y=0, line_color="rgba(255,255,255,0.15)", line_width=1)

    fig_conv.update_layout(
        height=350,
        xaxis_title=None,
        yaxis_title="Conviction",
        yaxis=dict(range=[-100, 100], tickfont=dict(size=10)),
        margin=dict(t=10, l=60, r=20, b=10),
        showlegend=False,
    )
    apply_chart_theme(fig_conv)
    st.plotly_chart(fig_conv)

    # Interpretation Card (matching Regime Context style)
    conviction_val = signal["conviction_score"]
    conviction_upper = signal["conviction_upper"]
    conviction_lower = signal["conviction_lower"]
    
    call, strength, regime = classify_conviction(conviction_val)
    if call == "HOLD":
        regime_title = "NEUTRAL ZONE"
        regime_desc = (f"Smoothed conviction is {conviction_val:+.0f}. Cheap and expensive readings across the "
                       f"lookbacks roughly cancel, so there is no directional signal.")
    else:
        regime_title = f"{strength} {'OVERSOLD' if call == 'BUY' else 'OVERBOUGHT'}"
        regime_desc = (f"Smoothed conviction is {conviction_val:+.0f}. The gap to fair value has been persistently "
                       f"{'low' if call == 'BUY' else 'high'} for its own recent history. "
                       f"{_track_record(performance, call.lower())}")

    confidence_note = (
        f"Band width {conviction_upper - conviction_lower:.0f} points: how much raw breadth has been jumping around "
        f"the smoothed line. It says nothing about whether the signal is right."
    )

    st.markdown(f"""
    <div class="metric-card" style="padding: 1.25rem;">
        <h4 style="color: var(--text-muted); font-size: 0.75rem; margin-bottom: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">{html.escape(regime_title)}</h4>
        <p style="color: var(--text-secondary); font-size: 0.85rem; line-height: 1.7; margin: 0;">{html.escape(regime_desc)}</p>
        <p style="color: var(--text-muted); font-size: 0.75rem; line-height: 1.6; margin: 0.75rem 0 0 0; font-style: italic;">{html.escape(confidence_note)}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════════
    # ROW 4: MARKET STATE — Category: Regime & Breadth
    # ══════════════════════════════════════════════════════════════════════════════

    st.markdown("##### Market State")

    # Top row: 3 metric cards (Breadth + Regime)
    reg_col1, reg_col2, reg_col3 = st.columns(3)

    with reg_col1:
        _render_metric_card("OVERSOLD BREADTH", f'{signal["oversold_breadth"]:.0f}%', "Lookbacks in undervalued zones",
                           "success" if signal["oversold_breadth"] > 60 else "neutral")

    with reg_col2:
        _render_metric_card("OVERBOUGHT BREADTH", f'{signal["overbought_breadth"]:.0f}%', "Lookbacks in overvalued zones",
                           "danger" if signal["overbought_breadth"] > 60 else "neutral")

    with reg_col3:
        curr_regime = signal["regime"]
        regime_short = curr_regime.replace("STRONGLY ", "").replace("OVERSOLD", "OS").replace("OVERBOUGHT", "OB")
        regime_color = "success" if "OVERSOLD" in curr_regime else "danger" if "OVERBOUGHT" in curr_regime else "neutral"
        _render_metric_card("CURRENT REGIME", regime_short, f"Gap half-life {signal['ou_half_life']:.0f}d", regime_color)

    st.markdown("")

    # Bottom row: how the whole history splits between regimes
    total = len(ts)
    os_total = regime_stats["strongly_oversold"] + regime_stats["oversold"]
    ob_total = regime_stats["strongly_overbought"] + regime_stats["overbought"]
    interp_title = "TIME SPENT IN EACH REGIME"
    interp_text = (
        f"Over {total:,} observations: oversold {os_total / total:.0%} ({regime_stats['strongly_oversold']} strongly), "
        f"neutral {regime_stats['neutral'] / total:.0%}, overbought {ob_total / total:.0%} "
        f"({regime_stats['strongly_overbought']} strongly)."
    )

    st.markdown(f"""
    <div class="metric-card" style="padding: 1.25rem;">
        <h4 style="color: var(--text-muted); font-size: 0.75rem; margin-bottom: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">{interp_title}</h4>
        <p style="color: var(--text-secondary); font-size: 0.85rem; line-height: 1.7; margin: 0;">{interp_text}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════════
    # ROW 5: MODEL QUALITY — Category: Engine Diagnostics
    # ══════════════════════════════════════════════════════════════════════════════
    
    st.markdown("##### Model Quality")
    
    qual_col1, qual_col2, qual_col3, qual_col4 = st.columns(4)
    
    with qual_col1:
        r2_class = "success" if model_stats["r2_oos"] > 0.7 else "warning" if model_stats["r2_oos"] > 0.4 else "danger"
        _render_metric_card("OOS R²", f"{model_stats['r2_oos']:.3f}", "Walk-forward fit", r2_class)

    with qual_col2:
        r2_rw = model_stats.get("r2_vs_rw", 0.0)
        rw_class = "success" if r2_rw > 0.05 else "warning" if r2_rw > -0.05 else "danger"
        rw_value = f"{r2_rw:+.3f}" if abs(r2_rw) < 100 else f"{r2_rw:+.0f}"
        _render_metric_card("R² vs RW", rw_value, "Vs random walk", rw_class)

    with qual_col3:
        h = signal["hurst"]
        h_label = "MR" if h < 0.40 else "Trend" if h > 0.60 else "RW"
        h_class = "success" if h < 0.40 else "danger" if h > 0.60 else "neutral"
        _render_metric_card("DFA Hurst", f"{h:.2f}", h_label, h_class)

    with qual_col4:
        sp_class = "success" if signal["model_spread"] < 0.5 else "warning" if signal["model_spread"] < 1.5 else "danger"
        _render_metric_card("Model Spread", f"{signal['model_spread']:.2f}", "Ensemble std dev", sp_class)

    if model_stats.get("r2_vs_rw", 0.0) < 0:
        st.warning(
            f"**Fair value tracks the target far less closely than yesterday's value does** "
            f"(R² vs random walk = {model_stats['r2_vs_rw']:+.1f}). The OOS R² beside it looks high only because "
            "it is measured against a flat average, which any slow-moving series beats. Read the gap as a "
            "gauge of relative cheapness, not as a forecast.",
            icon="⚠️",
        )

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════════
    # ROW 6: FAIR VALUE — Category: Valuation Output
    # ══════════════════════════════════════════════════════════════════════════════
    
    st.markdown("##### Actual vs Walk-Forward Fair Value")
    st.markdown('<p style="color: #888; font-size: 0.85rem;">Out-of-sample ensemble prediction. The blue band is disagreement between the four models; the gold band is the 95% range for the gap if it keeps reverting as it has over the past year.</p>', unsafe_allow_html=True)

    fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4], shared_xaxes=True, vertical_spacing=0.05)

    fig.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["Actual"], mode="lines", name="Actual",
        line=dict(color=COLOR_GOLD, width=2),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["FairValue"], mode="lines", name="Fair Value (OOS)",
        line=dict(color=COLOR_CYAN, width=2, dash="dot"),
    ), row=1, col=1)

    if "ModelSpread" in ts_filtered.columns:
        upper = ts_filtered["FairValue"] + ts_filtered["ModelSpread"]
        lower = ts_filtered["FairValue"] - ts_filtered["ModelSpread"]
        fig.add_trace(go.Scatter(
            x=x_axis, y=upper, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x_axis, y=lower, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(6,182,212,0.08)",
            name="Model Disagreement", hoverinfo="skip",
        ), row=1, col=1)

    bar_colors = [COLOR_GREEN if r < 0 else COLOR_RED for r in ts_filtered["Residual"]]
    fig.add_trace(go.Bar(
        x=x_axis, y=ts_filtered["Residual"], name="Residual (OOS)",
        marker_color=bar_colors, showlegend=False,
    ), row=2, col=1)
    fig.add_hline(y=0, line_color=COLOR_GOLD, line_width=1, row=2, col=1)

    if hasattr(engine, "ou_projection") and len(engine.ou_projection) > 0 and pd.api.types.is_datetime64_any_dtype(ts["Date"]):
        last_date = ts["Date"].iloc[-1]
        proj_dates = pd.bdate_range(start=last_date, periods=OU_PROJECTION_DAYS + 1)[1:]

        fig.add_trace(go.Scatter(
            x=proj_dates, y=engine.ou_projection,
            mode="lines", name="OU Projection",
            line=dict(color=COLOR_GOLD, width=1.5, dash="dot"), opacity=0.5,
        ), row=2, col=1)

        if len(engine.ou_projection_upper) > 0:
            fig.add_trace(go.Scatter(
                x=proj_dates, y=engine.ou_projection_upper,
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ), row=2, col=1)
            fig.add_trace(go.Scatter(
                x=proj_dates, y=engine.ou_projection_lower,
                mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(255,195,0,0.15)",
                name="95% Range", hoverinfo="skip",
            ), row=2, col=1)

    fig.update_layout(height=550, legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig.update_yaxes(title_text=active_target, row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=2, col=1)
    apply_chart_theme(fig)
    st.plotly_chart(fig)


def _render_tab_breadth(ts_filtered, x_axis, x_title) -> None:
    """Breadth Topology: Conformal zones and extreme distributions."""

    st.markdown("##### Market Breadth")
    st.markdown(
        '<p style="color: #888; font-size: 0.85rem;">Oversold/overbought breadth across lookback windows</p>',
        unsafe_allow_html=True,
    )

    fig_zones = go.Figure()
    fig_zones.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["OversoldBreadth"],
        fill="tozeroy", fillcolor="rgba(16,185,129,0.15)",
        line=dict(color=COLOR_GREEN, width=2), name="Oversold",
    ))
    fig_zones.add_trace(go.Scatter(
        x=x_axis, y=ts_filtered["OverboughtBreadth"],
        fill="tozeroy", fillcolor="rgba(239,68,68,0.15)",
        line=dict(color=COLOR_RED, width=2), name="Overbought",
    ))
    fig_zones.add_hline(y=60, line_dash="dash", line_color="rgba(255,195,0,0.2)", line_width=1)
    fig_zones.update_layout(
        height=350,
        xaxis_title=None,
        yaxis_title="Breadth %",
        yaxis=dict(range=[0, 100], tickfont=dict(size=10)),
        margin=dict(t=10, l=60, r=20, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=9)),
    )
    apply_chart_theme(fig_zones)
    st.plotly_chart(fig_zones)

    st.markdown("---")
    st.markdown("##### Signal Frequency")
    st.markdown(
        '<p style="color: #888; font-size: 0.85rem;">Z-score threshold crossovers (±1σ)</p>',
        unsafe_allow_html=True,
    )

    fig_signals = go.Figure()
    fig_signals.add_trace(go.Bar(
        x=x_axis, y=ts_filtered["BuySignalBreadth"], name="Buy",
        marker=dict(color=COLOR_GREEN, opacity=0.8),
    ))
    fig_signals.add_trace(go.Bar(
        x=x_axis, y=-ts_filtered["SellSignalBreadth"], name="Sell",
        marker=dict(color=COLOR_RED, opacity=0.8),
    ))
    fig_signals.update_layout(
        height=300,
        xaxis_title=None,
        yaxis_title="Count",
        barmode="relative",
        margin=dict(t=10, l=60, r=20, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=9)),
    )
    apply_chart_theme(fig_signals)
    st.plotly_chart(fig_signals)

    st.markdown("---")
    st.markdown("##### Average Z-Score")
    st.markdown(
        '<p style="color: #888; font-size: 0.85rem;">Multi-lookback z-score composite</p>',
        unsafe_allow_html=True,
    )

    fig_z = go.Figure()
    bar_colors = [COLOR_GREEN if z < -1 else COLOR_RED if z > 1 else COLOR_MUTED for z in ts_filtered["AvgZ"]]
    fig_z.add_trace(go.Bar(x=x_axis, y=ts_filtered["AvgZ"], marker_color=bar_colors, name="Avg Z", opacity=0.8))
    fig_z.add_hline(y=0, line_color="rgba(255,255,255,0.15)", line_width=1)
    fig_z.add_hline(y=2, line_dash="dash", line_color="rgba(239,68,68,0.25)", line_width=1)
    fig_z.add_hline(y=-2, line_dash="dash", line_color="rgba(16,185,129,0.25)", line_width=1)
    fig_z.update_layout(
        height=300,
        xaxis_title=None,
        yaxis_title="Z-Score",
        margin=dict(t=10, l=60, r=20, b=10),
        showlegend=False,
    )
    apply_chart_theme(fig_z)
    st.plotly_chart(fig_z)

    st.markdown("---")
    st.markdown("##### Current Lookback States")

    for lb in LOOKBACK_WINDOWS:
        if f"Z_{lb}" not in ts_filtered.columns:
            continue
        z = ts_filtered[f"Z_{lb}"].iloc[-1]
        zone = ts_filtered[f"Zone_{lb}"].iloc[-1]
        zone_color = COLOR_GREEN if "Under" in zone else COLOR_RED if "Over" in zone else COLOR_MUTED
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; padding: 0.5rem; border-bottom: 1px solid #2A2A2A;">
            <span style="color: #888; font-size: 0.85rem;">{lb}-Day</span>
            <span style="color: {zone_color}; font-weight: 600; font-size: 0.85rem;">{zone} ({z:+.2f})</span>
        </div>
        """, unsafe_allow_html=True)


def _render_tab_data(ts_filtered, ts, active_target) -> None:
    """Data Table: Time series data with export functionality."""
    st.markdown(f"##### Time Series Data ({len(ts_filtered)} observations)")

    display_cols = [
        "Date", "Actual", "FairValue", "Residual", "ModelSpread", "AvgZ",
        "OversoldBreadth", "OverboughtBreadth", "ConvictionScore", "Regime",
        "BullishDiv", "BearishDiv",
    ]
    display_cols = [c for c in display_cols if c in ts_filtered.columns]

    display_df = ts_filtered[display_cols].copy()
    rounding = {
        "AvgZ": 3, "ModelSpread": 3, "FairValue": 2,
        "Residual": 1, "ConvictionScore": 1, "OversoldBreadth": 1, "OverboughtBreadth": 1,
    }
    for col, decimals in rounding.items():
        if col in display_df.columns:
            display_df[col] = display_df[col].round(decimals)

    if "BullishDiv" in display_df.columns:
        display_df["BullishDiv"] = display_df["BullishDiv"].apply(lambda x: "🟢" if x else "")
    if "BearishDiv" in display_df.columns:
        display_df["BearishDiv"] = display_df["BearishDiv"].apply(lambda x: "🔴" if x else "")

    st.dataframe(display_df, hide_index=True, height=500)

    csv_data = ts.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Full CSV", csv_data,
        f"aarambh_{active_target}_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv",
    )


def _render_tab_ml_diagnostics(engine, ts, signal, performance) -> None:
    """ML Diagnostics: gap dynamics, predictor weights and the signal track record."""

    st.markdown("##### Gap Dynamics")

    adf, kpss_p = signal["adf_pvalue"], signal["kpss_pvalue"]
    show_p = lambda p: f"{p:.3f}" if np.isfinite(p) else "N/A"
    ou_col1, ou_col2, ou_col3 = st.columns(3)
    with ou_col1:
        _render_metric_card("Gap Half-Life", f"{signal['ou_half_life']:.0f}d",
                            f"Past year · {signal['ou_half_life_full']:.0f}d over full history", "primary")
    with ou_col2:
        _render_metric_card("ADF p-value", show_p(adf), "Low = gap reverts", "success" if adf < 0.05 else "danger")
    with ou_col3:
        _render_metric_card("KPSS p-value", show_p(kpss_p), "High = no drift detected",
                            "success" if kpss_p > 0.05 else "danger")

    st.markdown("")
    stationarity = "stationary ✅" if adf < 0.05 and kpss_p > 0.05 else "mixed or non-stationary ⚠️"
    speed = "in line with ✅" if signal["theta_stable"] else "more than 2× away from ⚠️"
    st.markdown(f"**Gap:** {stationarity} | **Current reversion speed:** {speed} its full history")

    st.markdown("---")
    st.markdown("##### Feature Impact")
    st.markdown('<p style="color: #888; font-size: 0.85rem;">Share of the ensemble\'s standardised coefficients. '
                'Correlated predictors split weight arbitrarily between them.</p>', unsafe_allow_html=True)

    impacts = engine.latest_feature_impacts
    if impacts:
        fig_imp = go.Figure(go.Bar(
            x=list(impacts.values())[::-1], y=list(impacts)[::-1], orientation="h",
            marker=dict(color=COLOR_CYAN, opacity=0.8), hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))
        fig_imp.update_layout(height=max(280, len(impacts) * 32), xaxis_title="Contribution %", showlegend=False)
        apply_chart_theme(fig_imp)
        st.plotly_chart(fig_imp)

        history = engine.get_feature_impact_history()
        history.insert(0, "Refit Date", ts["Date"].to_numpy()[history.pop("index").to_numpy()])
        if pd.api.types.is_datetime64_any_dtype(history["Refit Date"]):
            history["Refit Date"] = history["Refit Date"].dt.date
        st.markdown("###### Impact History (last 10 refits)")
        st.dataframe(history.tail(10).round(1), hide_index=True, height=200)
    else:
        st.info("Feature impact data not available for current configuration.")

    st.markdown("---")
    on_returns = record_basis(performance) == "benchmark return"
    st.markdown("##### Signal Track Record vs Buy-and-Hold" if on_returns
                else "##### Signal Track Record (forward change in target)")
    st.markdown(
        '<p style="color: #888;"><strong>Excess</strong> is the average after a signal minus the average over all '
        'days, signed so positive means the signal was right. Entry is at the next close. <strong>Episodes</strong> '
        'counts separate signal runs: the real sample size. <strong>p</strong> is the share of placebo signals with '
        'the same clustering that did at least as well; <strong>adjusted p</strong> allows for testing six things at '
        'once, and only below 0.05 counts as evidence. No transaction costs.</p>',
        unsafe_allow_html=True,
    )
    if not on_returns:
        st.warning(
            "No benchmark column selected, so these are forward changes in the **target**, not returns. "
            "A PE falls on an earnings upgrade with price unchanged, so this does not establish that signals "
            "say anything about the index.",
            icon="⚠️",
        )

    rows = []
    for period in FORWARD_HORIZONS:
        for label, side in (("🟢 BUY", "buy"), ("🔴 SELL", "sell"), ("BUY, simple rule", "simple")):
            r = performance[period][side]
            has = r["count"] > 0
            rows.append({
                "Horizon": f"{period} days",
                "Signal": label,
                "Hold Throughout": f"{performance[period]['bench_avg']:+.2f}%",
                "After Signal": f"{r['avg']:+.2f}%" if has else "N/A",
                "Excess": f"{r['excess']:+.2f}%" if has else "N/A",
                "p": f"{r['p_value']:.3f}" if has else "N/A",
                "Adjusted p": f"{r['p_adjusted']:.2f}" if has and "p_adjusted" in r else "—",
                "Episodes": r["episodes"],
                "Signal Days": r["count"],
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    reliable = [
        f"{side.upper()} at {h} days" for h in FORWARD_HORIZONS for side in ("buy", "sell")
        if performance[h][side]["p_adjusted"] < 0.05 and performance[h][side]["excess"] > 0
    ]
    last = performance[FORWARD_HORIZONS[-1]]
    beats_simple = last["buy"]["excess"] > last["simple"]["excess"]
    st.info(
        ("**Reliable on this data:** " + ", ".join(reliable) + ". " if reliable else
         "**No signal has a statistically reliable edge on this data.** ")
        + f"The *simple rule* row uses no model at all, only the target against its own trailing average. At "
          f"{FORWARD_HORIZONS[-1]} days its BUY excess is {last['simple']['excess']:+.2f}% against the model's "
          f"{last['buy']['excess']:+.2f}%"
        + (". A small gap between them means the model is adding little." if beats_simple
           else ", so the model is not adding value there."),
        icon="ℹ️",
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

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


def main() -> None:
    # ── Sidebar: Data Source ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0; margin-bottom: 1rem;">
            <div style="font-size: 1.75rem; font-weight: 800; color: #FFC300;">AARAMBH</div>
            <div style="color: #888888; font-size: 0.75rem; margin-top: 0.25rem;">आरंभ | Fair Value Breadth</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        st.markdown('<div class="sidebar-title">📁 Data Source</div>', unsafe_allow_html=True)
        # Data enters the session only through Run Analysis, so choosing a file or
        # editing the URL never starts an analysis by itself.
        if "data" in st.session_state:
            st.caption(f"Loaded: {st.session_state['data_label']}")
            if st.button("🔄 Reset Analysis", type="secondary",
                         help="Unload the data and fetch a fresh copy on the next run."):
                load_google_sheet.clear()
                for key in ("data", "data_label", *ACTIVE_CONFIG_KEYS):
                    st.session_state.pop(key, None)
                st.rerun()
        else:
            data_source = st.radio(
                "Source", ["📊 Google Sheets", "📤 Upload"],
                horizontal=True, label_visibility="collapsed",
            )
            uploaded_file, sheet_url = None, ""
            if data_source == "📤 Upload":
                uploaded_file = st.file_uploader("CSV/Excel", type=["csv", "xlsx"], label_visibility="collapsed")
            else:
                sheet_url = st.text_input("Sheet URL", value=get_default_sheet_url(),
                                          label_visibility="collapsed").strip()

            if st.button("🚀 Run Analysis", type="primary", disabled=not (uploaded_file or sheet_url)):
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

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── Landing page when no data loaded ──────────────────────────────────
    df = st.session_state.get("data")
    if df is None:
        _render_header()
        _render_landing_page()
        _render_footer()
        return

    # ── Sidebar: Model Configuration ──────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Need 2+ numeric columns.")
        return

    with st.sidebar:
        st.markdown('<div class="sidebar-title">🧠 Model Configuration</div>', unsafe_allow_html=True)

        # The active configuration is what the engine runs on. The widgets below only
        # stage changes; nothing is recomputed until Apply copies them across.
        active = _active_configuration(df, numeric_cols, all_cols)

        target_col = st.selectbox(
            "Target Variable", numeric_cols, index=numeric_cols.index(active["target"]),
        )
        date_options = ["None"] + all_cols
        date_col = st.selectbox("Date Column", date_options, index=date_options.index(active["date"]))

        bench_options = ["None"] + [c for c in numeric_cols if c != target_col]
        benchmark_col = st.selectbox(
            "Benchmark Price Column", bench_options,
            index=bench_options.index(active["benchmark"]) if active["benchmark"] in bench_options else 0,
            help=("Index level used to score signals against forward RETURNS and buy-and-hold. "
                  "Without it, performance can only be measured as forward change in the target, "
                  "which does not establish that a signal says anything about the index."),
        )

        available = [c for c in numeric_cols if c not in (target_col, benchmark_col)]
        with st.expander("📊 Predictor Columns", expanded=False):
            staged_features = st.multiselect(
                "Predictor Columns", options=available,
                default=[f for f in active["features"] if f in available],
                label_visibility="collapsed",
                help="These columns are used as predictors for walk-forward fair value regression.",
            )
            st.caption(f"{len(staged_features)} of {len(available)} selected")

        staged = {"target": target_col, "date": date_col, "benchmark": benchmark_col,
                  "features": tuple(staged_features)}
        changed = [name for name in ("target", "date", "benchmark") if staged[name] != active[name]]
        if set(staged_features) != set(active["features"]):
            changed.append("predictors")

        if not staged_features:
            st.warning("⚠️ Select at least one predictor.")
        elif changed:
            st.caption(f"Pending: {', '.join(changed)}")
        if st.button(
            "✅ Apply Configuration" if changed else "No changes",
            disabled=not (changed and staged_features),
            type="primary" if changed else "secondary",
        ):
            for name, value in staged.items():
                st.session_state[f"active_{name}"] = value
            st.rerun()

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # System Information Box (Collapsed by default)
        with st.expander("⚙️ System Information", expanded=False):
            st.markdown(f"""
            <div style='padding: 0.5rem 0;'>
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem;'>
                    <div>
                        <div style='font-size: 0.65rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.25rem;'>Version</div>
                        <div style='font-size: 0.8rem; color: var(--text-primary); font-weight: 600;'>{VERSION}</div>
                    </div>
                </div>
                <div style='margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--border-color);'>
                    <div style='font-size: 0.65rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.5rem;'>Core Components</div>
                    <div style='display: flex; flex-wrap: wrap; gap: 0.5rem;'>
                        <span style='font-size: 0.7rem; color: var(--text-secondary); background: rgba(255,195,0,0.1); padding: 0.25rem 0.5rem; border-radius: 4px; border: 1px solid rgba(255,195,0,0.2);'>Walk-Forward</span>
                        <span style='font-size: 0.7rem; color: var(--text-secondary); background: rgba(6,182,212,0.1); padding: 0.25rem 0.5rem; border-radius: 4px; border: 1px solid rgba(6,182,212,0.2);'>OU Half-Life</span>
                        <span style='font-size: 0.7rem; color: var(--text-secondary); background: rgba(255,195,0,0.1); padding: 0.25rem 0.5rem; border-radius: 4px; border: 1px solid rgba(255,195,0,0.2);'>Leaky Integrator</span>
                        <span style='font-size: 0.7rem; color: var(--text-secondary); background: rgba(136,136,136,0.1); padding: 0.25rem 0.5rem; border-radius: 4px; border: 1px solid rgba(136,136,136,0.2);'>DFA Hurst</span>
                    </div>
                </div>
                <div style='margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--border-color);'>
                    <div style='font-size: 0.65rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.5rem;'>Configuration</div>
                    <div style='font-size: 0.75rem; color: var(--text-secondary); line-height: 1.6;'>
                        <div style='margin-bottom: 0.25rem;'><strong style='color: var(--text-muted);'>Lookbacks:</strong> {', '.join(f'{lb}D' for lb in LOOKBACK_WINDOWS)}</div>
                        <div><strong style='color: var(--text-muted);'>Stationarity Tests:</strong> {'<span style="color: var(--success-green);">● ADF / KPSS active</span>' if _HAS_STATSMODELS else '<span style="color: var(--warning-amber);">⚠ statsmodels missing</span>'}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    active_target, active_date = active["target"], active["date"]
    active_features, active_benchmark = list(active["features"]), active["benchmark"]

    # ── Data staleness warning ────────────────────────────────────────────
    if active_date != "None" and active_date in df.columns:
        dates = parse_dates(df[active_date])
        dup_mask = dates.notna() & dates.duplicated(keep="first")
        if dup_mask.any():
            dup_labels = df.loc[dup_mask, active_date].astype(str).unique().tolist()
            shown = ", ".join(dup_labels[:5]) + (" …" if len(dup_labels) > 5 else "")
            logger.warning("Duplicate Dates", f"{int(dup_mask.sum())} row(s) dropped: {shown}")
            st.warning(
                f"⚠️ {int(dup_mask.sum())} row(s) in **{active_date}** repeat an earlier date "
                f"({shown}). Only the first row for each date is used; check the source data for a typo."
            )
        dates = dates.dropna()
        if len(dates) > 0:
            latest_date = dates.max().to_pydatetime()
            if latest_date.tzinfo is not None:
                latest_date = latest_date.replace(tzinfo=None)
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            data_age = (now_utc - latest_date).days
            if data_age > STALENESS_DAYS:
                st.markdown(f"""
                <div style="background: rgba(239,68,68,0.1); border: 1px solid {COLOR_RED}; border-radius: 10px;
                            padding: 0.75rem 1.25rem; margin-bottom: 1rem; display: flex; align-items: center; gap: 12px;">
                    <span style="font-size: 1.4rem;">⚠️</span>
                    <div>
                        <span style="color: {COLOR_RED}; font-weight: 700;">Stale Data</span>
                        <span style="color: #888; font-size: 0.85rem;"> — Last data point is <b>{latest_date.strftime('%d %b %Y')}</b> ({data_age} days ago). Update your data source.</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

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
            f"Deselect it under Predictor Columns in the sidebar and press Apply.",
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
        st.info(
            f"**{active_target}** jumped on {where} while **{active_benchmark}** did not, which points to a "
            f"change in how it is calculated (NSE moved index PE to consolidated earnings on 31 Mar 2021). "
            f"Earlier values are rescaled to the current basis so the jump is not read as cheapness.",
            icon="ℹ️",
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
    model_stats = engine.get_model_stats()
    regime_stats = engine.get_regime_stats()
    ts = engine.ts_data.copy()

    if active_date != "None" and active_date in data.columns:
        ts["Date"] = pd.to_datetime(data[active_date].values)
    else:
        ts["Date"] = np.arange(len(ts))

    # ── Primary Signal (Above Tabs, Always Visible) ───────────────────────
    _render_primary_signal(signal, performance)

    # ── Timeframe Filter (Swing-style button row) ─────────────────────────
    # Initialize session state for timeframe selection
    if 'tf_selected' not in st.session_state:
        st.session_state.tf_selected = '1Y'
    
    TIMEFRAMES = {
        '1M': 21,
        '6M': 126,
        '1Y': 252,
        '2Y': 504,
        'ALL': None
    }

    # Custom CSS for full-width timeframe buttons
    st.markdown("""
    <style>
        div[data-testid="stHorizontalBlock"] button[kind="secondary"],
        div[data-testid="stHorizontalBlock"] button[kind="primary"] {
            width: 100% !important;
        }
    </style>
    """, unsafe_allow_html=True)

    # Create button row with equal-width columns
    tf_cols = st.columns(len(TIMEFRAMES))

    for i, tf in enumerate(TIMEFRAMES.keys()):
        with tf_cols[i]:
            # Determine button type based on selection
            btn_type = "primary" if st.session_state.tf_selected == tf else "secondary"

            # Create button
            if st.button(tf, key=f"tf_{tf}", type=btn_type):
                st.session_state.tf_selected = tf
                st.rerun()
    
    # Get selected timeframe
    selected_tf = st.session_state.tf_selected

    ts_filtered = ts.copy()
    if selected_tf != "ALL":
        if active_date != "None" and pd.api.types.is_datetime64_any_dtype(ts["Date"]):
            max_date = ts["Date"].max()
            offsets = {
                "1M": pd.DateOffset(months=1), "6M": pd.DateOffset(months=6),
                "1Y": pd.DateOffset(years=1), "2Y": pd.DateOffset(years=2),
            }
            cutoff = max_date - offsets.get(selected_tf, pd.DateOffset(years=1))
            ts_filtered = ts[ts["Date"] >= cutoff]
        else:
            n_days = TIMEFRAME_TRADING_DAYS.get(selected_tf, 252)
            ts_filtered = ts.iloc[max(0, len(ts) - n_days) :]

    x_axis = ts_filtered["Date"]
    x_title = "Date" if active_date != "None" else "Index"

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab_dashboard, tab_breadth, tab_ml, tab_data = st.tabs([
        "**📊 Dashboard**",
        "**🗺️ Breadth Topology**",
        "**🧠 ML Diagnostics**",
        "**📋 Data Table**",
    ])

    with tab_dashboard:
        _render_tab_dashboard_content(engine, ts_filtered, x_axis, x_title, signal, model_stats, regime_stats, ts, active_target, performance)

    with tab_breadth:
        _render_tab_breadth(ts_filtered, x_axis, x_title)

    with tab_ml:
        _render_tab_ml_diagnostics(engine, ts, signal, performance)

    with tab_data:
        _render_tab_data(ts_filtered, ts, active_target)

    _render_footer()


if __name__ == "__main__":
    main()
