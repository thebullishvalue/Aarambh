"""From a sheet and a configuration to everything the pages show: no UI.

``prepare`` checks and cleans the inputs, ``run_engine`` is the slow part (it runs in a
background job), and ``build_analysis`` turns its result into one ``Analysis``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import bridge_spikes, clean_data, future_dated, parse_dates, splice_definition_breaks
from .engine import (
    CONVICTION_WEAK,
    FORWARD_HORIZONS,
    LOOKBACK_WINDOWS,
    MIN_DATA_POINTS,
    PERFORMANCE_BURN_IN,
    SIGNIFICANCE,
    Z_THRESHOLD,
    FairValueEngine,
    classify_conviction,
    find_circular_predictors,
    signal_episodes,
)

#: The fewest episodes worth judging. SIGNIFICANCE is the adjusted p-value below which one counts as evidence.
MIN_EPISODES = 3
#: Sessions a predictor may go without a new value before the reader is told.
STALE_PREDICTOR_ROWS = 5
#: The horizon the headline record is stated on.
HEADLINE_HORIZON = FORWARD_HORIZONS[-1]


class InputError(ValueError):
    """The chosen inputs cannot carry an analysis. The message is written for the reader."""


@dataclass(frozen=True)
class Config:
    """What the engine is asked to do. ``None`` means the sheet has no such column."""

    target: str
    date: str | None
    benchmark: str | None
    features: tuple[str, ...]


@dataclass
class Prepared:
    """Clean, aligned engine inputs."""

    config: Config
    dates: pd.Series                      # timestamps, or row numbers when the sheet has no dates
    X: np.ndarray
    y: np.ndarray
    benchmark: np.ndarray | None
    breaks: dict[str, list[int]]          # column -> rows where its definition changed
    duplicates: list[str]                 # date labels that repeat an earlier row
    duplicate_rows: int
    spikes: list[int] = field(default_factory=list)          # rows where the benchmark was a typing slip
    future: list[str] = field(default_factory=list)          # date labels after today, left out
    stale: dict[str, int] = field(default_factory=dict)      # predictor -> sessions its last value is carried over


@dataclass
class Analysis:
    """One finished run, as the pages read it."""

    config: Config
    ts: pd.DataFrame                      # one row per session, indexed by date (or row number)
    signal: dict
    performance: dict
    stats: dict
    impacts: dict
    projection: pd.DataFrame              # expected gap ahead, with its 95% band
    prepared: Prepared
    episodes: list[dict] = field(default_factory=list)

    @property
    def dated(self) -> bool:
        return isinstance(self.ts.index, pd.DatetimeIndex)

    @property
    def asof(self):
        return self.ts.index[-1]

    @property
    def on_returns(self) -> bool:
        """Whether the record is scored on benchmark returns rather than moves in the target."""
        return self.performance[FORWARD_HORIZONS[0]]["basis"] == "benchmark return"

    @property
    def outcome_column(self) -> str:
        return f"{'FwdRet_' if self.on_returns else 'FwdChg_'}{HEADLINE_HORIZON}"


def prepare(df: pd.DataFrame, config: Config) -> Prepared:
    """Clean the chosen columns, or raise ``InputError`` saying what to change."""
    features = list(config.features)
    if not features:
        raise InputError("No predictor is selected. Fair value needs at least one.")

    data = clean_data(df, config.target, features + ([config.benchmark] if config.benchmark else []), config.date)
    if config.date and not parse_dates(df[config.date]).notna().any():
        raise InputError(f"No date could be read in {config.date}. Pick another date column, or None to use the rows "
                         f"in sheet order.")
    if len(data) < MIN_DATA_POINTS:
        raise InputError(f"Only {len(data)} usable rows were found, and the walk-forward model needs at least "
                         f"{MIN_DATA_POINTS}.")

    circular = find_circular_predictors(data, config.target, features)
    if circular:
        listed = ", ".join(f"{name} (correlation {corr:.3f})" for name, corr in circular)
        raise InputError(f"{listed} restate{'s' * (len(circular) == 1)} the target rather than explaining it. Fair value would equal the "
                         f"target, and the gap would be rounding error. Take {'it' if len(circular) == 1 else 'them'} out of the predictors.")

    labels: list[str] = []
    rows, future = 0, []
    if config.date:
        dates = parse_dates(df[config.date])
        ahead = future_dated(dates)
        future = df.loc[ahead, config.date].astype(str).unique().tolist()
        dates = dates.mask(ahead)
        repeated = dates.notna() & dates.duplicated(keep="first")
        rows = int(repeated.sum())
        labels = df.loc[repeated, config.date].astype(str).unique().tolist()

    benchmark = data[config.benchmark].to_numpy(dtype=float) if config.benchmark else None
    spikes: list[int] = []
    if benchmark is not None:
        benchmark, spikes = bridge_spikes(benchmark)
    breaks: dict[str, list[int]] = {}
    for name in (config.target, *features):           # PB and PE are price-linked alike, and NSE has redefined both
        data[name], rows_at = splice_definition_breaks(data[name].to_numpy(dtype=float), benchmark)
        if rows_at:
            breaks[name] = rows_at

    seen = clean_data(df, config.target, features, config.date, fill=False)[features].notna().to_numpy()
    carried = {f: int(np.argmax(seen[::-1, i])) for i, f in enumerate(features) if seen[:, i].any()}
    return Prepared(
        config=config,
        dates=pd.to_datetime(data[config.date]) if config.date else pd.Series(np.arange(len(data))),
        X=data[features].to_numpy(dtype=float), y=data[config.target].to_numpy(dtype=float), benchmark=benchmark,
        breaks=breaks, duplicates=labels, duplicate_rows=rows,
        spikes=spikes, future=future, stale={f: k for f, k in carried.items() if k > STALE_PREDICTOR_ROWS},
    )


def run_engine(prepared: Prepared, report: Callable[[float, str], None] | None = None) -> FairValueEngine:
    return FairValueEngine().fit(prepared.X, prepared.y, feature_names=list(prepared.config.features),
                                 progress_callback=report, benchmark=prepared.benchmark)


def build_analysis(prepared: Prepared, engine: FairValueEngine) -> Analysis:
    ts = engine.ts_data.copy()
    ts.index = pd.DatetimeIndex(prepared.dates) if prepared.config.date else pd.RangeIndex(len(ts))
    ts["Signal"] = [classify_conviction(s)[0] for s in ts["ConvictionBounded"]]

    steps = len(engine.ou_projection)
    ahead = (pd.bdate_range(start=ts.index[-1], periods=steps + 1)[1:] if prepared.config.date
             else pd.RangeIndex(len(ts), len(ts) + steps))
    projection = pd.DataFrame({"Gap": engine.ou_projection, "Upper": engine.ou_projection_upper,
                               "Lower": engine.ou_projection_lower}, index=ahead)

    return Analysis(
        config=prepared.config, ts=ts, signal=engine.get_current_signal(),
        performance=engine.get_signal_performance(), stats=engine.get_model_stats(),
        impacts=dict(engine.latest_feature_impacts), projection=projection, prepared=prepared,
        episodes=[e for e in signal_episodes(ts["ConvictionBounded"].to_numpy()) if e["start"] >= PERFORMANCE_BURN_IN],
    )


# ── Reading the record ───────────────────────────────────────────────────────

def judge(row: dict) -> str:
    """What one signal's record at one horizon amounts to, once all six tests are allowed for."""
    if row["episodes"] < MIN_EPISODES:
        return "TOO FEW"
    if row["p_adjusted"] >= SIGNIFICANCE:
        return "UNPROVEN"
    return "RELIABLE" if row["excess"] > 0 else "CONTRARY"


def reliable_signals(performance: dict) -> list[tuple[str, int]]:
    """``(side, horizon)`` for every signal whose record holds up."""
    return [(side, h) for h in FORWARD_HORIZONS for side in ("buy", "sell")
            if judge(performance[h][side]) == "RELIABLE"]


def side_verdict(performance: dict, side: str) -> tuple[str, int]:
    """The strongest thing the record supports saying about one side, and the horizon it holds at."""
    verdicts = {h: judge(performance[h][side]) for h in reversed(FORWARD_HORIZONS)}
    for wanted in ("RELIABLE", "CONTRARY", "UNPROVEN"):
        for h, verdict in verdicts.items():
            if verdict == wanted:
                return verdict, h
    return "TOO FEW", HEADLINE_HORIZON


def who_closes(signal: dict) -> str:
    """Which side does the closing of a gap: "target", "fair", "neither", "varies", or "" when it cannot be said.

    A side is named only when it did more than twice as much over the whole history and led in every
    quarter of it. One stretch of years can carry the average: on NIFTY PE it is 2016 to 2021.
    """
    target, fair, quarters = signal["target_closes"], signal["fair_closes"], signal["closes_by_quarter"]
    if not np.isfinite([target, fair, *np.ravel(quarters)]).all():
        return ""
    if target + fair <= 0:
        return "neither"
    if fair > 2 * target and all(f > t for t, f in quarters):
        return "fair"
    if target > 2 * fair and all(t > f for t, f in quarters):
        return "target"
    return "varies"


def lookbacks(ts: pd.DataFrame) -> list[int]:
    """The lookbacks this history is long enough to have."""
    return [lb for lb in LOOKBACK_WINDOWS if f"Z_{lb}" in ts.columns]


def lookback_state(z: float) -> str:
    """One lookback's reading of the gap."""
    if not np.isfinite(z):
        return "NOT FORMED"
    return "CHEAP" if z <= -Z_THRESHOLD else "EXPENSIVE" if z > Z_THRESHOLD else "NORMAL"


def lookback_table(a: Analysis) -> pd.DataFrame:
    """Every lookback's latest reading, and how much of its history it has spent in each state."""
    rows = []
    for lb in lookbacks(a.ts):
        z = a.ts[f"Z_{lb}"]
        seen = z.dropna()
        rows.append({
            "Lookback": f"{lb} sessions", "State": lookback_state(z.iloc[-1]), "Z": z.iloc[-1],
            "Z_Week_Ago": z.iloc[-6] if len(z) > 5 else np.nan,
            "Cheap_%": float((seen <= -Z_THRESHOLD).mean() * 100) if len(seen) else np.nan,
            "Expensive_%": float((seen > Z_THRESHOLD).mean() * 100) if len(seen) else np.nan,
        })
    return pd.DataFrame(rows)


def distance_to(score: float) -> tuple[float, float]:
    """Conviction points to the BUY line below and the SELL line above (negative once crossed)."""
    return score + CONVICTION_WEAK, CONVICTION_WEAK - score
