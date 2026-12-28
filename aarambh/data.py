"""Sheet loading, date parsing, cleaning and splicing: no UI."""

from __future__ import annotations

import io
import re
import urllib.request

import numpy as np
import pandas as pd

from .engine import DEFINITION_BREAK_LIMIT, DEFINITION_BREAK_SIGMAS, MIN_DATA_POINTS

FETCH_TIMEOUT_SECONDS = 30
SPIKE_LIMIT = 0.20      # NIFTY has not moved this far in a day; a slip of a digit does


def _fetch_csv(url: str) -> pd.DataFrame:
    """The table at ``url``. Gives up on a silent server, and says so when Google answers with a sign-in
    page: read as a table, that page failed later with a message about something else."""
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_SECONDS) as response:
        body = response.read()
    if body.lstrip()[:1] == b"<":
        raise ValueError("Google answered with a web page, not the sheet. Share it with anyone who has the link.")
    return pd.read_csv(io.BytesIO(body))


def load_google_sheet(sheet_url: str) -> tuple[pd.DataFrame | None, str | None]:
    """Extract sheet ID and GID from a Google Sheets URL, fetch as CSV.

    Two endpoints are tried. `/export` is the usual one but redirects to a
    rotating `*.googleusercontent.com` shard, which a restricted egress policy
    will refuse even when docs.google.com itself is allowed. `/gviz/tq` serves
    the same rows from docs.google.com directly, so it works behind an
    allowlist; it is the fallback rather than the default because it applies
    Google's own type coercion to the response.
    """
    sheet_id_match = re.search(r"/d/(?!e/)([a-zA-Z0-9-_]+)", sheet_url)     # /d/e/… is a "publish to web" link
    if not sheet_id_match:
        return None, "This is not a link to a Google Sheet. Copy it from the address bar, or from Share → Copy link."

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
            df = _fetch_csv(url)
            if not df.empty:
                return coerce_numeric_text(df), None
            errors.append("empty response")
        except Exception as e:  # network, auth, parse
            errors.append(str(e))

    return None, " | ".join(dict.fromkeys(errors))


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
        return _local(values)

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
        best = _local(fallback) if best is None else best.fillna(_local(fallback))
    return best


def _local(dates: pd.Series) -> pd.Series:
    """The dates as written, without a time zone: one that had it could not be compared with the rest."""
    return dates.dt.tz_localize(None) if getattr(dates.dtype, "tz", None) is not None else dates


def future_dated(dates: pd.Series) -> pd.Series:
    """Rows dated after today, which only a typo can be. A day's grace covers a server behind India's clock."""
    return dates > pd.Timestamp.now() + pd.Timedelta(days=1)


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
    fill: bool = True,
) -> pd.DataFrame:
    """Select, coerce, and clean numeric columns; optionally parse dates.

    With a date column, rows are sorted chronologically and only the first
    row for each date is kept, so a mistyped duplicate date cannot splice an
    observation into the wrong place in the series. A row dated in the future is left
    out: sorted last, one mistyped year became the session every page describes.

    Gaps are filled forwards only. A series that starts late keeps its leading
    NaNs: filling them backwards would hand the model values from years ahead.
    The target is never filled: a row without one is dropped, because yesterday's
    value repeated is an observation nobody made. ``fill=False`` leaves every gap.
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
        data = data[~future_dated(data[date_col])].dropna(subset=[date_col]).sort_values(date_col, kind="stable")
        data = data.drop_duplicates(subset=[date_col], keep="first")

    numeric_cols = [c for c in valid_cols if c != date_col]
    data[numeric_cols] = (
        data[numeric_cols].apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    if fill:
        others = [c for c in numeric_cols if c != target]
        data[others] = data[others].ffill()
    return data.dropna(subset=[target]).reset_index(drop=True)


def bridge_spikes(benchmark: np.ndarray, limit: float = SPIKE_LIMIT) -> tuple[np.ndarray, list[int]]:
    """A price that leaps away and straight back is a typing slip: the previous close stands in for it.

    Every return is measured on the benchmark, and every ratio is judged against it. One index
    close typed ten times too small moved the record's p-value from 0.025 to 0.015, and had PE
    rescaled to match it. The largest true reversal in NIFTY since 2006 is 6%.

    Returns:
        (benchmark, rows replaced).
    """
    price = np.asarray(benchmark, dtype=np.float64).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        move = np.diff(np.log(price))
    usual = move[np.isfinite(move)]
    if not usual.size:
        return price, []
    limit = max(limit, DEFINITION_BREAK_SIGMAS * 1.4826 * float(np.median(np.abs(usual - np.median(usual)))))
    out, back = move[:-1], move[1:]
    with np.errstate(invalid="ignore"):
        slip = (np.abs(out) > limit) & (np.abs(back) > limit) & (np.abs(out + back) < limit / 2)
    rows = [int(i) + 1 for i in np.flatnonzero(slip)]
    for i in rows:
        price[i] = price[i - 1]
    return price, rows


def splice_definition_breaks(
    target: np.ndarray, benchmark: np.ndarray | None, limit: float = DEFINITION_BREAK_LIMIT,
) -> tuple[np.ndarray, list[int]]:
    """Rescale history across one-day jumps the benchmark does not share.

    Works like a stock-split adjustment: rows before the break are multiplied by a
    constant, so the latest definition is the reference and past signals, which are
    scale-free, are unaffected. Applies only when the series is price-linked, as a PE
    or a PB is: it moves with the benchmark, and so closely that a jump of ``limit`` is
    at least DEFINITION_BREAK_SIGMAS of its usual daily distance from it. Correlation
    alone is not enough: market breadth moves with the index too, and its ordinary
    days were rescaled into nonsense.

    ``target`` may be a predictor, and may start late (leading NaN).

    Returns:
        (adjusted target, break rows).
    """
    y = np.asarray(target, dtype=np.float64)
    if benchmark is None or len(y) < MIN_DATA_POINTS or not (y[np.isfinite(y)] > 0).all():
        return y, []
    price = np.asarray(benchmark, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dy, dp = np.diff(np.log(y)), np.diff(np.log(price))
    ok = np.isfinite(dy) & np.isfinite(dp)
    gap = np.where(ok, dy - dp, 0.0)
    # Judged on the days without a jump: one mistyped value outweighed 20 years of the rest, and
    # with it in, nothing was ever rescaled.
    plain = ok & (np.abs(gap) <= limit)
    if plain.sum() < MIN_DATA_POINTS or min(dy[plain].std(), dp[plain].std()) < 1e-12:
        return y, []
    if np.corrcoef(dy[plain], dp[plain])[0, 1] < 0.5:
        return y, []

    usual = 1.4826 * np.median(np.abs(gap[ok] - np.median(gap[ok])))      # robust: the breaks do not widen it
    if usual * DEFINITION_BREAK_SIGMAS > limit:
        return y, []
    breaks = np.flatnonzero(np.abs(gap) > limit)
    adjusted = y.copy()
    for i in breaks:
        adjusted[: i + 1] *= np.exp(gap[i])
    return adjusted, [int(i) + 1 for i in breaks]
