"""
Aarambh — Main Streamlit entrypoint.
आरंभ (Aarambh) — "Beginning"

AARAMBH — one model says what the NIFTY 50 PE should be, five lookbacks say
how unusual the gap is, and the index's own history says whether that has ever
mattered. The interface and the terminal output are the Pragyam family's,
shared with every member.

Usage:
    streamlit run correl.py
"""

from __future__ import annotations

import datetime as dt
import html
import os
import re
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

import boot

for attempt in boot.attempts():
    with attempt:
        from aarambh.analysis import STALE_PREDICTOR_ROWS, Analysis, Config, InputError, build_analysis, prepare, run_engine
        from aarambh.data import clean_data, coerce_numeric_text, load_google_sheet
        from aarambh.engine import DEFAULT_BENCHMARK, DEFAULT_PREDICTORS
        from aarambh.jobs import JobRegistry, analysis_key
        from config import (
            COMPANY,
            DEFAULT_TIMEFRAME,
            PRODUCT_NAME,
            TAPE,
            TIMEFRAMES,
            VERSION,
            friendly,
        )
        from logger_config import capture_library_output, console
        from ui import format as fmt
        from ui.components import (
            render_control_hint,
            render_empty_state,
            render_nav_brand,
            render_notice_rail,
            render_ticker,
            render_top_bar,
        )
        from ui.market_days import last_closed_day, sessions_between
        from ui import usage
        from ui.tabs import tab_data, tab_engine, tab_lookbacks, tab_method, tab_model, tab_record
        from ui.tabs.tab_landing import render_landing_page
        from ui.theme import inject_css, one_stays, keep_columns, keep_view, kept_appearance, kept_columns, progress_bar
        from ui.verdict import closing_time, record_word

PAGE_ICON = (  # Tattva's exact tab icon (its cobalt ring-and-line mark), the same bytes as every member's, so the
               # family's tabs match
    "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9Ij"
    "AgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOC"
    "Igc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIz"
    "NENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bm"
    "QiLz48L3N2Zz4="
)
IST = timezone(timedelta(hours=5, minutes=30))


# ══════════════════════════════════════════════════════════════════════════════
# DATA ACCESS — failures raise inside the cached function, so they are never cached
# ══════════════════════════════════════════════════════════════════════════════

CONFIGURED, SHEET_LINK, UPLOAD = "Configured sheet", "Google Sheets link", "Upload"


def configured_sheet_url() -> str:
    """Sheet URL from Streamlit secrets, else the environment. Never rendered into the page.

    Secrets are read only when a secrets file exists; otherwise Streamlit prints an error box.
    """
    if st.secrets.load_if_toml_exists():
        value = st.secrets.get("GOOGLE_SHEET_URL")
        if value:
            return str(value)
    return os.environ.get("GOOGLE_SHEET_URL", "")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=5)
def load_sheet(url: str) -> pd.DataFrame:
    df, error = load_google_sheet(url)
    if df is None:
        raise ValueError(error)
    return df


def source_problem(error: object, uploaded: bool = False) -> str:
    """Why the data could not be read, for the page. The error's own words are in the log."""
    if isinstance(error, InputError):
        return str(error)
    if uploaded:
        return "The file could not be read as a table. It has to be a CSV or an Excel file with column names in its first row."
    text = str(error)
    for ours in (part for part in text.split(" | ") if part.startswith(("This is not a link", "Google answered with a web"))):
        return ours
    if re.search(r"HTTP Error 40[13]", text):
        return "Google did not let the app read the sheet. Share it with anyone who has the link."
    if re.search(r"HTTP Error 4(04|10)", text):
        return "Google has no sheet at this link. Copy it again from the address bar."
    if re.search(r"urlopen|timed out|HTTP Error [45]|onnection|offline", text):
        return "Google Sheets could not be reached. Try again in a minute."
    if "empty response" in text or "No columns" in text:
        return "The sheet has no rows. Check that the link opens the right tab."
    return "The sheet could not be read as a table. Its first row has to hold the column names."


def read_upload(file) -> pd.DataFrame:
    reader = pd.read_csv if file.name.lower().endswith(".csv") else pd.read_excel
    return coerce_numeric_text(reader(file))


@st.cache_resource(show_spinner=False)
def get_job_registry() -> JobRegistry:
    return JobRegistry()


# ══════════════════════════════════════════════════════════════════════════════
# THE RUN
# ══════════════════════════════════════════════════════════════════════════════

#: Analyses already built this session, keyed by data and configuration (bounded LRU).
_RESULTS_MAX = 4

#: The engine's stages as the progress card and the run log show them: the step, and its detail.
#: Phases come from the percentage (RUN_PHASES in ui/theme.py): 1 Data Sheet · 2 Fair Value Model ·
#: 3 Signals & Record · 4 Diagnostics.
_STAGES = {
    "Queued": "waiting for a free worker",
    "Walking Forward": "each value from models trained only on earlier sessions",
    "Scoring the Signals": "lookbacks · conviction · forward returns",
    "Running Diagnostics": "half-life · stationarity · Hurst",
    "Analysis Complete": "the read, its record and the model",
}


def progress_point(fraction: float, text: str) -> tuple[int, str, str]:
    """An engine report as the progress card shows it: percentage, step, detail."""
    step, _, detail = text.partition(" · ")
    if fraction <= 0.95:
        pct = 10 + int(74 * fraction / 0.95)
    else:
        pct = {0.96: 88, 0.98: 95}.get(round(fraction, 2), 100)
    return pct, step, detail or _STAGES.get(step, "")


def _engine_job(prepared):
    """The background job: the engine run, written to the terminal as one family-console run."""
    c = prepared.config

    def job(report):
        started, step = time.time(), [""]

        def _report(fraction: float, text: str) -> None:
            name = text.partition(" · ")[0]
            if name != step[0] and name in _STAGES and fraction < 1.0:
                step[0] = name
                console.begin_step(name, _STAGES[name])
            report(fraction, text)

        console.header(f"{PRODUCT_NAME.upper()} · Fair Value Analysis", VERSION)
        console.main_header("Request", {
            "Target": friendly(c.target), "Benchmark": friendly(c.benchmark) if c.benchmark else "none",
            "Predictors": f"{len(c.features)}", "History": f"{len(prepared.y):,} rows"})
        try:
            engine = run_engine(prepared, _report)
        except Exception as exc:
            console.end_step(f"{type(exc).__name__}: {exc}", "fail")
            console.end_run("FAILED")
            raise
        console.end_step()
        s = engine.get_current_signal()
        console.summary("Result", {
            "Signal": f"{s['signal']} · conviction {s['conviction_score']:+.0f}",
            "Fair value": f"{s['fair_value']:,.2f} against {s['actual']:,.2f}",
            "Typical miss": f"{engine.get_model_stats()['mae_oos']:.2f}",
            "Half-life": f"{closing_time(s['ou_half_life'])} sessions",
            "Engine time": f"{time.time() - started:.1f}s"})
        console.end_run()
        return engine

    return job


def _run(df: pd.DataFrame, config: Config, slot) -> Analysis:
    """The analysis for ``config``, from this session's store when it has one. Otherwise the engine
    runs in a background job that every session asking for the same thing shares, so a click, a
    refresh or a second visitor attaches to the run in progress instead of starting another."""
    key = (boot.updates(), st.session_state["data_id"], config)
    cache = st.session_state.setdefault("results_cache", {})
    if key in cache:
        cache[key] = cache.pop(key)
        return cache[key]

    since = time.perf_counter()
    prepared = prepare(df, config)
    job = get_job_registry().submit(
        analysis_key(list(config.features), prepared.X, prepared.y, prepared.benchmark), _engine_job(prepared))
    while not job.future.done():
        progress_bar(slot, *progress_point(*job.progress))
        time.sleep(0.2)
    slot.empty()
    cache[key] = build_analysis(prepared, job.future.result())
    usage.event("run", "ok", since=since, target=friendly(config.target), predictors=len(config.features), rows=len(prepared.y))
    while len(cache) > _RESULTS_MAX:
        cache.pop(next(iter(cache)))
    return cache[key]


def window_view(a: Analysis, tf: str) -> pd.DataFrame:
    """The daily frame cut to the page's chart window."""
    ts = a.ts
    if tf == "MAX":
        return ts
    if a.dated:
        start = pd.Timestamp(a.asof.year, 1, 1) if tf == "YTD" else a.asof - dt.timedelta(days=TIMEFRAMES.get(tf) or 365)
        view = ts.loc[start:]
    else:
        view = ts.tail(round((TIMEFRAMES.get(tf) or 365) * 252 / 365))
    return view if len(view) >= 2 else ts.tail(30)


def tape_frame(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """The tape: the series worth watching daily, from the sheet the run was made on. Each shows its own last
    two values: with a blank last cell filled in, a series not published yet read as "0.00%", unchanged. One the
    sheet stopped keeping is left off, since its last move is not news."""
    columns = [c for c in TAPE if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not columns:
        return pd.DataFrame()
    data = clean_data(df, columns[0], columns[1:], config.date, fill=False)
    last_two = {TAPE[c]: data[c].dropna().tail(2).tolist() for c in columns
                if data[c].tail(STALE_PREDICTOR_ROWS + 1).notna().any()}
    return pd.DataFrame({name: values for name, values in last_two.items() if len(values) == 2})


def notices_for(a: Analysis, closed: dt.date) -> list[dict]:
    """The caveats on this run; ``closed`` is the last day whose session is over. Bodies are HTML, so names from the
    sheet are escaped."""
    p, out = a.prepared, []
    target = html.escape(friendly(a.config.target))
    if a.dated:
        behind = sessions_between(a.asof, closed)
        if behind > fmt.STALE_AFTER:                          # the badge's own count: the two once disagreed
            out.append({"kind": "warning", "title": "Older data",
                        "body": f"The sheet's last row is {fmt.when(a.asof)}, and {behind} sessions have closed since. Every "
                                f"reading describes that date."})
    if not a.config.benchmark:
        out.append({"kind": "warning", "title": "No benchmark",
                    "body": f"The record measures moves in {target}, not returns: a PE falls when earnings rise, even if the price "
                            f"stands still. Pick a benchmark in the rail."})
    typos = {c: [i for i in rows if i + 1 in rows] for c, rows in p.breaks.items()}
    typos = {c: rows for c, rows in typos.items() if rows}
    breaks = {c: [i for i in rows if i not in typos.get(c, []) and i - 1 not in typos.get(c, [])] for c, rows in p.breaks.items()}
    breaks = {c: rows for c, rows in breaks.items() if rows}

    def places(found: dict) -> str:
        return " and ".join(
            f"{html.escape(friendly(c))} on " + ", ".join(fmt.when(p.dates.iloc[i]) if a.dated else f"row {i}" for i in rows)
            for c, rows in found.items())

    if p.spikes:
        out.append({"kind": "warning", "title": "A benchmark value out of line",
                    "body": f"{places({a.config.benchmark: p.spikes})} leapt away and back the next session, as a typo does. "
                            f"The close before it is used in its place. Check the sheet."})
    if typos:
        out.append({"kind": "warning", "title": "A value out of line",
                    "body": f"{places(typos)} jumped away from the benchmark and back the next session, as a typo does. It "
                            f"is scaled to fit its neighbours. Check the sheet."})
    if breaks:
        jumps = places(breaks)
        latest = any(len(p.y) - 1 in rows for rows in breaks.values())
        out.append({"kind": "warning" if latest else "info", "title": "Rescaled history",
                    "body": f"A jump the benchmark did not share points to a change in how a ratio is calculated: {jumps}. "
                            f"Earlier values are rescaled to the current basis."
                            + (" The last one is on the latest row: make sure it is not a typo." if latest else "")})
    if p.stale:
        late = ", ".join(f"{html.escape(friendly(c))} ({k} sessions)" for c, k in p.stale.items())
        out.append({"kind": "warning", "title": "Predictors not updated",
                    "body": f"The sheet has no recent value for {late}. Fair value uses the last one it has."})
    if p.future:
        shown = html.escape(", ".join(p.future[:5])) + (" …" if len(p.future) > 5 else "")
        out.append({"kind": "warning", "title": "A date in the future",
                    "body": f"Rows dated after today are left out: {shown}. Check the sheet for a typo."})
    if p.duplicate_rows:
        shown = html.escape(", ".join(p.duplicates[:5])) + (" …" if len(p.duplicates) > 5 else "")
        out.append({"kind": "info", "title": f"{p.duplicate_rows} repeated date{'s' * (p.duplicate_rows != 1)}",
                    "body": f"Only the first row for each date is used: {shown}. Check the sheet for a typo."})
    return out


# ══════════════════════════════════════════════════════════════════════════════
# APPEARANCE & FOOTER
# ══════════════════════════════════════════════════════════════════════════════

#: Slate leads, and the order IS the default (first in the tuple is first run).
APPEARANCES = ("Slate", "Paper")
_THEME_CHOICE = "appearance_choice"


def theme_choice() -> str:
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else kept_appearance(APPEARANCES)


def _choose_appearance() -> None:
    """Runs before the page does, so the press draws it once. Stored after the control was read, it was drawn twice."""
    st.session_state[_THEME_CHOICE] = st.session_state["theme_mode"]


def _render_appearance_control() -> None:
    """The theme switch — last in the rail: the least consequential control gets the least valuable spot."""
    with st.container(key="appearance"):
        st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
        mode = st.segmented_control(
            "Appearance", list(APPEARANCES), key="theme_mode", on_change=one_stays("theme_mode", theme_choice(), _choose_appearance),
            label_visibility="collapsed", help="Slate — dark, for working. Paper — light, for reading and print.",
        )
        if mode is not None and mode != theme_choice():
            st.session_state[_THEME_CHOICE] = mode
            st.rerun()


def _render_footer() -> None:
    now = datetime.now(IST)
    st.markdown(
        f'<div class="app-footer"><div class="content">'
        f'© {now.year} <strong>{PRODUCT_NAME}</strong>&nbsp;&nbsp;·&nbsp; {COMPANY}'
        f'&nbsp;&nbsp;·&nbsp; {VERSION}&nbsp;&nbsp;·&nbsp; {now.strftime("%Y-%m-%d %H:%M:%S IST")}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGES
# ══════════════════════════════════════════════════════════════════════════════

#: Every page: (group, title, icon, url path). The paths are fixed here, not inferred from
#: the functions, because the same addresses are registered before a run as well as after.
PAGES = (
    ("Engine", "Fair Value", ":material/monitoring:", "engine"),
    ("Engine", "Record", ":material/history:", "record"),
    ("Engine", "Lookbacks", ":material/grid_view:", "lookbacks"),
    ("Engine", "Model", ":material/hub:", "model"),
    ("System", "Data", ":material/table_chart:", "data"),
    ("System", "Method", ":material/tune:", "method"),
)


def _hidden_pages(render, failed: str = "") -> None:
    """Register every page, hidden, each drawing ``render`` (the landing page, or a failed run).

    Before a run there is nothing for the pages to show, and the app used to return before
    registering them at all. A session that starts on a page's address, or restarts under an
    open one (Streamlit Cloud reboots the app on every push to main, and wakes a sleeping one
    the same way), then held links to pages it had never registered: the landing page showed,
    and every link in the rail did nothing until the next run. Registered and hidden, every
    address resolves, the stale links go, and the page the reader was on comes back after Run.
    """
    def page() -> None:
        with usage.drawing("Start", failed=failed):
            render()
            _render_footer()

    st.navigation([st.Page(page, title=title, icon=icon, url_path=path, default=(i == 0))
                   for i, (_, title, icon, path) in enumerate(PAGES)], position="hidden").run()


# ══════════════════════════════════════════════════════════════════════════════
# THE RAIL
# ══════════════════════════════════════════════════════════════════════════════

#: Everything a run leaves in the session. Start over clears all of it.
_RUN_KEYS = ("data", "data_id", "data_label", "data_url", "run_params", "results_cache", "pending_notice")


def default_config(df: pd.DataFrame) -> Config:
    """What the first run is made on. Raises ``InputError`` when the sheet cannot carry one."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric) < 2:
        raise InputError("The data needs at least two numeric columns: a target and one predictor.")
    target = "NIFTY50_PE" if "NIFTY50_PE" in numeric else numeric[0]
    benchmark = DEFAULT_BENCHMARK if DEFAULT_BENCHMARK in numeric and target != DEFAULT_BENCHMARK else None
    available = [c for c in numeric if c not in (target, benchmark)]
    return Config(
        target=target, benchmark=benchmark,
        date=next((c for c in df.columns if "date" in str(c).lower()), None),
        features=tuple([c for c in DEFAULT_PREDICTORS if c in available] or available[:3]),
    )


def kept_config(df: pd.DataFrame) -> Config | None:
    """The model this browser last ran, when this sheet still has every column of it as numbers."""
    kept = kept_columns("aarambh_model", df.columns)
    if not kept or len(kept) < 4 or None in (kept[0], *kept[3:]):
        return None
    target, date, benchmark, *features = kept
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    used = [target, *features, *([benchmark] if benchmark is not None else [])]
    return Config(target, date, benchmark, tuple(features)) if set(used) <= numeric and len(set(used)) == len(used) else None


def _store(df: pd.DataFrame, label: str, url: str = "") -> None:
    st.session_state.update(data=df, data_label=f"{label} · {len(df):,} rows", data_url=url,
                            data_id=st.session_state.get("data_id", 0) + 1)


def _start_over() -> None:
    """Runs before the rerun, so nothing from the old analysis is drawn again."""
    usage.event("session", "reset", by="Start over")
    for key in _RUN_KEYS:
        st.session_state.pop(key, None)
    keep_columns("aarambh_model", [])


def _fetch(url: str, slot) -> pd.DataFrame:
    progress_bar(slot, 4, "Fetching the Sheet", "Google Sheets · CSV export")
    return load_sheet(url)


def _rail_cold(slot) -> str | None:
    """Source, then Run. Data enters the session only here, so choosing a file or editing the link
    never starts an analysis by itself. Returns the reason when the data could not be read."""
    st.markdown('<div class="sidebar-title">Source</div>', unsafe_allow_html=True)
    configured = configured_sheet_url()
    options = ([CONFIGURED] if configured else []) + [SHEET_LINK, UPLOAD]
    source = st.selectbox(
        "Data source", options, key="data_source",
        help="Where the daily series come from: a Google Sheet, or a file from this device. Nothing is read until Run analysis.")
    url, upload = "", None
    if source == CONFIGURED:
        url = configured
        render_control_hint("This app's own Google Sheet")
    elif source == SHEET_LINK:
        url = st.text_input("Sheet link", placeholder="Paste a Google Sheets link", key="sheet_link",
                            help="The address of the sheet, opened on the tab that holds the data. It needs column names in the "
                                 "first row and one row for each session.").strip()
        render_control_hint("Anyone with the link must be able to view it")
    else:
        upload = st.file_uploader("Data file", type=["csv", "xlsx"], key="data_file",
                                  help="Column names in the first row, one row for each session, and at least two columns of numbers.")
        render_control_hint("CSV or Excel · one row per session")

    st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
    if not st.button("Run analysis", type="primary", width="stretch"):
        return None
    if not (url or upload):
        return "Paste a Google Sheets link first." if source == SHEET_LINK else "Choose a file first."
    since = time.perf_counter()
    try:
        if upload:
            progress_bar(slot, 4, "Reading the File", upload.name)
            df, label = read_upload(upload), "File"
        else:
            df, label = _fetch(url, slot), "Google Sheet"
        config = kept_config(df) or default_config(df)
    except Exception as exc:                                  # noqa: BLE001 — any malformed source ends up here
        slot.empty()
        usage.event("source", "failed", "uploaded file" if upload else "sheet", since=since, why=str(exc))
        return source_problem(exc, uploaded=bool(upload))
    usage.event("source", "ok", "uploaded file" if upload else "sheet", since=since, rows=len(df))
    _store(df, label, url)
    st.session_state["run_params"] = config
    st.rerun()


def _rail_loaded(df: pd.DataFrame, active: Config, slot) -> None:
    """Model, then Session. The controls only stage changes: nothing is recomputed until Run."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    none = "None"

    st.markdown('<div class="sidebar-title">Model</div>', unsafe_allow_html=True)
    target = st.selectbox("Target", numeric, index=numeric.index(active.target), format_func=friendly,
                          help="The series whose fair value is estimated, such as a PE or a PB.")
    prices = [none] + [c for c in numeric if c != target]
    benchmark = st.selectbox(
        "Benchmark", prices, index=prices.index(active.benchmark) if active.benchmark in prices else 0,
        format_func=friendly,
        help="The price that signals are scored against. Without one the record can only measure moves in the "
             "target, which are not returns.")
    dates = [none] + list(df.columns)
    date = st.selectbox("Date column", dates, index=dates.index(active.date) if active.date in dates else 0,
                        help="The column that dates each row. With None the rows are read in the sheet's order.")
    available = [c for c in numeric if c not in (target, benchmark)]
    # A zero-width space after a slash lets "Advance/decline" wrap there in a narrow chip, not mid-word.
    features = st.multiselect("Predictors", available, default=[c for c in active.features if c in available],
                              format_func=lambda c: friendly(c).replace("/", "/\u200b"),
                              help="The series fair value is worked out from, on the same day. A column that only restates the "
                                   "target stops the run.")
    wanted = Config(target=target, benchmark=None if benchmark == none else benchmark,
                    date=None if date == none else date, features=tuple(features))
    changed = [n for n in ("target", "benchmark", "date") if getattr(wanted, n) != getattr(active, n)]
    if set(wanted.features) != set(active.features):
        changed.append("predictors")
    else:
        wanted = Config(wanted.target, wanted.date, wanted.benchmark, active.features)      # the order is not a change
    render_control_hint("Select at least one predictor" if not features
                        else f"Not applied yet: {', '.join(changed)}" if changed
                        else f"{len(features)} predictor{'s' * (len(features) != 1)} · {st.session_state['data_label']}")

    st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
    if st.button(f"Run → {friendly(target)}" if changed else "Re-run analysis", type="primary", width="stretch",
                 disabled=not features):
        st.session_state["run_params"] = wanted
        st.rerun()
    url = st.session_state.get("data_url")
    if url and st.button("Refresh data", width="stretch", help="Fetch the sheet again now. Otherwise a copy up to an hour old is used."):
        load_sheet.clear()
        since = time.perf_counter()
        try:
            _store(_fetch(url, slot), "Google Sheet", url)
            usage.event("source", "live", "sheet", since=since, rows=len(st.session_state["data"]), by="refresh")
        except Exception as exc:                              # noqa: BLE001 — keep the last good sheet
            slot.empty()
            usage.event("source", "failed", "sheet", since=since, why=str(exc), instead="the sheet already here")
            st.session_state["pending_notice"] = {
                "kind": "warning", "title": "Refresh failed",
                "body": f"{html.escape(source_problem(exc))} The pages show the data fetched before."}
        st.rerun()
    st.button("Start over", width="stretch", on_click=_start_over, help="Clear this session's data and results.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    st.set_page_config(page_title="AARAMBH | Fair Value", page_icon=PAGE_ICON,
                       layout="wide", initial_sidebar_state="expanded")
    # Resolve the appearance BEFORE anything is styled, so chrome and charts agree on one value.
    st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
    inject_css(theme=st.session_state["theme"])
    _p = st.session_state.get("run_params")
    keep_columns("aarambh_model", (_p.target, _p.date, _p.benchmark, *_p.features) if _p else None)
    keep_view("aarambh_window", "tf_selected", [t for t in TIMEFRAMES if t != "1W"], DEFAULT_TIMEFRAME)
    # The family console: third-party output routed into the run, and the masthead once per process.
    capture_library_output()
    console.banner(PRODUCT_NAME.upper(), VERSION, "Fair Value · Gap · Conviction · Track Record",
                   {"Maintainer": COMPANY, "Engine": "walk-forward ensemble · five lookbacks · placebo record"})
    usage.begin()
    usage.view(window=st.session_state.get("tf_selected"), theme=theme_choice())
    progress_slot = st.empty()

    # ─── The control rail ──────────────────────────────────────────────────
    # Global controls only; the chart window lives in each page's chart panel.
    # Order: Source (before a run) or Model (after one) → Session → Appearance.
    df, params, problem = st.session_state.get("data"), st.session_state.get("run_params"), None
    loaded = df is not None and params is not None
    if loaded and not {c for c in (params.target, params.date, params.benchmark, *params.features) if c} <= set(df.columns):
        params = st.session_state["run_params"] = default_config(df)       # a refreshed sheet lost a column
    with st.sidebar:
        render_nav_brand()
        if loaded:
            _rail_loaded(df, params, progress_slot)
        else:
            problem = _rail_cold(progress_slot)
        _render_appearance_control()

    if problem:
        _hidden_pages(lambda: render_empty_state(
            "The data could not be read", problem, eyebrow="Run failed",
            action_label="Check the source in the rail, then Run analysis again"), failed="the data could not be read")
        return
    if not loaded:
        _hidden_pages(render_landing_page)
        return

    try:
        a = _run(df, params, progress_slot)
    except InputError as exc:
        reason = str(exc)
        usage.event("run", "refused", once=True, target=friendly(params.target), why=reason)
        _hidden_pages(lambda: render_empty_state(
            "These inputs cannot be analysed", reason, eyebrow="Nothing to read",
            action_label="Change the model in the rail, then Run"), failed="these inputs cannot be analysed")
        return
    except Exception as exc:                                  # noqa: BLE001 — a boundary, not a crash
        progress_slot.empty()
        reason = "The model stopped on an error, which is in the app's log."
        usage.event("run", "failed", target=friendly(params.target), why=f"{type(exc).__name__}: {exc}")
        _hidden_pages(lambda: render_empty_state(
            "The analysis could not run", reason, eyebrow="Run failed",
            action_label="Check the model in the rail, then Re-run analysis"), failed="the analysis failed")
        return

    name = friendly(params.target)
    st.session_state["active_instrument"] = name
    if st.session_state.get("tf_selected") not in [t for t in TIMEFRAMES if t != "1W"]:
        st.session_state["tf_selected"] = DEFAULT_TIMEFRAME
    tf = st.session_state["tf_selected"]
    view = window_view(a, tf)
    pending = st.session_state.pop("pending_notice", None)
    notices = ([pending] if pending else []) + notices_for(a, last_closed_day())
    tape = tape_frame(df, params)

    last_two = a.ts["Actual"].tail(2).to_numpy()
    change = float((last_two[1] / last_two[0] - 1) * 100) if last_two[0] else None
    status_label, status_tone = fmt.age_label(sessions_between(a.asof, last_closed_day())) if a.dated else ("UNDATED", "warn")

    def _shell(*, windowed: bool = False) -> None:
        """Tape (the world) → command bar (this read) → notice rail (its caveats). Identical on every page."""
        render_ticker(tape, instruments=tuple(tape.columns))
        meta = [("Fair value", f"{a.signal['fair_value']:,.2f}"),
                ("Conviction", fmt.signed(a.signal["conviction_score"], 0)),
                ("Record", record_word(a)),
                ("As of", fmt.when(a.asof) if a.dated else f"row {a.asof + 1:,}")]
        if windowed:
            meta.insert(-1, ("Window", tf))
        render_top_bar(
            target=f"{name} · {a.signal['signal'].title()}", price=float(last_two[-1]), change_pct=change,
            status_label=status_label,
            status_tone={"pos": "success", "warn": "warning", "neg": "danger"}.get(status_tone, status_tone),
            meta_items=meta, band={"Fair value": ""},
        )
        render_notice_rail(notices)

    def _safe(title: str, fn) -> None:
        try:
            fn()
        except Exception as exc:                              # noqa: BLE001 — one page, not the app
            usage.broken(title, exc)
            render_empty_state(f"{title} could not be drawn", "An error stopped this page. It is in the app's log.", eyebrow="Page error",
                               action_label="Try Refresh data, or another target")

    def _page(title: str, render, windowed: bool = False):
        def page() -> None:
            with usage.drawing(title, target=name):
                _shell(windowed=windowed)
                _safe(title, render)
                _render_footer()
        return page

    # Fair Value leads: it is the instrument, and every reading in the app is taken off it.
    render_page = {
        "Fair Value": _page("Fair Value", lambda: tab_engine.render(a, view, tf), windowed=True),
        "Record": _page("Record", lambda: tab_record.render(a)),
        "Lookbacks": _page("Lookbacks", lambda: tab_lookbacks.render(a, view, tf), windowed=True),
        "Model": _page("Model", lambda: tab_model.render(a)),
        "Data": _page("Data", lambda: tab_data.render(a, view, tf, st.session_state["data_label"]), windowed=True),
        "Method": _page("Method", lambda: tab_method.render(a)),
    }
    pages: dict[str, list] = {}
    for i, (group, title, icon, path) in enumerate(PAGES):
        pages.setdefault(group, []).append(
            st.Page(render_page[title], title=title, icon=icon, url_path=path, default=(i == 0)))
    st.navigation(pages, position="sidebar").run()


if __name__ == "__main__":
    main()
