"""Aarambh — product identity and the UI's shared settings.

The single source the UI layer (ui/theme.py, ui/components.py) reads its name,
version and chart windows from, the same contract as the rest of the
@thebullishvalue family.
"""

from aarambh import __version__

VERSION = f"v{__version__}"
PRODUCT_NAME = "Aarambh"
COMPANY = "@thebullishvalue"

#: The product mark, split where the accent starts (see render_nav_brand).
MARK_HEAD, MARK_TAIL = "AARAM", "BH"
SANSKRIT = "आरंभ"               # ārambha — beginning
TAGLINE = "आरंभ · Fair Value"

#: Chart windows offered in each page's primary chart panel (calendar days).
#: The engine always computes on the full history; these only frame the plots.
TIMEFRAMES: dict[str, int | None] = {
    "1W": 7,
    "1M": 30,
    "3M": 90,
    "6M": 180,
    "YTD": None,
    "1Y": 365,
    "2Y": 730,
    "5Y": 1825,
    "MAX": None,
}
DEFAULT_TIMEFRAME = "6M"

#: Days old before a notice says the reading may be out of date.
STALE_DATA_DAYS = 4

#: Sheet columns as the pages name them. Anything not listed keeps its own name.
FRIENDLY_NAMES = {
    "NIFTY": "NIFTY 50", "NIFTY50_PE": "NIFTY 50 PE", "NIFTY50_PB": "NIFTY 50 PB",
    "NIFTY50_DY": "NIFTY 50 dividend yield", "NIFTY50_EY": "NIFTY 50 earnings yield",
    "AD_RATIO": "Advance/decline ratio", "REL_AD_RATIO": "Relative advance/decline",
    "REL_BREADTH": "Relative breadth", "COUNT": "Breadth count",
    "IN02Y": "India 2-year yield", "IN10Y": "India 10-year yield", "IN30Y": "India 30-year yield",
    "INIRYY": "India inflation", "REPO": "RBI repo rate", "US02Y": "US 2-year yield",
    "US10Y": "US 10-year yield", "US30Y": "US 30-year yield",
}

#: The tape: sheet columns worth watching daily, and their symbols. Columns a sheet lacks are skipped.
TAPE = {
    "NIFTY": "NIFTY 50", "NIFTY50_PE": "PE", "NIFTY50_PB": "PB", "NIFTY50_DY": "DIV YIELD", "INDIAVIX": "INDIA VIX",
    "USDINR": "USD/INR", "IN02Y": "IN 2Y", "IN10Y": "IN 10Y", "IN30Y": "IN 30Y", "US02Y": "US 2Y",
    "US10Y": "US 10Y", "US30Y": "US 30Y",
}


def friendly(column: str) -> str:
    return FRIENDLY_NAMES.get(column, column)
