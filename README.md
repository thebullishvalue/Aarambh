<div align="center">

# AARAMBH

**आरंभ** · *beginning*

Fair Value · Gap · Conviction · Track Record

[![Version](https://img.shields.io/badge/version-4.10.1-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE.md) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> One model says what the NIFTY 50 PE should be, five lookbacks say how unusual the gap is, and the
> index's own history says whether that has ever mattered.

## Overview

Aarambh asks whether the market's valuation is out of line with what its drivers imply, and answers three questions, in this order:

1. **Where should the ratio be?** A fair value estimated from yields, market breadth and related ratios on the same day.
2. **How unusual is the gap?** Today's gap against its own recent past, over five lookbacks.
3. **What has that been worth?** What the index did after every past signal, against any other session and against chance.

It is a gauge of relative cheapness. It is **not a proven trading signal**: see [What the evidence says](#what-the-evidence-says) before acting on a BUY or SELL.

## What the evidence says

Measured on the source sheet, 5,074 trading days from 8 Jun 2006 to 28 Dec 2026, with default settings. *Excess* is the average NIFTY return after a signal minus the average over all days, signed so positive means the signal was right. Entry is at the next day's close. No trading costs.

| Horizon | Signal | Excess | p | Adjusted p | Episodes |
|---|---|---|---|---|---|
| 5 days | BUY | +0.30% | 0.132 | 0.53 | 34 |
| 5 days | SELL | −0.21% | 0.291 | 0.87 | 37 |
| 10 days | BUY | +0.78% | 0.036 | 0.18 | 33 |
| 10 days | SELL | −0.39% | 0.294 | 0.87 | 37 |
| 20 days | BUY | +1.61% | 0.022 | 0.13 | 29 |
| 20 days | SELL | −0.11% | 0.850 | 0.87 | 31 |

**1. No signal has a statistically reliable edge.** BUY leans the right way at every horizon and, at 20 days, in all four five-year sub-periods, but only the last of those (2022 to 2026, p = 0.03, eight episodes) stands out alone, and 20-day BUY stops being significant once you allow for having run six tests. SELL shows nothing.

**2. The model does not beat a rule with no model.** Scoring PE against its own 60-day-half-life average, through the same pipeline, gives a 20-day BUY excess of +1.39%. The difference from the full model is +0.23 points (p = 0.71). The app shows this *simple rule* beside the model, on the Record page, so the comparison stays visible.

**3. Fair value is not a forecast.** The out-of-sample R² of 0.96 is measured against a flat average, which any slow-moving series beats. Yesterday's PE is a far closer guide (R² vs random walk = −10.2).

**4. A gap closes, but not always by PE moving.** Over 20 sessions fair value has covered about 46% of a gap by moving to meet PE, and PE about 5% by moving to fair value. The average hides how much that moves: over four equal parts of the history PE's share was 28%, 11%, −16% and 43%, and it led only in the first, 2006 to 2011. So "cheap" does not say which of the two will move. The Model page shows this for whatever is being analysed.

**5. PB and DY are a choice, not a finding.** They share the index price with PE, so with them in, the gap mostly compares earnings with book value and dividends. Without them it compares PE with yields and breadth. 20-day BUY excess is +1.61% with and +0.82% without; the difference is not significant (p = 0.23). They stay in the defaults because the source sheet selects them.

Thresholds, lookbacks and predictors were chosen with this history in view, so even these figures lean optimistic. Tuning settings to improve the table would make it worse, not better.

## What It Does

**Pages.** Each follows the house reading order: TRUST → ANCHOR → STATE → DETAIL → EVENTS.

| Group | Page | Contents |
|---|---|---|
| Engine | **Fair Value** (leads) | The Read (signal, record, five evidence rows) · Fair Value & The Gap (actual against fair value, the gap, conviction) · Window Statistics · The Reading · Signal Log |
| Engine | Record | Signal Record cards · Signals Against Chance · By Horizon · Signal Episodes |
| Engine | Lookbacks | Lookback Agreement · weekly heatmap · Lookback Readings |
| Engine | Model | Model Quality · What Drives Fair Value · Gap Behaviour · Gap Projection |
| System | Data | Coverage · Daily Fair Value with CSV export |
| System | Method | Data · Fair Value · The Signal · The Record — rendered from the engine's own constants |

Every page opens on the same shell: a ticker tape from the sheet, a command bar with the signal, fair value, conviction, record and as-of date, and a notice rail for caveats. Green is cheap, the BUY side; red is expensive, the SELL side. In Signals Against Chance, a dot inside its grey bar is not evidence.

## Quick Start

```bash
pip install -r requirements.txt
export GOOGLE_SHEET_URL="https://docs.google.com/spreadsheets/d/<id>/edit"   # optional
streamlit run correl.py
```

The sheet URL can also go in `.streamlit/secrets.toml` (or Streamlit Cloud secrets) as `GOOGLE_SHEET_URL = "..."`, which takes priority; the app never displays it. You can also paste a link or upload a file in the rail. The sheet must be viewable by anyone with the link. Python 3.10+.

- **Run analysis** loads the data and starts one run, about half a minute on the source sheet. It continues in the background if you click something or refresh, and finished results are shared between sessions until the server restarts.
- **Changing the target, benchmark, date column or predictors does nothing until you press Run →.**
- **Refresh data** fetches the sheet again and re-runs only if it changed. If the fetch fails, the last good data stays on screen.
- **Start over** clears the session.
- A predictor that restates the target (correlation of 0.99 or more with it or its reciprocal, such as an earnings yield against a PE) **stops the analysis**.

### Data

Any table with numeric columns works. The default layout:

| Column | Role |
|---|---|
| `DATE` | Date. One format is chosen for the whole column; DD/MM/YYYY wins if ambiguous. If a date repeats, the first row is kept; a row dated in the future is left out. |
| `NIFTY50_PE` | Target. A row without one is left out. |
| `NIFTY` | Benchmark, for measuring returns. A close that leaps over 20% and straight back is taken for a typo and bridged. |
| `AD_RATIO`, `REL_AD_RATIO`, `REL_BREADTH`, `COUNT` | Predictors: market breadth |
| `IN02Y`, `IN10Y`, `IN30Y`, `INIRYY`, `REPO` | Predictors: Indian rates and inflation |
| `US02Y`, `US10Y`, `US30Y` | Predictors: US rates |
| `NIFTY50_DY`, `NIFTY50_PB` | Predictors: valuation ratios |

Without a benchmark, the record falls back to changes in the target, and the app warns that these are not returns.

### Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

`test_core.py` covers the maths, including that new data never changes past signals; `test_app.py` drives the app and counts engine runs; `test_ui.py` renders every page in every state. Use the pinned versions: the interface styles Streamlit's own markup, and statsmodels 0.14.4 does not import with recent SciPy releases.

## How It Works

```
Sheet / CSV / Excel
   → parse dates, turn "4.86%" into numbers, fill gaps forwards only
   → rescale across changes in how the ratio is calculated
   → fair value: four models, refit every 5 rows on the last ≤ 500 rows
   → gap = actual − fair value
   → z-score of the gap against 5, 10, 20, 50 and 100-day levels
   → raw conviction: how many lookbacks agree
   → smoothed conviction → BUY / HOLD / SELL
   → track record against forward index returns
```

**Fair value.** Ridge, Huber, ElasticNet and PCA + weighted least squares, trained on a rolling window with weights halving every 252 rows. Models are averaged by inverse error, scored only on their own past out-of-sample predictions (last 60 rows, 5% minimum weight). It uses same-day predictor values, so it says what PE *should be today*, not tomorrow.

**A predictor that starts late** joins once it covers half the training window. It is never filled backwards.

**Z-scores.** `z = (gap − median of the lookback) / (IQR of the last 250 days / 1.349)`. The common 250-day scale is what makes the five lookbacks comparable. Today is excluded from both.

**Raw conviction.** `Overbought% − Oversold% + 0.5 × (ExtremeOverbought% − ExtremeOversold%)`. The overbought and oversold shares already include extremes (|z| > 2), so extremes count 1.5× in total. Range ±150.

**Smoothed conviction.** `s = 0.92 × s_prev + 0.08 × raw`, then `100 × tanh(s / 100)`. Negative means cheap.

| Smoothed conviction | Signal | Strength |
|---|---|---|
| beyond ±60 | BUY (−) / SELL (+) | Strong |
| ±40 to ±60 | BUY / SELL | Moderate |
| ±20 to ±40 | BUY / SELL | Weak |
| within ±20 | HOLD | Neutral |

One function, `classify_conviction`, sets these for the signal, the regimes and the track record.

**"Breadth" has two meanings here.** `AD_RATIO`, `REL_BREADTH` and `COUNT` are market breadth, used as predictors. `OversoldBreadth` and `OverboughtBreadth` are the share of *lookbacks* that agree.

### Diagnostics

- **Gap half-life:** how quickly the gap closes, from an AR(1) fit with Kendall's bias correction. Shown for the past year and the full history.
- **What closes it:** the share of a gap that each side covers within 20 sessions, the target or fair value.
- **Projection:** the expected path of the gap with its 95% range.
- **ADF / KPSS:** whether the gap reverts to a stable level.
- **DFA Hurst:** below 0.5, moves in the gap tend to reverse; near 0.5, a random walk; above 0.5, they persist.

### How signals are tested

Signals come in runs lasting weeks, so 781 BUY days are only about 30 separate events. The app slides the whole signal history along the return history through every offset. Each offset is a placebo with the same number and clustering of signals but no information, and *p* is the share of placebos that did at least as well. *Adjusted p* applies Holm's correction across the six tests. On simulated data with no edge, the adjusted table raised a false alarm in 3.5% to 7% of histories, close to the intended 5%.

### Changes in how PE and PB are calculated

On 31 March 2021 NSE moved the index PE to consolidated earnings, and PE fell from 40.43 to 33.20 on a day the index fell 1%. Unadjusted, this gave weeks of false BUY signals. On 29 September 2023 PB fell from 4.43 to 3.46 on a day the index rose 1.7%; as a predictor it took fair value down by 3 points and gave weeks of false SELL signals.

When a price-linked ratio, the target or a predictor, moves over 10% more than the benchmark in a day, earlier values are rescaled, as for a stock split, and the app says so. The `Actual` column therefore shows rescaled values before that date. Price-linked means that the ratio follows the benchmark so closely, day by day, that such a jump is at least ten times its usual distance; market breadth does not qualify. A jump that reverses the next session is a typo, and the app says that instead.

Dividend yield is not covered. NSE's own figure went from 1.24 to 1.52 on 9 October 2026. A jump in dividends can be real, and nothing in the sheet tells the two apart, so the week of SELL that followed (14 to 21 October) stands in the record.

## Project Structure

```
correl.py           shell: rail, run, tape, command bar, notice rail, navigation, footer
config.py           product identity, chart windows, readable names, the tape
logger_config.py    the family console (shared byte for byte with every member)
aarambh/            the engine, no UI: engine (model, signals, statistics), data (sheet loading,
                    cleaning, definition changes), analysis (one run as the pages read it),
                    jobs (one shared background run per configuration)
ui/                 the family's UI layer (theme.css, theme.py, components.py, format.py),
                    verdict.py (the Read card's content), charts.py, tabs/ (one per page)
tests/              178 offline tests
```

## Known Limits

- **No demonstrated edge**, and no advantage over a one-line rule. If Aarambh is to be more than a gauge, this is what has to change, and it needs testing on data not used to design it.
- **One market, one history.** About 30 independent BUY episodes in 20 years can only reveal a large effect.
- **No trading costs** in the track record.
- **The latest reading is provisional until the day's yields are in.** Yesterday's stand in for them. Filling them in moves fair value by about 0.1 on average and by more than 0.4 on one day in twenty; it changed the signal on 5 of 692 days tested.
- **Lookbacks overlap.** The five lookbacks share data, so five agreeing is much less than five independent confirmations.
- **Definition breaks need a benchmark.** Without one selected, the 2021 PE change is not corrected.
- **Results are held in memory**, so a server restart recomputes them.

Every release is in the [Changelog](CHANGELOG.md).

## The Pragyam Family

Twelve Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| [**Arthagati**](https://github.com/thebullishvalue/Arthagati) | Valuation-anchored market sentiment, tested on data it never saw |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| **Aarambh** · *this repository* | Fair value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth |
| [**Pragyam**](https://github.com/thebullishvalue/Pragyam) | Portfolio curation that spreads risk rather than predicting returns |
| [**Sanket**](https://github.com/thebullishvalue/Sanket) | A momentum book to run, and two tested signals to read |
| [**Vaaydo**](https://github.com/thebullishvalue/Vaaydo) | An F&O trade screener on option positioning, with futures tickets |
| [**Anumaan**](https://github.com/thebullishvalue/Indicator) | A chart terminal: calibrated risk, stops and exposure, audited on the chart it is on |
| [**Nivesa**](https://github.com/thebullishvalue/Nivesa) | A bond portfolio ledger: cost, yield, duration and cashflows across accounts |
| [**Samhita**](https://github.com/thebullishvalue/Samhita) | A portfolio tracker: live prices, performance and risk against the benchmark |
| [**Swing**](https://github.com/thebullishvalue/Swing) | A portfolio tracker for the swing book, on the same engine as Samhita |

## License

Proprietary. © 2026 @thebullishvalue. All rights reserved. See [LICENSE](LICENSE.md).

## Disclaimer

Aarambh is a research and decision-support tool, not investment advice. Nothing it shows is
a recommendation to buy or sell any security, and past or measured results do not guarantee
future ones. Every decision made with it is your own.

## References

- Kendall, M. G. (1954). "Note on Bias in the Estimation of Autocorrelation". *Biometrika*.
- Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure". *Scandinavian Journal of Statistics*.
- Peng, C.-K. et al. (1994). "Mosaic organization of DNA nucleotides". *Physical Review E*.
- Welch, I. & Goyal, A. (2008). "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction". *Review of Financial Studies*.

---

<div align="center"><sub>© 2026 @thebullishvalue · Part of the Pragyam product family</sub></div>
