# AARAMBH (आरंभ) v3.6.0 — Fair Value Breadth

**A @thebullishvalue Product**

Aarambh asks one question: **is the market's valuation out of line with what its drivers imply?** It estimates a fair value for the NIFTY 50 PE from yields, market breadth and related ratios, measures how unusual the gap is across five lookbacks, and shows what the index did after similar readings.

It is a gauge of relative cheapness. It is **not a proven trading signal**: see [What the evidence says](#what-the-evidence-says) before acting on a BUY or SELL.

Its companion **Arthagati** covers how the market *feels*; Aarambh covers how the market is *valued*.

---

## What the evidence says

Measured on the source sheet, 5,073 trading days from 8 Jun 2006 to 24 Dec 2026, with default settings. *Excess* is the average NIFTY return after a signal minus the average over all days, signed so positive means the signal was right. Entry is at the next day's close. No trading costs.

| Horizon | Signal | Excess | p | Adjusted p | Episodes |
|---|---|---|---|---|---|
| 5 days | BUY | +0.26% | 0.190 | 0.76 | 33 |
| 5 days | SELL | −0.17% | 0.370 | 1.00 | 39 |
| 10 days | BUY | +0.65% | 0.083 | 0.41 | 33 |
| 10 days | SELL | −0.30% | 0.418 | 1.00 | 39 |
| 20 days | BUY | +1.41% | 0.048 | 0.29 | 29 |
| 20 days | SELL | −0.04% | 0.943 | 1.00 | 33 |

**1. No signal has a statistically reliable edge.** BUY leans the right way at every horizon and, at 20 days, in all four sub-periods tested, but no sub-period is significant alone, and 20-day BUY stops being significant once you allow for having run six tests. SELL shows nothing.

**2. The model does not beat a rule with no model.** Scoring PE against its own 60-day-half-life average, through the same pipeline, gives a 20-day BUY excess of +1.38%. The difference from the full model is +0.02 points (p = 0.97). The app shows this *simple rule* beside the model, under Track record, so the comparison stays visible.

**3. Fair value is not a forecast.** The out-of-sample R² of 0.96 is measured against a flat average, which any slow-moving series beats. Yesterday's PE is a far closer guide (R² vs random walk = −10.3).

**4. PB and DY are a choice, not a finding.** They share the index price with PE, so with them in, the gap mostly compares earnings with book value and dividends. Without them it compares PE with yields and breadth. 20-day BUY excess is +1.41% with and +0.79% without; the difference is not significant (p = 0.34). They stay in the defaults because the source sheet selects them.

Thresholds, lookbacks and predictors were chosen with this history in view, so even these figures lean optimistic. Tuning settings to improve the table would make it worse, not better.

---

## How it works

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
- **Projection:** the expected path of the gap with its 95% range.
- **ADF / KPSS:** whether the gap reverts to a stable level.
- **DFA Hurst:** below 0.5, moves in the gap tend to reverse; near 0.5, a random walk; above 0.5, they persist.

### How signals are tested

Signals come in runs lasting weeks, so 795 BUY days are only about 30 separate events. The app slides the whole signal history along the return history through every offset. Each offset is a placebo with the same number and clustering of signals but no information, and *p* is the share of placebos that did at least as well. *Adjusted p* applies Holm's correction across the six tests. On simulated data with no edge, the adjusted table raised a false alarm in 3.5% to 7% of histories, close to the intended 5%.

### Change in how PE is calculated

On 31 March 2021 NSE moved the index PE to consolidated earnings, and PE fell from 40.43 to 33.20 on a day the index fell 1%. Unadjusted, this gave weeks of false BUY signals. When a price-linked target moves over 10% more than the benchmark in a day, earlier values are rescaled, as for a stock split, and the app says so. The `Actual` column therefore shows rescaled values before that date.

---

## Reading the screen

The top of the page always shows the signal, actual and fair value, the gap, where conviction sits on its scale, and whether past signals have been reliable. Below it:

| Tab | Question it answers |
|---|---|
| **Valuation** | How did we get here? Actual and fair value, the gap, how unusual each lookback finds it, and conviction, on one time axis |
| **Track record** | Should I believe it? Each signal's advantage against the range luck alone would produce, and every past episode |
| **Model** | What drives fair value, how good the model is, and how the gap behaves |
| **Data** | Daily figures, with a CSV of every computed column |

Blue always means cheap and red always means expensive. Model statistics are never coloured good or bad. Corrections made to the data are listed under *Data notes*.

In the Track record chart, the grey bar is the advantage that placebos exceed less than 0.05/6 of the time, in either direction. A dot inside it is not evidence.

---

## Running it

```bash
pip install -r requirements.txt
export GOOGLE_SHEET_URL="https://docs.google.com/spreadsheets/d/<id>/edit"   # optional
streamlit run correl.py
```

The app opens at `http://localhost:8501`. The sheet URL can also go in `.streamlit/secrets.toml` (or Streamlit Cloud secrets) as `GOOGLE_SHEET_URL = "..."`, which takes priority. You can also type a link or upload a file on the start screen. The sheet must be viewable by anyone with the link.

- **Run Analysis** loads the data and starts one run. A full run on the source sheet takes about 30 to 60 seconds.
- The run continues in the background if you click something or refresh. Pressing Run Analysis again picks it up where it is. Finished results are shared between sessions until the server restarts.
- **Changing the target, date, benchmark or predictors** in the sidebar **does nothing until you press Apply.**
- **Reset and reload data** unloads the data and fetches a fresh copy of the sheet next time.
- A predictor that restates the target (correlation of 0.95 or more with it or its reciprocal, such as an earnings yield against a PE) **stops the analysis**.

### Data

Any table with numeric columns works. The default layout:

| Column | Role |
|---|---|
| `DATE` | Date. One format is chosen for the whole column; DD/MM/YYYY wins if ambiguous. If a date repeats, the first row is kept. |
| `NIFTY50_PE` | Target |
| `NIFTY` | Benchmark, for measuring returns |
| `AD_RATIO`, `REL_AD_RATIO`, `REL_BREADTH`, `COUNT` | Predictors: market breadth |
| `IN02Y`, `IN10Y`, `IN30Y`, `INIRYY`, `REPO` | Predictors: Indian rates and inflation |
| `US02Y`, `US10Y`, `US30Y` | Predictors: US rates |
| `NIFTY50_DY`, `NIFTY50_PB` | Predictors: valuation ratios |

Without a benchmark, the track record falls back to changes in the target, and the app warns that these are not returns.

### Tests

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_core.py` covers the maths, including that new data never changes past signals and that the significance test is right about 95% of the time on noise. `tests/test_app.py` drives the app and counts engine runs. Use the pinned versions: statsmodels 0.14.4 does not import with recent SciPy releases.

---

## Known limits

- **No demonstrated edge**, and no advantage over a one-line rule. If Aarambh is to be more than a gauge, this is what has to change, and it needs testing on data not used to design it.
- **One market, one history.** About 30 independent BUY episodes in 20 years can only reveal a large effect.
- **No trading costs** in the track record.
- **Lookbacks overlap.** The five lookbacks share data, so five agreeing is much less than five independent confirmations.
- **Definition breaks need a benchmark.** Without one selected, the 2021 PE change is not corrected.
- **Results are held in memory**, so a server restart recomputes them.

---

## Version history

| Version | Date | Changes |
|---|---|---|
| **v3.6.0** | **2026-12-24** | Screens redesigned around three questions: where are we, how did we get here, should you believe it |
| v3.5.0 | 2026-12-24 | Second audit: one analysis run per configuration, look-ahead removed, results reproducible, calibrated significance tests, earlier claims about the BUY edge withdrawn |
| v3.4.0 | 2026-12-24 | Signals scored against index returns; benchmark selector; startup crash fixed |
| v3.3.0 | 2026-12-24 | Z-score calibration, unit-gain smoothing, ADF/KPSS/Hurst restored, first tests |
| v1.0.0 | — | Initial release: in-sample regression, fixed z-scores |
| v2.0.0 | — | Walk-forward regression, OU estimation, Kalman conviction, model disagreement, Hurst validation |
| v2.2.0 | — | Vectorized walk-forward engine, sklearn LinearRegression swap |
| v3.0.0 | — | ADAM Refactor: Conformal inference, Drift-Diffusion Model, decoupled OU |
| v3.1.0 | — | Initial ADAM Critical Fixes: Look-ahead avoidance, Bai-Perron break implementation |
| v3.2.0 | — | Initial ADAM Phase I: True Conformal quantiles, DDM variance capped, Bai-Perron binding |
| **v3.2.1** | **2026-04-01** | **ADAM Phase II + Phase III Production Release**: Dynamic Inverse-MAE weighting, double-bounding excision, temporal mapping fixes, Hurst safeguards, UI/UX reorganization (4-tab layout, Primary Signal above tabs, Swing-style timeframe buttons), visualization standards, code quality improvements |
| **v3.2.2** | **2026-04-05** | **Production Patch**: Devcontainer configuration corrected (entry point fixed to `correl.py`), logging standardized to use dynamic `VERSION` constant, production deployment hardening |
| **v3.2.3** | **2026-04-06** | **Production Cleanup**: Dead code removal (3 functions, 1 import, dead branches), security hardening (secrets file removed), code quality fixes (trailing commas, misleading comments, unused variables), comprehensive refactoring for production deployment readiness |

Details are in `CHANGELOG.md`.

## License

Proprietary — @thebullishvalue. All rights reserved. See `LICENSE.md`.

## References

- Kendall, M. G. (1954). "Note on Bias in the Estimation of Autocorrelation". *Biometrika*.
- Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure". *Scandinavian Journal of Statistics*.
- Peng, C.-K. et al. (1994). "Mosaic organization of DNA nucleotides". *Physical Review E*.
- Welch, I. & Goyal, A. (2008). "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction". *Review of Financial Studies*.
