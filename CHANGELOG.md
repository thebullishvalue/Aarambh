# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

_Nothing yet._

---

## [4.10.1] - 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [4.10.0] - 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [4.9.0] - 2026-12-29
### Changed
- **A page changes in one cut.** Each change went through an empty screen, with the footer thrown up it and the parts of the new page
  arriving one by one; the appearance changed in as many stages. Now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **The menu marks a page at the press,** not when the server answers.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [4.8.1] - 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the value it now gives the fair value.
  On a phone they stand on two short lines; a warning about the data takes the second.
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [4.8.0] - 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the page's name, and once the
  summary bar has scrolled away it shows the series, its value and move, and the state of the data,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.

## [4.7.1] - 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [4.7.0] - 2026-12-28 — Every line says what the engine does
Every sentence, label and note was read against the code. No reading, signal or record has changed.

### Fixed
- **A figure never rounds across its line.** A conviction of −19.7 is a HOLD and −20.3 a BUY, and both read "−20". Beside
  a line a figure now shows the decimals that tell which side it is on; so do distances in σ and p-values.
- **The record is worded for the side it is about.** A SELL that works is followed by worse moves than usual, and the card
  said it had "beaten" holding the index. It now says better, worse, or cannot be told from the usual move.
- **One verdict, one name.** The bar said "Contrary" and the Record page "Reliably wrong"; "Unproven" was also "Not beyond
  chance".
- **The badge and the notice agree on old data.** Both now count closed sessions and turn at the same number.
- **A gap that rounds to 0.0% is "level with" fair value**, and a ranking is never the "0th" or the "100th percentile".
- **The open week on the Lookbacks chart** named a Friday that had not come. It names the latest session.
- **The Method page** leaves out no step: rows dated ahead, typing slips, the easing of conviction, and the first sessions,
  which are not scored.
- **No loose lines.** Notes stand under the table they are about, and an empty list has its own box.
- **An error is told in plain words**, with what to do about it. Its own text goes to the log.

### Changed
- "Average Z" is Average Distance, and "Skill vs Yesterday" and "Fit vs Average" are Skill Over Yesterday and Skill Over
  Average: they are the same measure.
- Every input in the rail has a help note.

---

## [4.6.4] - 2026-12-28 — A card's note stays on the page
### Fixed
- **The note behind the small ? on a card is whole.** On a phone the left card's note could run off the page. A note
  is now a little wider than its card, wherever the card stands.

---

## [4.6.3] - 2026-12-28 — Streamlit's check is not a visitor
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

---

## [4.6.2] - 2026-12-28 — A third pass
### Fixed
- **ElasticNet, one of the four models, is now solved to the end.** It stopped early, and on some days fair value was up to 0.8 PE points
  away from what the model as described gives. The average change is 0.01; 49 signal days in 20 years differ, and today's fair value
  is the same. A tighter setting still changes nothing further.
- **A mistyped index close is bridged and named.** Every return is measured on the index, so one close typed ten times too small moved the
  record's p-value from 0.025 to 0.015, and PE and PB were rescaled to match the slip. A 20% leap that reverses the next session is
  now replaced by the close before it.
- **"About 693 sessions to close by half" is no longer said.** That was the ceiling of the estimate: no closing could be seen in the past
  year, and the page now says that.
### Changed
- The README says how far the latest reading can still move once the day's yields are in.
- The README's evidence is measured again: BUY over 20 sessions +1.61 points, adjusted p 0.13. Still no reliable signal.

---

## [4.6.1] - 2026-12-28 — A second pass
### Fixed
- **What closes a gap was put too strongly in 4.6.0.** "Mostly fair value" is true of the average since 2006, but PE's share
  ran from −16% to 42% over four equal parts of the history, and it led in the first, 2006 to 2011. A side is now named only when it leads in every quarter of the history; on the source sheet
  the app says that it varies.
- **One mistyped value no longer switches the rescaling off.** A single PE typed ten times too small, anywhere in 20 years, left both
  of NSE's changes uncorrected. A value that jumps away and back the next session is now named as a likely typo, and a change found on
  the latest row carries a warning.
- **A short sheet is no longer refused because of PB.** Over a quiet year PB and PE can correlate above 0.95, and the default model was
  stopped for "restating the target" in about a fifth of one-year stretches. The limit is 0.99; an earnings yield still scores 0.998.
- **A row dated in the future is left out and named.** One mistyped year became the session every page described.
- Dates written with a time zone work; they crashed the page. A date column without a readable date says so.
- **The tape leaves off a series the sheet stopped keeping.** India VIX and USD/INR ended in May 2026 and showed their last move.
- "Older data" no longer appears after a long weekend with nothing newer to be had.
- Record figures quoted in The Reading are averages over signal days, and now say so.

---

## [4.6.0] - 2026-12-28 — An audit of the whole system
### Fixed
- **NSE's change to PB no longer looks like the market moving.** On 29 Sep 2023 PB fell from 4.43 to 3.46 while the index rose. Fair
  value fell 3 points with it, and conviction read +50 (SELL) for weeks where nothing was unusual. A predictor tied to the index price
  is now rescaled across such a change, as the target already was. 93 signal days between then and 2026 change.
- **A series that only leans on the index is never rescaled.** With market breadth as the target, ordinary days counted as changes of
  definition, and its history was multiplied by up to fifty million. The rule now asks for a ratio that follows the index closely.
- **A session without a target is left out.** The previous value was repeated, which counted as a day on which nothing moved.
- **A sheet that is not shared says so.** Google's sign-in page was read as a table, and the message was about something else. A
  server that does not answer is given up on after 30 seconds; it could hold the page for good. A "publish to web" link is explained.
- **The grey bars on the Record page and the verdicts agree in every case.** Once one signal had passed, a second could be called
  reliable with its dot still inside its bar. No verdict on the source sheet is affected.
- **The tape no longer says "0.00%" for a figure that is not out yet.** It shows that series' own last move.
### Added
- **What closes a gap**, on the Model page and in The Reading. On the source sheet fair value covers about 46% of a gap within 20
  sessions by moving to meet PE, and PE about 5%. A half-life alone suggested that PE does the moving.
- **Two more notices**: a predictor without a new value for more than 5 sessions, and a last row dated in the future.
### Changed
- The run is about a third shorter: scoring the lookbacks took 12 seconds and takes a fraction of one, with identical results.
- The README's evidence is measured again. BUY over 20 sessions: +1.59 points, adjusted p 0.15. Still no reliable signal.

---

## [4.5.0] - 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page,
  event, result, time taken, facts. Visits, pages, settings, runs, the sheet and failures. A click that changes nothing adds
  no line, and nothing private is written.
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time. It replaces
  the app's own older way, which could still meet Streamlit's.

---

## [4.4.1] - 2026-12-27
### Fixed
- **The age of the data is counted in NSE sessions.** Thursday's close read "T-3" on a Sunday after a holiday, with nothing newer to be had.
- On a phone the year stands under its month on a weekly chart. Beside it, the dates were tilted.
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- The upload box is as tall as its words, which had run out of it.

---

## [4.4.0] - 2026-12-27
### Changed
- **The page list, after Samhita's.** A page's row is as wide as the fields and buttons under it; it stood 8px in from both sides.
  The open page has a blue icon and a blue, heavier name on a soft ground, and no bar at its edge.
  The titles of the groups stand in line with the rest of the menu.

## [4.3.0] - 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- A chart's window, or Paper and Slate, tapped again stays chosen. None was marked.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [4.2.4] - 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, also when its tab was in the background at the turn. It now takes the window's own size in one step.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [4.2.3] - 2026-12-27
### Fixed
- **Section titles are drawn at the weight they were made for.** They asked for 650, which was not loaded, and came out as 700.
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [4.2.2] - 2026-12-27
### Fixed
- An error or a warning has no coloured edge, like the other messages. Four kinds had kept theirs.
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [4.2.1] - 2026-12-27 — A second look
### Changed
- On the chance chart every figure has room above its own bar.
- **The family skill** has what this pass taught.

### Fixed
- **On a phone the rail closes when you press Run.** It stayed open over the page, so the result was hidden behind it.
- The file box has a name for screen readers.
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

---

## [4.2.0] - 2026-12-27 — Clear Sight
### Changed
- **Easier to read, in both appearances.** Text stands at 7:1 or more against what it sits on (it was 4.5:1).
  Nothing is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are a little longer
  for it.
- **Cards you can see the edge of.** They stand clearly off the page in Slate and in Paper.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. A
  direction is never colour alone: the figure carries its sign or arrow as well.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts
  in a row of cells under it. On a wide desk all of it is one line. The parts used to drop wherever the room
  ran out.
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner, and a
  line of phrases breaks at a dot.
- **One ring on a list you are using.** A small blue pill stood beside the chosen values: the focus ring of
  the hidden typing field.
- **The family skill** has these rules, and a check for each fault found by eye.

### Fixed
- On a phone, figures stand two to a row, the first across both when the number is odd.
- A table longer than its panel ends half-way down a row, so it is plain there is more.
- **The tape can be paused** with its own button. It stopped only under a mouse, so a tablet could never stop
  it.
- Chart text that was set at 9 to 11px is 12.
- Two axis titles that ran off a phone's chart are shorter.

---

## [4.1.2] - 2026-12-26 — The model you left it on
### Changed
- **A refresh keeps the model last run: target, benchmark, date column and predictors.** It used to come back
  at the default. Unlike a date it stays until you change it. It is used if the sheet still has every column
  of it. Start over returns to the default model.

---

## [4.1.1] - 2026-12-25 — Where you left it
### Changed
- **A refresh keeps the chart window**, as it already kept the appearance. It used to come back at the
  default.

---

## [4.1.0] - 2026-12-25 — The December Look
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.
- **Download CSV is** on the foot of the table it belongs to, not loose under it.

### Fixed
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables.

---

## [4.0.2] - 2026-12-25 — The Corner, Lined Up
### Fixed
- **The read card's corner lines up at tablet width.** With the rail open on a tablet, the corner (the record
  chip, what to do, and why) wrapped under the signal to the left edge, right-aligned inside its own width:
  the chip sat centred over left-set prose. It now keeps to the right edge, as on a desktop. Desktop and phone
  are unchanged.

---

## [4.0.1] - 2026-12-25 — Predictors on a Phone

### Fixed

- **Predictor chips on a phone or tablet.** The list's own clear and open buttons took 56px of
  the rail's 140px box, leaving each chip 74px wide: "Advance/decline ratio" was cut at
  "Advance/de" and its × pushed out of reach. The chips now take the box's full width, scroll
  inside it, and keep their ×; the two buttons sit below them, and a name wraps after a slash
  rather than inside a word.
- **The gap projection's legend reads in time order**, "Gap · Expected gap". The filled band had
  turned Plotly's legend around.

---

## [4.0.0] - 2026-12-24 — The Family Interface

Aarambh now uses the same interface as Nishkarsh, Vyapti and the rest of the Pragyam family,
built from the family's own files rather than imitated. Calculations are unchanged: every
daily value, signal and record figure is identical to 3.6.0 on the source sheet.

### Changed

- **The shell is the family's:** control rail, page navigation, ticker tape, command bar,
  notice rail, progress card, Paper and Slate, and the opening page. Paper is the default.
- **Six pages** replace four tabs: Fair Value, Record, Lookbacks and Model; Data and Method.
- **Green is cheap and red is expensive**, as in Vyapti, replacing blue and red.
- Charts open on six months, and the window is chosen on the chart panel.
- **Run →** replaces Apply, **Refresh data** and **Start over** replace Reset.
- The data-age warning appears after 4 days.
- `correl.py` holds only the shell. The engine is in `aarambh/`, the interface in `ui/`.
- Streamlit 1.40.0 → 1.52.2 and Plotly 5.24.1 → 7.1.0, the family's versions. The numeric
  packages are unchanged.

### Added

- Method page, generated from the engine's constants; window statistics; the reading in words,
  with what would change the signal; the family's terminal log.
- Code updated under a running server now loads whole on the next rerun.
- `tests/test_ui.py`, and tests for failed fetches and for the sheet link staying hidden.

### Fixed

- A failed sheet download was remembered for an hour. Failures are no longer cached, and a
  failed refresh keeps the last good data on screen.

---

## [3.6.0] - 2026-12-24 — Screens Redesigned

What is shown, in what order and in what words. Calculations are unchanged.

### Changed

- **The top of the page answers the question.** Signal, actual, fair value, gap, conviction
  on its scale, and whether past signals have been reliable. Fair value used to be at the
  bottom of the first tab, and the evidence at the bottom of the third.
- **Tabs are Valuation, Track record, Model and Data**, replacing Dashboard, Breadth
  Topology, ML Diagnostics and Data Table.
- **One valuation chart on one time axis** replaces six separate charts: actual and fair
  value, the gap, each lookback's reading, and conviction.
- **The track record is a chart** of each signal's advantage against the range luck alone
  would produce, with exact figures below it.
- **Blue means cheap and red means expensive, everywhere.** Green and red were hard to tell
  apart with common colour blindness, and also marked model statistics as good or bad.
  Those are now a plain table saying what each figure means.
- Data loads from the start screen instead of a collapsed sidebar.
- Predictors have readable names, and the 5Y period is new. Layout fits a phone.
- Notes about data corrections moved to the bottom. Stale data still warns at the top.

### Added

- **Past episodes:** every past BUY and SELL run and what the index did next.
- `luck_limit` in the track record, `signal_episodes()`, and tests for both.

### Removed

- Raw conviction, breadth, crossover-count and average z-score charts, which repeated the
  same information. Their columns remain in the CSV.
- The stability band, regime time split and feature-impact history.

---

## [3.5.0] - 2026-12-24 — Second Audit

A full second pass over the code, the statistics and the claims, including those
made in 3.3.0 and 3.4.0. Several of the latter were wrong and are withdrawn below.

### Fixed — analysis running twice, progress bar resetting

One analysis could start the engine three times. Reproduced in a browser, with
three separate causes:

- **Uploading a file started a run by itself**, and pressing Run Analysis then
  started another. Data now enters only through Run Analysis.
- **Changing the target, date or benchmark started a run at once**, and Apply then
  started another. Nothing recomputes until Apply.
- **Any click, refresh or reconnect during a run restarted it from zero.** Runs now
  live in a background worker keyed by their inputs. Every page asking for the same
  analysis attaches to the same run, and finished results are reused.

### Fixed — wrong results

- **Look-ahead: missing early values were filled from the future.** `INIRYY` starts in
  June 2013, so 1,738 rows used a 2013 value; the yields filled 394 rows. Gaps now
  fill forwards only, and a late series joins when it has enough history.
- **Results changed on every run** because ElasticNet used unseeded random selection.
- **Half-life bias correction had the wrong sign**, doubling the bias it should remove.
  Displayed half-life was 2 days; it is 9 for the past year and 19 over full history.
- **Hurst was computed on levels**, where any stationary series reads about 0.5. It now
  uses increments, and reads 0.32 on the default data.
- **Ensemble weights were in-sample.** They now use each model's past out-of-sample errors.
- **NSE's March 2021 change to consolidated earnings** was read as cheapness and gave
  weeks of false BUY signals. History is now rescaled across such breaks.
- **The past could change when data was added**, because the refit interval depended on
  sample length. It is now fixed at 5 rows.
- The track record used a stricter rule than the live signal (±40 unbounded against ±20
  bounded), and assumed entry at the close that produces the signal. Both corrected.
- The OU projection band left out random variation; it is now the full 95% range.
- `4.86%`-style text columns, including `NIFTY50_EY`, were unusable and are now read.
- Reset kept serving the cached sheet for up to an hour. It now fetches a fresh copy.
- The circular-predictor guard only warned, though documented as blocking. It now blocks.
- The devcontainer launched a file that does not exist (`aarambh.py`).

### Changed

- **Significance is tested against placebos** with the same clustering as the real
  signal, with Holm's correction across the six tests.
- **A model-free rule is shown beside the model** in the track record.
- Signal text quotes the measured track record instead of saying history "suggests a
  buying opportunity". "Confidence" is now "Lookback Agreement", which is what it measured.
- Feature impacts cover all four models and every refit, not one model at the last refit.
- Apply sits outside the collapsed predictor panel. Dark theme set; the selected
  timeframe is highlighted; charts no longer overflow their cards.

### Removed

- `detect_structural_breaks()`, which never did anything, and the "Production" status
  label, which was hardcoded.

### Withdrawn from 3.3.0 and 3.4.0

- **"BUY has a real edge (p = 0.047), significant in three sub-periods and surviving a
  drawdown-matched control (p = 0.018)."** Not supported. With one-day-later entry,
  clustering respected and six tests allowed for, the best adjusted p is 0.29, no
  sub-period is significant alone, and a rule with no model does equally well.
- **"PB and DY restored on measured evidence."** The difference is not significant
  (p = 0.34). They remain the default as the source sheet's choice.
- **"`NIFTY50_EY` is empty."** It holds percentages as text.
- **The README conviction formula "correction" to 1.5×** was itself an error. The original
  0.5× was right, because the breadth shares already count extremes once.

---

## [3.4.0] - 2026-12-24 — Return-Based Validation

Closes the largest gap left open by v3.3.0. Signals are now measured against what
a user actually cares about — forward returns on the index, relative to
buy-and-hold — instead of forward change in a PE ratio. Running that test changed
two conclusions from the v3.3.0 audit, both recorded below.

### Added

- **Benchmark price column** (sidebar, default `NIFTY`). `FairValueEngine.fit()`
  takes `benchmark=`, producing `FwdRet_{5,10,20}` alongside the existing
  `FwdChg_*`. `get_signal_performance()` reports, per horizon: buy-and-hold return
  over the identical eligible sample, the signal's return, **excess over
  buy-and-hold**, and a Newey–West t-statistic **on the excess**. A signal firing
  in a market with upward drift earns a positive raw return for free; only the
  excess is evidence. `basis` names which measure was used, so the UI cannot
  present target change as a return. Without a benchmark the app warns explicitly.

- **`find_circular_predictors()`** and `CIRCULARITY_CORR_LIMIT = 0.95`: flags a
  predictor correlated with the target *or its reciprocal* at or above the limit,
  and blocks with a named error. Catches the real trap — an earnings-yield column
  is exactly `1/PE` — while passing ratios that merely share a price term.

- **BUY/SELL asymmetry surfaced**: when one side shows no positive, significant
  excess at any horizon, the performance panel says so. On this data that is the
  SELL side.

- **Warning when `R² vs RW` is negative**, explaining that a high OOS R² is
  measured against the unconditional mean, which a near-unit-root series beats
  trivially.

### Fixed — Critical

- **Startup crash without a secrets file**: `DEFAULT_SHEET_URL` read
  `st.secrets` at module import. Reading `st.secrets` is itself a Streamlit
  command and emits a UI message when no `secrets.toml` exists, so a Streamlit
  command ran *before* `st.set_page_config()` and the app died with
  `StreamlitSetPageConfigMustBeFirstCommandError` — on every deployment without a
  secrets file, including the `.env` local-development path the README documents.
  Introduced by v3.2.3's secrets hardening. Resolution is now lazy, via
  `get_default_sheet_url()`.

- **Google Sheets loader behind restrictive egress**: `/export?format=csv`
  redirects to a rotating `*.googleusercontent.com` shard that an allowlist will
  refuse even when `docs.google.com` is permitted. Falls back to `/gviz/tq`, which
  serves the same rows from `docs.google.com` directly.

### Changed — Reverting a v3.3.0 decision on the evidence

- **`NIFTY50_PB` and `NIFTY50_DY` restored to `DEFAULT_PREDICTORS`.** v3.3.0
  removed them on the argument that PE, PB and DY share price, so fair value would
  collapse into an accounting identity (`PE/PB = 1/ROE`) and the residual could not
  widen in a drawdown. Measured on the 5,073-observation sheet, that argument does
  not hold: `corr(PE, PB) = 0.28`, because ROE and payout move substantially over
  2006–2026, and `corr(drawdown depth, |residual|) = +0.06` — the residual is
  neither systematically blind to drawdowns nor driven by them. Removing them
  **degrades** the system: R² vs random walk −13.6 → −31.3, and BUY-side excess
  return goes from p ≈ 0.04 to insignificant. `NIFTY50_PB` is the second-largest
  feature contributor at ~17%. Reverted, with the reasoning recorded in the code
  so it is not "corrected" again on the same a-priori argument.

### Measured on NIFTY, 2006–2026 (BUY side, excess over buy-and-hold)

| Horizon | Buy & Hold | Signal | Excess | t (HAC) | p | N |
|---------|-----------|--------|--------|---------|---|---|
| 5D | +0.24% | +0.58% | +0.34% | 1.46 | 0.147 | 369 |
| 10D | +0.48% | +1.32% | +0.84% | 2.06 | 0.047 | 369 |
| 20D | +0.97% | +2.55% | +1.58% | 2.08 | 0.053 | 369 |

The BUY edge survives a drawdown-matched control — signal days against non-signal
days at the same drawdown depth — at **+1.70% excess, t = 2.63, p = 0.018 (20D)**,
so it is not merely dip-buying in a rising market. Significant in 2012–2016,
2017–2021 and 2022–2026; **absent in 2006–2011**. The SELL side's excess is
negative at every horizon. Gross of costs, thresholds chosen in-sample.

### Notes

- `R² vs RW = −13.5` remains the deepest open question: fair value is a much worse
  forecast of PE than yesterday's PE, so most of the residual is model error. The
  signal works regardless, because the residual is a useful mean-reverting state
  variable — but the product must not be described as forecasting PE. Recorded
  under "Known Gaps".
- Test suite now 41 tests, covering the circularity guard and the benchmark path,
  including a case asserting that pure index drift produces no spurious edge.

---

## [3.3.0] - 2026-12-24 — Signal Calibration & Honesty

Behaviour-changing release. Signal values differ from v3.2.3 on the same input;
this is the point. Five defects below sat in the parts of the system the product
most relies on, and three of them had been described in the README as working
features.

### Fixed — Critical

- **Conformal z-score denominator**: `compute_conformal_zscores()` divided by the
  alpha-level range (2.5–97.5 percentiles) while applying the 1.349 constant that
  converts an *interquartile* range to sigma. The 2.5–97.5 range spans ~3.92σ, so
  every z-score was shrunk ~2.9x — and the shrinkage grew with window length,
  because longer windows have wider empirical tails. Measured on an AR(1) residual
  series, `|z| > 2.0` fired 6.08% of the time at 5D and **0.00%** at both 50D and
  100D. "Extreme" was unreachable at the long lookbacks, so 100% breadth — the
  high-conviction state the product exists to identify — could never occur, and
  `ConvictionRaw` (which weights extremes 1.5x) was driven almost entirely by the
  noisiest 5-day window.

- **Z-score scale decoupled from lookback** (`Z_SCALE_WINDOW = 250`): the window
  was doing double duty, setting both the reference *level* and the *scale*. Five
  consecutive days of a persistent series hold almost no independent variation, so
  sigma was tiny and z exploded: after the denominator fix alone, std(z) ran 5.49
  at 5D against 1.12 at 100D. Level now comes from the lookback and scale from a
  common 250-day trailing window, both strictly backward-looking. std(z) across the
  five lookbacks is now 0.68–1.17. Aggregating lookbacks into a single breadth
  percentage presumes they share units; now they do. Pass `scale_window=window` to
  recover the old behaviour.

- **Dead `bai_perron` import disabled three pipeline stages**: `adfuller`, `kpss`
  and `BaiPerronTest` shared one `try` block, and
  `statsmodels.tsa.regime_switching.bai_perron` exists in no statsmodels release.
  The `ImportError` set `_HAS_STATSMODELS = False` with statsmodels installed, so
  ADF and KPSS never ran and returned the `1.0` fallback — which in turn pinned
  `_compute_hurst()` to **exactly 0.5 on every run**, since it gates on
  `adf_pvalue > 0.05`. `hurst_dfa()` was never called. The "DFA Hurst" quality card
  permanently read "random walk" and the mean-reversion validation justifying the
  OU layer was vacuous. Imports are now split; stationarity tests and DFA Hurst
  execute for the first time.

- **Leaky integrator steady-state gain**: the state update omitted the leak factor
  on the drift term (`state*(1-λ) + drift` instead of `state*(1-λ) + λ*drift`),
  giving a steady-state gain of `scale/λ = 1.875`. The filter *amplified* where its
  own docstring said it normalised, while `CONVICTION_STRONG = 60` and friends are
  expressed on the raw 0–100 breadth scale — so "STRONG" fired at roughly 32 raw
  breadth, i.e. about 2 of 5 lookbacks mildly off fair value. Now unity gain
  (`DDM_DRIFT_SCALE = 1.0`): a constant input `c` settles at `c`.

- **Conviction bands carried no information**: the variance recursion converged to
  `long_run_var` regardless of the data, making the "95% confidence bands" a
  constant-width ribbon. Replaced with an EWMA of squared innovations, returned as
  the standard error of the exponentially-weighted level (`σ²·λ/(2-λ)`). Band width
  now tracks how hard the raw series fights the smoothed path.

- **Overlapping-window significance**: `_compute_significance()` used `s/√n` on
  daily observations with 5/10/20-day forward windows. The effective sample is
  ~n/h, so standard errors were optimistic by roughly √h (~4.5x at 20 days) — the
  difference between "significant" and "not" for most of these signals. Now uses a
  Newey–West HAC estimator with a Bartlett kernel at lag `h-1`, and references the
  t-distribution at the overlap-adjusted degrees of freedom.

### Changed

- **`NIFTY50_PB` and `NIFTY50_DY` removed from `DEFAULT_PREDICTORS`**: against a
  `NIFTY50_PE` target these are not independent fundamentals — all three share
  price, so `PE/PB = 1/ROE` and `PE × DY = payout ratio`. Fair value became an
  accounting identity (OOS R² ≈ 0.99 that reads as model quality), the macro
  predictors were starved of weight, and the residual **could not widen in a
  drawdown**: halve the price and PE and PB halve while DY doubles, so the fitted
  fair value halves too and the gap stays near zero. The system was structurally
  blind to the dislocations it exists to find. Both remain selectable in the
  sidebar for targets that are not price ratios.

- **SPRT branding removed**: there is no likelihood ratio and no decision boundary
  in `drift_diffusion_filter()`; `gains` is literally `np.zeros(n)`. It is a leaky
  integrator and is now labelled as one, in the module docstring, the landing card,
  the Dashboard Row 3 heading and the README.

- **Structural break detection reports honestly**: `detect_structural_breaks()` is
  documented as not implemented and the Dashboard no longer claims "Bai-Perron
  Active" (nor "statsmodels missing" when statsmodels is installed and fine). It
  now reports stationarity-test availability, which is a real signal. Behaviour is
  unchanged — the function always returned `[]`. Wiring in real detection is an
  open decision recorded under "Known Gaps".

- **Forward-change log label** corrected from "forward returns" to "forward change
  in target": `FwdChg_*` measures the target variable (PE), not index returns.

### Fixed — Data Integrity

- **Date Parsing (DD/MM/YYYY)**: The date column was parsed with `pd.to_datetime()` and no format, so pandas inferred MM/DD/YYYY from the sheet's first date (`08/06/2006`). Every date with a day above 12 became NaT and was dropped (3,054 of 5,042 rows in the default sheet), and the remaining rows had day and month swapped, which scrambled the series order, pushed the latest date into the future, and silenced the stale-data warning. New `parse_dates()` picks one format for the whole column (most rows parsed → chronological order → day-first) and is used by both `clean_data()` and the staleness check
- **Duplicate Dates**: `clean_data()` now keeps only the first row per date after a stable sort, and the app shows a warning naming the repeated dates, so a mistyped date can no longer splice an observation into the wrong point in the series

### Added

- **`tests/` — first test suite** (31 tests): z-score calibration and
  cross-lookback comparability on both iid and autocorrelated series, look-ahead
  guards on level *and* scale windows, leaky-integrator steady-state gain and the
  documented recursion, band responsiveness, HAC vs naive significance, dependency
  guards asserting `_HAS_STATSMODELS` matches reality, day-first date parsing, and
  an end-to-end engine run asserting that ADF produces a real p-value and Hurst is
  measured rather than defaulted.

- **README "Known Gaps"**: the six limitations that remain, including the three
  this release could not fix without new data or an owner decision — validation
  targeting PE rather than index returns, absent cost and benchmark accounting, and
  in-sample threshold selection.

- **README "A Note on Breadth"**: the word means market breadth on the input side
  (`AD_RATIO`, `REL_BREADTH`) and share-of-lookbacks on the output side
  (`OversoldBreadth`). Two meanings, one of them non-standard, in the product name.

### Notes

- `requirements.txt` pins `scipy==1.14.1`. statsmodels 0.14.4 fails to import
  against scipy ≥ 1.16 (`_lazywhere` removed from `scipy._lib._util`), which
  silently disables ADF, KPSS and Hurst exactly as the `bai_perron` import did. The
  test suite asserts the guard matches reality, so a drifted environment now fails
  loudly rather than degrading in silence.
- Signals are recalibrated, not merely rescaled. Any historical signal log or
  threshold tuned against v3.2.3 output should be regenerated.

---

## [3.2.3] - 2026-04-06 — Production Cleanup & Security Hardening

### Removed
- **Dead Functions**: Removed `andrews_median_unbiased_ar1()` (40 lines) and `_safe_array_operation()` (28 lines) — zero traceable references via full import/call-flow tracing
- **Dead Imports**: Removed unused `TimeSeriesSplit` import from `sklearn.model_selection`
- **Dead Code Branches**: Eliminated unused `inline` parameter branch in `_render_metric_card()`, unreachable `_render_header()` call in landing page path, and unused `vol_multiplier` variable in OU diagnostics
- **Security Risk**: Deleted `.streamlit/secrets.toml` containing live Google Sheets URL — secrets now exclusively managed via Streamlit Cloud secrets or environment variables

### Fixed
- **Trailing Commas**: Cleaned up 10 trailing comma artifacts in `st.plotly_chart()` and `st.button()` calls left over from `use_container_width` removal
- **Misleading Comment**: Corrected docstring in `_compute_multi_lookback_signals()` that referenced `shift(1)` when actual implementation uses backward-looking window slicing
- **Unused Assignment**: Removed `sm = None` from statsmodels import fallback — variable never referenced, only `_HAS_STATSMODELS` flag is checked

### Changed
- **Import Cleanup**: Renamed `statsmodels.api as sm` to `statsmodels.api as _sm` to clarify it's only used for side-effect imports (functions are imported directly)
- **Secrets Management**: `DEFAULT_SHEET_URL` now reads from Streamlit secrets → environment variable → empty string (no hardcoded fallback)
- **Codebase Size**: Reduced from 2,859 to ~2,716 lines (143 lines of dead code removed)

---

## [3.2.2] - 2026-04-05 — Production Deployment Hardening

### Fixed
- **Devcontainer Configuration**: Corrected container name from `v2.0` to `v3.2.2` and fixed entry point script from `aarambh.py` to `correl.py`, ensuring consistent development environment setup
- **Dynamic Version Logging**: Replaced hardcoded `v3.2.1` in engine startup log message with dynamic `VERSION` constant, preventing version display inconsistencies across releases

### Changed
- **Production Metadata**: Updated version references across `requirements.txt`, `LICENSE.md`, and documentation to reflect current release state

---

## [3.2.1] - 2026-04-01 — ADAM Phase II Logic Guard Hardening + Phase III Production Release

### Critical — Mathematical Consistency
- **Dynamic Ensemble Inverse-MAE Weights**: Eradicated static simple averages across walk-forward predictions. Ensemble constituents are now dynamically weighted using an inverse-MAE schema built on OOS trailing validation sets, featuring a 5% baseline preservation floor.
- **Double-Bounding Singularity**: `ConvictionScore` math natively applies and exports `ConvictionBounded`, strictly enforcing identical numerical states between the underlying logic loops and the display UI.

### Major — Temporal Stability
- **DDM State Initialization Bias**: `drift_diffusion_filter` now initializes transient state arrays utilizing rolling forward sums of the initial 20 observations, eliminating early systemic drag.
- **Temporal Record Alignment**: Feature impact matrix updates structurally map directly to block end times `t_index`, rather than global arbitrary limits.
- **OU Dynamics**: Projection bands override full sample estimations dynamically with trailing `theta_history[-1]` values, reflecting localized confidence bounds exactly.
- **Hurst Stationarity Guard**: Implemented ADF tests prior to DFA Hurst invocations. If signals diverge violently from base stationarity, deterministic bounds return `H=0.5` instead of hallucinating fractional trend structures.

### UI/UX Reorganization

#### Architecture
- **Tab Overhaul**: Collapsed fragmented 5-tab structure into **4 logically flowing tabs**:
  - **Dashboard**: Primary signal, Base Conviction, DDM Confidence, Market State, Model Quality, Fair Value plot
  - **Breadth Topology**: Zone breadth, Signal Frequency, Average Z-Score, Current Lookback States
  - **ML Diagnostics**: OU diagnostics, Feature Impact, Signal Performance
  - **Data Table**: Full time-series with CSV export
- **Primary Signal Relocation**: Moved from tab content to above all tabs (always visible, full-width card)
- **Timeframe Filter**: Replaced radio buttons with Swing-style button row (1M, 6M, 1Y, 2Y, ALL)

#### Visualization Standards
- **Unified Chart Margins**: `dict(t=10, l=60, r=20, b=10)` across all Plotly figures
- **Consistent Line Widths**: 2.5px main data lines, 1px reference lines
- **Standardized Legends**: Horizontal orientation, top-right position, font size 9
- **Base Conviction Plot**: Threshold markers at ±20 (small) and ±40 (large), color-coded
- **DDM Interpretation Card**: Dynamic 5-state analysis matching Regime Context style

#### Code Quality
- **Dead Code Removal**: ~500 lines of old tab rendering functions eliminated
- **DRY Implementation**: `_render_metric_card()` helper for consistent card rendering
- **Threading Removed**: Sequential walk-forward execution (no ThreadPoolExecutor warnings)
- **Streamlit API Updated**: `use_container_width=True` → `width="stretch"` (15+ instances)

---

## [3.2.0] - 2026 — ADAM Phase I Architectural Hardening

### Critical — Mathematical Correctness
- **True Conformal Quantiles**: Replaced pseudo-Gaussian z-score implementations with the rigorous empirical `compute_conformal_zscores` primitive. Signal zones now mathematically align with fat-tailed reality.
- **Bai-Perron Regime Binding**: Expanding windows now mathematically bind to the most recent structural break (`max(max_lookback, last_break)`), severing legacy coefficients from polluting out-of-sample regressions across shifting regimes.
- **DDM Variance Capping**: `drift_diffusion_filter` now caps scaling variance geometrically (`min(abs(drift) * 0.5, long_run_var * 0.5)`) to prevent ballooning standard errors during prolonged regimes.

### Added
- **True Thread-Safety**: Re-established `ThreadPoolExecutor` async processing safely locked behind state mutation conditions.

### Fixed
- **ElasticNetCV Silent Exception**: Repaired the `ElasticNetCV(n_alphas=10)` silent exception bug, restoring the ElasticNet sub-model to the Walk-Forward ensemble.

---

## [3.1.0] - 2026 — Initial Refactor

### Fixed
- **Look-Ahead Bias in Z-Score Computation**: Rolling mean/std now use `shift(1)` to ensure only past data is used in standardization. Previously, current residual was included in its own z-score calculation, inflating OOS R² by 10–20%.
- **Jackknife Correction for Near-Unit-Root AR(1)**: Replaced biased jackknife estimator with Andrews (1993) median-unbiased correction. Half-life estimates now accurate for persistent series (θ ≈ 0.95).
- **DDM Variance Unbounded Growth**: Added mean-reverting variance term: σ²_t = (1-λ)σ²_{t-1} + λσ²_LR. Confidence bands now stable during extended regimes.

### Added
- **Structural Break Detection**: Bai-Perron multiple breakpoint testing before walk-forward. Expanding window resets if regime shift detected within trailing period.
- **DFA Hurst Exponent**: Replaced biased R/S estimator with Detrended Fluctuation Analysis (Peng et al., 1994). Proper lag range: max(4, n/10) to n/4.
- **Significance Testing**: t-statistics and p-values for all signal performance metrics.
- **Rolling θ Estimation**: Time-series of OU mean-reversion speed computed over trailing 60-day windows.
- **Feature Impact History**: Time-varying feature weights stored at each refit interval.
- **Conformal Quantile Z-Scores**: Empirical quantile-based z-scores preserve fat tails.
- **θ Stability Diagnostic**: New metric card showing whether mean-reversion speed is stable (CV < 50%).

### Changed
- **Thread-Safe Walk-Forward Execution**: Replaced parallel ThreadPoolExecutor with lock-protected sequential execution.
- **Conviction Score Soft Bounds**: Applied tanh transformation: Conviction_bounded = 100 × tanh(Conviction_raw / 100).
- **Winsorized Forward Changes**: Forward % changes capped at ±100% to prevent spurious outliers.
- **DRY Helper Functions**: Extracted `_safe_array_operation`, `_classify_zones`, `_detect_crossover_signals`, `_compute_significance`, `_apply_conviction_bounds`.

### Removed
- Dead code: `kalman_filter_1d`, `_compute_kalman_conviction` (fully replaced by DDM).

### Performance Impact

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| OOS R² | Inflated | Honest | -10–20% |
| Half-Life Estimate | Biased low | Unbiased | +20–40% |
| Confidence Band Stability | Diverging | Stable | Fixed |
| Thread Safety | Race condition | Lock-protected | Fixed |

---

## [3.0.0] - 2026 — ADAM Refactor

### Added
- **Adaptive Conformal Unbounded Bounds**: Native continuous-scale expanding empirical quantiles natively mapping limits in Out-of-Sample residuals.
- **Drift-Diffusion Accumulator (DDM)**: A Sequential Probability Ratio Test integrating the evidence signals into an orthogonal bounding space.
- **Strict Decoupled OU Regression**: Stationary variance projections derived accurately exclusively via ln(2)/θ.

### Changed
- Replaced the constrained rank approximation (`stats.norm.ppf()`) bounding with conformal unbounded standard deviations, permanently repairing extreme "black swan" tail-clipping bugs.
- Removed `kalman_filter_1d` and `_compute_kalman_conviction` in favor of physically valid Drift-Diffusion (DDM), directly solving the boundary-break covariance mis-specification.
- Decoupled `dynamic_theta` from the arbitrary `vol_multiplier` to prevent mathematically illegal OU diffusion contraction.
- Complete UI refactor across Streamlit cards mapping UI strings to accurately reflect new DDM and Conformal realities.

---

## [2.2.1] - Prior Release

### Fixed
- **Dataset Transition Crash**: Resolved state desynchronization when switching between datasets with non-overlapping predictor columns.
- **Predictor Mutation Cache Bypass**: Fixed inline edits to predictor variables being ignored by Streamlit session state cache if the target sum remained identical.

---

## [2.2.0] - Prior Release

### Changed
- **Vectorized Walk-Forward Engine**: Massively optimized performance by vectorizing prediction loops across multi-row execution chunks.
- **sklearn LinearRegression Swap**: Replaced heavy `statsmodels` WLS implementation with `scikit-learn` `LinearRegression`.
- **ElasticNetCV Tuning**: Repaired parameter grid and relaxed `HuberRegressor` convergence tolerance to dramatically reduce ensemble fit times.
- Updated devcontainer environments to reflect v2.2.0.

---

## [2.1.0] - Prior Release

### Added
- `CHANGELOG.md` to track version history.
- Dynamic Feature Impact tracking using WLS coefficients and PCA back-projection.

### Changed
- Reorganized dashboard diagnostic cards with concise sub-metrics for uniform heights.

### Fixed
- **ConvergenceWarning**: Resolved `sklearn.linear_model._coordinate_descent` warning by increasing `max_iter` to `10000`, relaxing `tol`, and filtering non-consequential warnings.

---

## [2.0.0] - Prior Release — Major Update

### Added
- Walk-forward expanding-window ensemble regression (Ridge + Huber + OLS) for Fair Value estimation.
- Ornstein-Uhlenbeck (OU) mean-reversion parameter estimation on OOS residuals.
- Kalman-filtered breadth conviction scoring with 95% confidence bands.
- Residual Hurst Exponent to validate mean-reversion empirical properties.
- Swing-based divergences detection using local extrema logic.
- "Apply & Compute" staging system to prevent heavy engine recalculations during feature selection.
- Data staleness warnings.

### Changed
- Transitioned from in-sample baseline metrics to strictly out-of-sample (OOS) validation framework.
- Enhanced application theme with the @thebullishvalue Design System styling.

---

## [1.0.0] - Initial Release

### Added
- Static multi-lookback Z-score banding and fair-value linear models.
