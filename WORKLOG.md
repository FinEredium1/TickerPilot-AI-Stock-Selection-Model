# Work Log

Running record of what was done, what failed, and why choices were made.
Newest phase at the bottom. Kept updated every working session.

---

## Phase 0 — Plan Review & Decisions (2026-06-10)

**Did:** Reviewed `deep_learning_trading_model_handoff.md` + `extra_notes.txt`
against the profitability goal. Found 10 weaknesses; wrote `ROADMAP.md`.

**Key decisions and why:**

| Decision | Why |
|---|---|
| Weekly (5-day) horizon | Daily turnover costs eat the tiny daily edge; weekly has ~5x fewer cost events while predictable effects (momentum, drift) still operate. Monthly rejected: feedback loop too slow to validate. |
| Long-only top-10 | Robinhood can't short; borrow fees and margin complexity not worth it for v1. |
| ~100 liquid large-caps | 10 correlated tech names give no cross-sectional spread to rank. |
| Equal-weight universe benchmark | Beating SPY with 100 large-caps proves nothing; equal-weight universe is the honest bar. |

**Dropped from old plan (with reasons):**
- Historical LLM sentiment backtesting — modern LLMs know the future (lookahead leakage); sentiment moved to forward-only collection (Phase 6).
- "Predict t+1 features with time-series model, feed to LR" — adds error, no new information.
- "Helpful noise" idea — model inaccuracy isn't beneficial; rank correlation is what matters.
- "Alternating pattern" drop penalty — overfitting machine; survives as standard risk-adjusted scoring instead.
- Hackathon framing — user confirmed obsolete.

---

## Phase 1 — Data Infrastructure (2026-06-10)

**Goal:** Clean (date, ticker) OHLCV panel, point-in-time top-100 universe, validation.

### What was tried and what failed

1. **Tried:** downloading market data directly in the Cowork sandbox
   (Yahoo, Stooq, AlphaVantage, Tiingo, Nasdaq Data Link).
   **Failed:** sandbox network is allowlisted — all data APIs return 403.
   **Resolution:** pipeline code written + tested in sandbox with synthetic data;
   actual download runs on user's machine (`python run_phase1.py`).

2. **Tried:** `pip install pyarrow` / `fastparquet` in sandbox to test parquet IO.
   **Failed:** not on the allowlisted package index.
   **Resolution:** tests stub parquet IO with pickle — storage engine doesn't
   affect the logic under test. pyarrow installs fine on the user's machine.

3. **Survivorship bias problem:** original plan's universe (today's winners) would
   inflate backtests. **Resolution:** scraped Wikipedia S&P 500 page (via
   web_fetch, since sandbox couldn't reach it): 503 current members + 109
   removals since 2015. Kept the 69 removed for *market-cap decline / spin-off*
   (still listed, downloadable — these are the "losers" the backtest needs).
   Acquired/delisted names can't be downloaded via yfinance.
   **Accepted residual bias:** large-cap acquisitions usually price at a premium,
   so excluding them *understates* returns — errs in the safe direction. Documented in README.

### Design choices

- **Universe = top 100 by prior-year median dollar volume, reselected annually.**
  Why median not mean: robust to single-day volume spikes. Why prior year only:
  point-in-time — no information from year Y used to pick year Y's universe.
  Why dollar volume not market cap: it's what determines tradability/slippage,
  and it's computable from OHLCV alone (no point-in-time market-cap source needed).
- **min 200 trading days in selection year** — prevents a stock that IPO'd or
  delisted mid-year from entering with unstable stats.
- **Data from 2014** though universe starts 2016 — two trailing years for
  selection stats and later for feature warm-up (200d MA needs history).
- **yfinance as source** — free, good enough to start; upgrade path to
  Tiingo/Polygon documented if validation reveals adjustment errors.
- **Resumable downloader** — yfinance rate-limits; rerun skips completed tickers.
- **Validation split into hard failures vs soft flags** — duplicates/bad prices
  must be fixed; extreme returns and delistings need eyeballing, not auto-fixing
  (a real -40% earnings crash must NOT be "cleaned").

### Synthetic test results (sandbox)

120 fake tickers, 2014-2026, liquidity decreasing by ticker number, 20 tickers
delisted mid-2021, injected duplicate row + fake 2.5x split error. All passed:
duplicate removed; top-100 = the 100 most liquid (95/100 overlap, rest
boundary-noise); delisted tickers never selected after delisting (no lookahead);
split error caught as soft flag; delisting coverage gaps soft-flagged.

### Real-data run results (2026-06-10, user's machine)

- 563/572 downloaded. 9 failures all renames/acquisitions whose successor
  tickers are already in the pool (RTN→RTX, DISH→SATS, FBHS→FBIN, GPS→GAP,
  HFC→DINO, ADS→BFH; JWN went private, CMA acquired). Negligible loss.
- Panel: 1,689,673 rows, 563 tickers, 2014-01-02 to 2026-06-10. 0 hard failures.
- Universe: 100/year selected, 177 unique tickers across 2016-2026 — healthy
  turnover, confirms selection isn't static.

### Spot-check findings (verified against known prices)

- Anchors AAPL/NVDA/MSFT matched exactly → adjustments broadly trustworthy.
- 13 of 14 extreme returns are REAL events (2020-03-09 oil crash, PCG
  bankruptcy, CPRI takeover, LUMN AI rally, etc.) — correctly NOT removed.
- **DHR 2016-07-05 +61% is a Yahoo data error** (botched Fortive spin-off
  adjustment; raw close moved only +3.6%). Fix: `data/raw/manual_exclusions.csv`
  + build_panel nulls those returns. **Rule going forward: multi-day returns
  must be compounded from cleaned ret_1d, never taken as adj_close ratios.**
- CVNA sub-$1 in Dec 2022 is fine: yfinance close is split-adjusted and CVNA
  did a (post-2025) 5:1 split; 0.766×5 = exact actual close. Same explanation
  for NVDA/ENPH/LUMN sub-$1 flags.
- SEE data ends 2026-04 with volume 0 — real delisting (acquired), handled.
- Sub-$1 validation check is cosmetic noise given split-adjusted closes; kept
  but interpreted accordingly.

### Post-run fixes

- Added SPY (status=benchmark) to candidates for Phase 2 beta features and
  benchmarking; select_universe now excludes benchmark tickers (SPY would
  otherwise rank #1 by dollar volume).
- Added manual-exclusions mechanism (see above).

### Status

- [x] Code written and logic-tested
- [x] Real download completed (563 tickers)
- [x] Validation report reviewed — 0 hard failures, all soft flags explained
- [x] Spot-check passed (one data error found and fixed)
- [ ] User to rerun `python run_phase1.py` (picks up SPY + DHR fix, ~1 min)
- **Phase 1 exit: reached pending the rerun**

---

## Phase 2 — Baseline Signal (2026-06-10)

**Goal:** Feature table + walk-forward ridge baseline, honest rank-IC numbers.

### Design choices

- **All price-level features from a per-ticker compounded ret_1d index**, never
  adj_close ratios — so manual exclusions (DHR spin-off fix) propagate into
  momentum/drawdown/52w-high features automatically.
- **Label = close(t+1) to close(t+6) return** — one full day of execution slack
  between signal and entry; avoids the dishonest "trade at the same close you
  measured" assumption.
- **Label and features cross-sectionally z-scored per date, winsorized ±3σ** —
  the model learns ordering, not levels (the one sound idea from extra_notes,
  formalized).
- **Features (10):** mom 5/21/63/126d, vol_21, volume z-score, RSI-14,
  52w-high distance, 63d drawdown, 63d beta to SPY. Sector-relative features
  deferred — no sector data for ex-members yet.
- **Walk-forward:** train 756d, refit every 21d, GAP of 6 days between train
  end and prediction start (no label overlap). Ridge λ picked per window by
  rank IC on last 126d of train (inner validation; test never touched).
  Ridge in closed-form numpy — no sklearn dependency.

### What failed / issues

- pandas `groupby.transform` path bug in z-scoring (Series vs DataFrame) — fixed.
- Sandbox→Windows file sync truncated `build_features.py` mid-test; rewrote
  full file. **If run_phase2 throws SyntaxError, the local file is truncated —
  report back.**

### Leakage audit (synthetic, sandbox)

- **Planted-signal test:** persistent-drift returns (momentum should work)
  → IC +0.018, t-stat +4.5, 56.8% positive days. Pipeline finds real signal. ✓
- **Pure-noise test:** iid returns → IC +0.002, t-stat +0.57, 49.3% positive
  days. No leakage — a leaky pipeline would show positive IC on noise. ✓

### Real-data results (2026-06-10)

- 218,484 feature rows, 145 tickers, predictions 2020-01 to 2026-06 (1,605 days).
- **Mean daily rank IC -0.0052, t-stat -0.82 → no edge from 10 technicals + ridge.**
- Year pattern: 2020-2024 consistently negative (-0.015 to -0.039), 2025-2026
  strongly positive (+0.055 to +0.064). Interpretation: model learns
  momentum-flavored weights, but 5-day horizons in large caps are
  reversal-dominated most years; regime flipped in 2025.
- **Decision: do NOT flip the sign** — classic data snooping; the 2025 flip
  would have killed a sign-flipped strategy. Logged as a rejected idea.
- λ=1000 chosen in ~52% of windows — model wants heavy shrinkage, consistent
  with weak/unstable linear signal.

### Status

- [x] Feature module + walk-forward baseline written
- [x] Leakage audit passed (planted-signal + noise tests)
- [x] Real-data IC: **no signal in baseline** (honest result; pipeline working)
- **Phase 2 exit reached.** Phase 3 (backtest) postponed — pointless at IC≈0.
- [ ] Next: feature-level univariate IC diagnostics (`scripts/feature_ic.py`),
  then a small, pre-registered set of variants (longer horizon, skip-week
  momentum, sector neutralization) — every attempt logged here.

### Feature IC diagnostics (real data, 2026-06-10)

Univariate IC by year (`scripts/feature_ic.py`), 2016 column ignored (~2 days):

- **mom_126: +3.11 t-stat, positive 8/10 years — the one durable signal.**
- vol_21 (+3.35) and beta_63 (+3.12): stable BUT both flipped negative in 2022
  (the down year) → they're beta/risk exposure, not stock-picking alpha.
  "Works in bull markets" ≠ skill. Handle via alpha label, not exclusion.
- mom_5: weak reversal (-1.83). Explains baseline failure: ridge mixed
  6-month momentum with 1-week reversal pulling opposite directions.
- Everything else: sign-flipping noise.

### Pre-registered variants (committed BEFORE seeing results — 2026-06-10)

- **V1 focused:** features [mom_126_skip5 (skip-week momentum), mom_5, vol_21,
  beta_63], 5d label. Rationale: drop the 6 noise features.
- **V2 alpha:** V1 features, label = 5d return − beta_63 × SPY 5d return
  (z-scored). Rationale: strip the bull-market beta free-ride; measure pure
  selection skill.
- **V3 21d horizon:** V1 features, 21d label, GAP=22. Rationale: momentum is
  stronger monthly; 4x lower turnover helps costs.

Commitment: all three results get logged here whatever they show. No sign
flips, no post-hoc variants without a new pre-registration entry.

Smoke test (synthetic planted signal): all variants run clean, V3 strongest
(IC +0.034, t +8.4) as expected for persistent-drift synthetic data. ✓

### Real-data variant results (2026-06-10, top-100 universe)

| Variant | mean IC | t(naive) | verdict |
|---|---|---|---|
| base (11 feats) | -0.0026 | -0.43 | dead |
| v1_focused | +0.0102 | +1.40 | weak, 2025-26 driven |
| v2_alpha | +0.0119 | +1.81 | most consistent signs, but best-of-4 selection + overlapping-label autocorrelation means true significance < 2 |
| v3_21d | +0.0033 | +0.51 | regime whiplash (-0.09 in 2022, +0.18 in 2026) |

**Verdict: no tradeable edge from price-only features in top-100 mega-caps.**
Consistent with priors — most efficiently priced corner of the market.

Methodology fix: report now includes non-overlapping t-stat (daily ICs on
overlapping labels are autocorrelated; naive t overstated ~sqrt(horizon)x).

### Pre-registered test #2 (committed 2026-06-10, before results)

- **Universe top-100 → top-400** (config change; data already downloaded).
  Rationale: cross-sectional anomalies are empirically stronger outside
  mega-caps. Primary metric: V2 (alpha label) non-overlapping t-stat.
  Decision rule: t(non-overlap) >= 2 on V2 → proceed to Phase 3 backtest of
  V2; otherwise price-only technicals are declared tapped out and the
  project pivots to information-driven features (sentiment, Phase 6).
- **Start forward sentiment collection regardless** — needs calendar time.

### Top-400 results (2026-06-10)

- **v2_alpha: mean IC +0.0207, t(naive) +3.43, t(non-overlap) +1.72,
  positive 6/7 years (2022: -0.009).** IC doubled vs top-100 — direction
  theory predicts. base/v1/v3 all flat.
- **Pre-registered rule (t≥2) technically FAILED at 1.72.** Recorded as such.
  Assessment: plausible weak edge — non-overlap estimator is conservative
  (uses 20% of days), truth between 1.72 and inflated 3.43. Not proof.
- **Honest accounting: test-set budget is spent.** 6 configs have now seen
  2020-2026 including the intended holdout. Phase 3 backtest = decision tool
  for whether to paper trade, NOT validation. Only forward results validate.
- Decision (user + Claude): proceed to Phase 3 with V2 scores, expectations
  set at ~1-3%/yr gross selection edge; net-of-cost survival is the question.
  Sentiment collection (Phase 6 prep) to start in parallel.

---

## Phase 3 — Backtest Engine (2026-07-01)

**Goal:** Net-of-cost weekly backtest of V2 scores vs the benchmarks that
matter. This is a decision tool for paper trading, not validation (test-set
budget spent — see Phase 2).

### Built

- `src/backtest/engine.py` — weekly rebalance, long-only equal-weight top-10,
  **top-15 hold buffer** (holdings kept while ranked ≤15; cuts turnover
  without touching the signal). Timing matches the label exactly: score at t,
  trade close of t+1, earn from t+2. Weights drift between rebalances.
  Costs = 7.5bps/side on traded notional (sum|Δw| counts both legs).
  Delistings: missing return = 0 (logged), force-sold next rebalance.
- `src/backtest/metrics.py` — CAGR, vol, Sharpe, maxDD, by-year table.
- `run_phase3.py` — runs V2 net+gross, **naive momentum (mom_126_skip5, same
  engine/costs)** — the must-beat bar — plus equal-weight universe (cost-free)
  and SPY. Outputs backtest_report.txt, backtest_curves.csv,
  backtest_holdings.csv.

### Design choices and why

| Choice | Why |
|---|---|
| Buffer at 15 for top-10 | Rank churn near the cutoff is mostly noise; buffer roughly halves turnover in similar setups. Pre-registered in ROADMAP. |
| Turnover = sum abs weight change vs drifted weights | Charging vs target-only understates; drifted weights are what you actually hold. |
| EW-universe benchmark cost-free | Conservative: makes the bar higher for V2, not lower. |
| Naive momentum uses identical engine | Isolates the ML's contribution — same costs, same buffer, only the score differs. |

### Verified (synthetic data, sandbox)

Six tests, all passed: buffer keep/sell/fill logic; static ranks → drift-only
turnover after first rebalance (max 2.4%); cost = exactly 7.5bps × turnover;
**no-lookahead timing** (magic-ticker test: nothing earned before t+2);
foresight sanity (good scores +165%, inverted −49%); delisting NaNs → 0,
logged, no NaN propagation. Sandbox still can't read parquet (no
pyarrow/fastparquet in allowlist) — real run happens on user's machine.

### Pre-registered decision rule (committed 2026-07-01, before results)

Per ROADMAP go-live bar: proceed to paper trading only if, net of costs,
**v2_net Sharpe > 0.8 AND v2_net beats naive_momentum_net AND beats
ew_universe** over the full period. Anything less → price-only edge declared
not tradeable; pivot to sentiment/information features (Phase 6) while
paper-trading nothing.

*Awaiting real-data run: `python run_phase3.py`.*
*(Superseded 2026-07-06 — see Phase 3.5 below. Do not run the pre-audit code.)*

---

## Phase 3.5 — External Review, Confirmed Bugs, Code Port (2026-07-06)

**What happened:** the `work_so_far` package went to a second AI for review.
It found real bugs, rewrote the pipeline inside the package with 29 regression
tests, and returned a handoff (`work_so_far/work_so_far/04_IMPLEMENTATION_HANDOFF.md`).

### Bugs confirmed in OUR pre-audit code (all verified line-by-line)

1. **Membership filtered before rolling windows** — features/labels bridged
   universe-membership gaps and destroyed new entrants' warm-up history.
2. **Future-label eligibility (lookahead)** — rows without matured forward
   labels were dropped before scoring, so dying/delisting stocks silently left
   the ranking days early. Flatters the backtest.
3. **Unpurged inner validation** — lambda-selection val set overlapped fit
   labels (minor).
4. **EW benchmark** — daily re-equal-weighted with fillna(0), not the declared
   annual buy-and-hold.
5. **Language errors in this log** — "truth between t=1.72 and 3.43" is
   statistically invalid (neither is a bound); "survivorship bias is
   conservative" was unsupportable (missing bankruptcies bias UP).

**Consequence: the Phase 2 result (V2 IC +0.0207, t 1.72) is void.** Bug #2
plausibly inflated it. All prior processed artifacts are pre-fix evidence only.

### Audit of the reviewer's rewrite (this session)

Read all 16 files line-by-line. Verdict: adopted. Quality is high — full-history
features, label-independent eligibility, purged inner CV, fail-closed
missing-return handling, exchange-session scheduling, exact NAV cost accounting,
annual buy-and-hold EW benchmark, HAC active-return stats, all-offset
non-overlap t-stats. Ported into the main repo (config moved to
`configs/default.yaml`; one test updated for that layout). Tests: 28/29 pass in
sandbox — the 1 error is a pyarrow-only sandbox limitation.

Deliberate deviation from the reviewer's doctrine, recorded: their "obtain a
historical security master with verified terminal outcomes" is CRSP-grade and
not free. Our proportionate substitute: every `MissingReturnError` /
coverage hard-failure gets investigated individually; unresolvable terminal
events get explicit scenario bounds (0% / −30% / −100%) reported side by side,
never a silent default. If conclusions differ across scenarios, the data is
declared insufficient.

### PRE-REGISTERED STOP RULE (committed 2026-07-06, BEFORE the corrected rerun)

- The corrected historical run is **diagnostic, not confirmatory** (2020–2026
  is development data; no holdout exists).
- **Close the price-only branch if corrected V2 fails to beat naive momentum
  net of base costs (7.5bps), or is economically negative at 2x costs (15bps),**
  on paired active-return terms (HAC mean-t reported; scenario-worst delisting
  treatment).
- No rescue by changing sign, universe, horizon, top-K, buffer, weekday, or
  risk overlay on the same historical sample.
- Whatever the result, the only confirmatory evidence going forward is a frozen
  forward/paper cohort (~26 weeks minimum to a futility read).
- Cost sensitivity grid fixed now: 5 / 7.5 / 15 / 25 bps per side.

*Next: user reruns phases 1→3 locally; expect validation hard-failures for
delisted universe members — investigate each, do not relax the gate.*

### Corrected-rerun data repairs & known gaps (2026-07-07, ongoing)

- **SPY.parquet 2026-06-10**: truncated vendor row (OHL + volume present,
  close/adj_close NaN) written by the pre-audit downloader. Repair: dropped the
  single row; refresher re-fetched it with overlap. Detected by the new
  downloader's fail-closed existing-file validation — working as intended.
- **9 ex-members with no local history at all** (ADS, CMA, DISH, FBHS, GPS,
  HBI, HFC, JWN, RTN): Yahoo no longer serves them. They never enter panel or
  universe. This is the documented residual survivorship hole; direction of
  bias unknown.
- **SEE**: history ends 2026-03-26 (delisted/acquired 2026). Expected to
  resurface as a 2026 coverage hard-failure and possible MissingReturnError.
  To be resolved with an explicit terminal event, not a silent default.
  (Update: Phase 1 validation passed with 0 hard failures — SEE was not in the
  2026 selected universe. 19 soft flags pending eyeball review.)

- **FISV 2025-11-12 (first MissingReturnError, raised by the EW benchmark):**
  Fiserv transferred NYSE → Nasdaq on 2025-11-11 (ticker FI → FISV); Yahoo's
  stitched series permanently drops the 2025-11-12 session though the stock
  traded normally (~$64). NOT a terminal event — a vendor gap. Yahoo lacks
  the bar even in targeted short-range queries; Stooq denied access. Second
  source used: **Robinhood daily historicals** (via connector, 2026-07-07) —
  its closes on 2025-11-10/11/13 match Yahoo's to the cent. Repair:
  `scripts/repair_fisv_20251112.py` inserts the one verified bar (close
  64.38, vol 6.24M), aborting unless 3 neighbor closes agree within 0.5% and
  no adjustment factor is active (close == adj_close nearby; FISV pays no
  dividend). Logged in download_provenance.csv as `manual_row_insert`.

### Corrected Phase 2 results (2026-07-07)

Pipeline: fixed full-history features, label-independent eligibility, purged
inner CV. Period extends to 2019 (entrants' warm-up no longer destroyed).
1,055,748 feature rows; 2,400 prediction-only (unlabeled) rows retained.

| Variant | mean IC | t(naive) | t(non-overlap) median [range] | %IC>0 |
|---|---|---|---|---|
| base (11 feats) | +0.0050 | +0.99 | +0.39 [+0.13, +0.72] | 50.4% |
| v1_focused | +0.0064 | +1.12 | +0.59 [+0.21, +0.65] | 50.3% |
| **v2_alpha** | **+0.0243** | **+4.45** | **+2.08 [+1.49, +2.32]** | **54.8%** |
| v3_21d | +0.0056 | +1.02 | +0.21 [−0.18, +1.23] | 49.9% |

Read: **the V2 signal survived the leak removal and marginally strengthened**
(+0.0207 → +0.0243; the leaks were evidently not the source of the edge).
Positive 7 of 8 years (2022: −0.010); 2019, a year the old pipeline never
evaluated, is the strongest (+0.064). base/v1/v3 remain dead — the edge is
specific to the beta-stripped label, not a generic artifact.

Caveats held: development data, ~9+ configs have seen this history, alpha-label
IC ≠ long-only monetization. No gate is claimed passed. Decision rides solely
on Phase 3's pre-registered paired-active-return stop rule.

### Corrected Phase 3 backtest — VERDICT: STOP RULE TRIGGERED (2026-07-07)

Period 2019-01-15 to 2026-07-02, 1876 sessions, FISV repair applied.

| Series | CAGR | Sharpe | MaxDD |
|---|---|---|---|
| v2_net | +10.7% | 0.55 | −41.6% |
| v2_gross | +15.2% | 0.72 | −37.0% |
| naive_momentum_net | +49.1% | 1.30 | −36.8% |
| ew_universe_buy_hold | +16.6% | 0.87 | −38.4% |
| spy_buy_hold | +16.9% | 0.90 | −33.7% |

Paired diagnostics: v2_net vs naive momentum **−33.4%/yr active, HAC t −2.98**;
v2_net vs EW −4.4%/yr, HAC t −0.64. v2 turnover **103.8%/rebalance** (near-full
book replacement weekly), 52x NAV/yr, terminal cost drag 72%.

**Pre-registered rule outcome: V2 fails to beat naive momentum at base costs —
decisively. The price-only V2 branch is CLOSED.** The 2x-cost clause is moot.
No rescue by re-tuning universe/horizon/top-K/buffer/label on this sample.

**Post-mortem (why a real IC didn't monetize):**
1. **Alpha-label/long-only disconnect confirmed** — exactly the reviewer's Q3.
   V2 ranks beta-stripped returns well (IC +0.024) but a long-only raw-return
   book cannot harvest it: even GROSS, V2 (Sharpe 0.72) loses to plain EW
   (0.87). The signal exists; this portfolio construction can't monetize it.
2. **Rank churn**: ~104% turnover per weekly rebalance means the top-10 by
   alpha-score is almost entirely new names each week (the buffer barely
   engages). Cost drag ~7.7%/yr against a 1–3%/yr expected edge.
3. Note: naive momentum's spectacular 49% CAGR is itself development-data
   hindsight on a momentum-friendly period (2020, 2024–26), concentrated
   top-10, not a validated strategy. It served its purpose as the bar.

**Consequences (per plan):** price-only model development stops. The platform,
data spine, and test suite are kept. Next: forward-only sentiment collection
(Phase 6 prep). Any momentum strategy would be a NEW pre-registered forward
cohort, not a rescue of this one.

---

## Phase 3.6 — Round-2 Audit Response: Corrections to OUR Record (2026-07-07)

The reviewer audited the round-2 package (`work_so_far/work_so_far/
06_ROUND2_AUDIT_RESPONSE.md`). **Verdict upheld: V2 branch stays closed; no
engine defect found; ledger reconciles to ~1e-12.** But several of OUR claims
in the Phase 3 verdict entry above were wrong and are corrected here:

1. **Turnover misread (mine).** 103.8% turnover is TWO-SIDED; full replacement
   of 10 names ≈ 200%. Actual churn ≈ 5.2 of 10 names replaced per week, 4.8
   retained. "Near-full book replacement" above is wrong. Refit boundaries
   contribute modestly (109.8% vs 102.0% within-fit).
2. **Cost arithmetic (mine).** Annual cost load ≈ 3.92%/yr, not ~7.7%. The
   "72% terminal drag" is 72.43 percentage POINTS of terminal return; costs
   reduced gross terminal wealth by 25.3%. Corrected cost grid: 5bps→12.2%
   CAGR, 7.5→10.7%, 15→6.5%, 25→1.0%. **The 15bps-negative stop-rule limb did
   NOT fire.** Closure rests on losing to momentum, Sharpe < 0.8, and losing
   to EW — all still true.
3. **"Even gross loses to EW decisively" overstated (mine).** Arithmetic gross
   active vs cost-free EW ≈ −0.47%/yr, HAC t −0.07: essentially NO gross
   active edge (the CAGR gap is mostly volatility drag). Costs turned a
   non-edge into material net underperformance.
4. **Reclassifications accepted:** "the IC is real" → *unvalidated
   residual-ranking hypothesis whose first portfolio implementation failed*
   (9+ adaptive configs, no holdout). "Leaks weren't the source" → too causal
   (eligibility and evaluation period changed together). "Price-only branch
   closed" → *adaptive price-model development closed; one pre-existing
   benchmark (momentum) may be monitored prospectively as a post-selection
   forward hypothesis* — 104 weekly outcomes minimum, 156 preferred, before
   any capital.
5. **Incomplete post-mortem:** whole-universe IC ≠ profitable top-10 tail
   (relationship may live mid-ranking or be unstable in the extremes); no
   turnover objective in the model; sector/beta concentration unconstrained.
6. **New defects flagged, not yet addressed:** (a) validation soft flags were
   never dispositioned — same-day extremes CRWD −76%, DD +189%, KLAC −90%
   require corporate-action review; (b) rolling windows count observed rows,
   not exchange sessions; (c) manual-exclusion NaN→0 in feature compounding is
   an unstated flat-return assumption; (d) incremental Yahoo refresh can
   splice inconsistent adjustment factors; (e) the 9 missing ex-members
   "never entering the universe" is circular (no price file ⇒ no entry); (f)
   pre-registrations need an immutable commit/hash ledger, not this editable
   file — adopted going forward (git tag or hash-chained ledger).
7. **Reviewer's stopping assessment, recorded verbatim in spirit:** ~2%
   (range 0.5–5%) subjective probability of durable, meaningful after-tax
   alpha. Index funds remain the default for real wealth; continue only as a
   time-boxed research/learning project with capital excluded. Stop
   conditions include: two frozen forward cohorts failing their gates, or any
   new historical search after a declared closure.
8. **Required before any new capital or historical claims:** preserve data/
   with hashes + run manifest; disposition every soft flag machine-readably;
   reindex to a canonical exchange calendar; archive holdings, coefficients,
   provenance, and hashes with every run; start the immutable sentiment
   archive immediately if continuing (full field spec in the audit response).

Incidental: `src/utils/common.py` was found truncated in the repo (trailing
`return ticker.replace` without arguments — returns a method, would break the
next download run); restored from the package copy. Cause unknown; another
argument for hashing artifacts.

---

## Phase 4 — external_v1 Branch Opened (2026-07-07)

Owner decision: proceed with the reviewer's external-information plan as a
NEW branch (not a reopening of price-only). Full plan: `EXTERNAL_V1_PLAN.md`.

**Decisions locked by owner before any build:**
- Horizon: **21-day beta-stripped label** (filing signals are slow; monthly
  cadence cuts the turnover drag that killed V2). No horizon shopping.
- Parallel tracks started: forward collectors (GDELT/Wikipedia/jobs) AND the
  momentum shadow cohort (post-selection forward hypothesis, paper-only,
  ≥104 weekly outcomes before capital).
- Four pre-declared families: XBRL fundamentals (6), Form 4 insider (3),
  filing events (3+13D), FINRA positioning (4). One block-ablation each.
- Budget $0. Model/universe/calendar/costs unchanged from the frozen stack.
- Pre-registration will be an immutable git tag + hashes at the Stage 2
  gate (adopting reviewer finding #10); the reviewer AI audits the frozen
  spec BEFORE results this time.

Stage 0 (sparse-aware feature builder, exchange-calendar reindexing,
soft-flag dispositions) is the prerequisite for everything and starts first.

### Reviewer feature disposition ADOPTED (2026-07-18)

FEATURES.md was sent for review; the reviewer returned a full disposition
(now merged into FEATURES.md §4–10) and it is adopted without reservation:

- **F4 FINRA removed** (incoherent family; flow ≠ positions; history too
  short for our 756-session training window until ~mid-2024).
- **F5 13F institutional positioning added** in its slot (Kirk JAAF 2026;
  Chen-Hong-Stein JFE 2002; 6 exact features; SEC structured data 2013Q2+;
  conservative 45-day common-snapshot clock).
- **F2's non-10b5-1 feature was invalid** — the checkbox only became
  mandatory 2023-04-01, so historical blanks are meaningless. We would have
  shipped a silently regime-dependent feature. Replaced with the
  routine/opportunistic owner classification (CMP 2012).
- F1 rewritten to accession-level formulas (adds gross profitability per
  Novy-Marx; drops taxonomy-dependent debt growth); F3 reduced to 4 exact
  signed events behind label-blind coverage gates.
- Protocol locked: monthly primary implementation; paired net active return
  vs focused-4 as primary estimand (IC demoted to diagnostic); α split
  0.025 primary / 0.025 Romano-Wolf across 4 add-ons; ≤2 efficacy looks;
  rank-tilt portfolio with ≤4x gross-traded-notional cap; Stage 2 blocked on
  the §10 PIT audit checklist. Filing text and PEAD explicitly parked with
  literature-based reasons (large-cap null results; F1 overlap).

Effective sample note: F5 constrains external_v1's common history to 2013Q2+
(structured 13F data); with the 756-session training window, predictions
remain ~2016+ — unchanged from the current evaluation window in practice.

EXTERNAL_V1_PLAN.md Revision 1 records the supersession. Next concrete step
is unchanged: Stage 0 feature-builder rework, now to the §10 audit standard.

### Stage 0 — first installment built and tested (2026-07-18)

New modules, all synthetic-tested (14 new tests, all green; prior suites
unaffected):

- `src/features/calendar_utils.py` — canonical SPY session calendar;
  per-ticker reindexing with `observed` flags (lifespan-bounded, so pre-IPO /
  post-delisting absence is not a "gap"); `valid_window_mask` marks a rolling
  window valid ONLY if every session it spans was observed — fixes the
  observed-row-counting defect (reviewer round-2 P1); per-ticker coverage
  report for the §10 audit.
- `src/external/state.py` — sparse point-in-time carry-forward: acceptance
  timestamp → first session STRICTLY after (weekend/after-close
  deterministic); carried values with `<col>_age` session counters;
  staleness cutoff → NaN; amendments take effect on their own acceptance
  and never rewrite history; same-day double-filings: last accepted wins.
  NaN = unknown; explicit zero = confirmed no event (frozen semantics).
- `src/external/scaling.py` — expanding-training-window robust scaling
  (median/MAD) for sparse indicators; degenerate near-constant indicators
  are centered, never divided by ~zero; NaN passes through (§10.7).
- `src/utils/manifest.py` — SHA-256 run manifests: inputs, outputs, config,
  and a whole-src-tree digest per run (§10.9). MISSING files recorded, not
  skipped.
- `scripts/disposition_soft_flags.py` — parses validation soft flags,
  classifies each extreme return via raw-vs-adjusted comparison + fresh
  vendor re-download: ADJUSTMENT_ARTIFACT (→ manual_exclusions via
  --apply), GENUINE_MOVE, VENDOR_ERROR, NEEDS_REVIEW. Writes
  data/raw/soft_flag_dispositions.csv + a manifest. To be RUN BY OWNER
  (needs panel + network).

Incident note: the file-truncation gremlin recurred — two freshly written
files appeared truncated (manifest.py mid-block; the test file mid-token).
Both detected by syntax/test checks and repaired; all 7 new/critical files
now verify clean. Owner should run the full suite locally before trusting
any artifact; this is precisely why manifests now hash the src tree.

Stage 0 remaining: integrate calendar validity into build_features (baseline
re-derivation under audit rules), owner runs the disposition script, then
Stage 1 ingestion spines (F2 Form 4 first).

### Soft flags DISPOSITIONED (2026-07-18) — 43/43 tests pass locally

`scripts/disposition_soft_flags.py` classified all 16 extreme-return flags
(data/raw/soft_flag_dispositions.csv, manifest written):

- **13 GENUINE_MOVE** — verified by fresh vendor re-download or documented
  event: AMD +52% (2016 licensing/earnings), APA/OXY/TRGP −52/−52/−53%
  (2020-03-09 oil crash), BLDR +68% (2015 ProBuild), CPRI +56% (2023
  Tapestry bid), CVNA +56%, GL −53% (2024 short report), HOOD +50% (2021),
  LUMN +93% (2024 AI deals), PCG −52%/+75% (2019 bankruptcy whipsaw),
  SATS +70% (2025-08-26 EchoStar→AT&T $23B spectrum 8-K; confirmed via SEC
  filing after Yahoo/broker range quirks). No action; real history retained.
- **3 VENDOR_ERROR, all on 2026-05-27** — CRWD stored −76.0% (fresh −3.9%),
  DD stored +189.1% (fresh −3.6%), KLAC stored −90.3% (fresh −2.7%). One
  corrupted vendor snapshot day inside the evaluation window; contaminated
  the closed-branch backtest marginally and MUST be fixed before external_v1
  touches the panel. Action: delete the 3 price files, re-download, rebuild
  panel, rerun validation + disposition to confirm clean.
- **0 ADJUSTMENT_ARTIFACT** — no new manual exclusions needed; the DHR case
  remains the only one.

Follow-up (same day): owner re-downloaded CRWD/DD/KLAC — the corrupted
2026-05-27 rows are gone (soft flags 18 → 15, all three absent from the new
disposition run). SATS re-annotated GENUINE_MOVE with the 8-K evidence.

### Vendor-unavailable skip list (2026-07-18)

Owner asked to drop the ~10 perpetually failing tickers from the candidate
pool. DECISION: keep them registered (deleting them would make the
survivorship hole invisible — reviewer round-2 finding #1 says their absence
is already circular), but stop wasting network attempts:

- New `data/raw/vendor_unavailable.csv` (ticker, reason, note,
  verified_date): the 9 Yahoo-purged ex-members + SEE (delisted; local
  history through 2026-03-26 preserved).
- `download_prices.py`: tickers on the list with non-required-fresh statuses
  get action `skipped_vendor_unavailable` — no fetch, local file (if any)
  preserved, provenance row still written. A wrongly listed ACTIVE ticker
  (required-fresh status) still fails loudly; the list cannot silence real
  problems. SATS not listed — it trades normally.
- candidates.csv unchanged at 573 rows. The register records what we wanted,
  the skip list records what the vendor can't give us, and the two are
  auditable separately.

### Stage 0 COMPLETE — calendar validity wired into build_features (2026-07-18)

`build_feature_table` now aligns every ticker to the SPY session calendar
before any rolling computation:

- `_TRAILING_SESSIONS` map (frozen): sessions each feature's window must have
  observed (conservative w+1 convention; mom_126_skip5 and dist_52w_high use
  their full spans). `_FORWARD_SESSIONS`: labels at t require sessions
  t+1..t+span observed.
- `_apply_session_validity` NaNs any feature/label spanning an unobserved
  session; the unobserved rows themselves are dropped (no price, nothing to
  trade). The 0%-fill price-index gap-bridging defect (reviewer round-2 P1)
  is dead: integration test proves a single missing session invalidates
  every spanning window and forward label for that ticker only, while
  complete tickers' row sets are untouched.
- Tests: 2 new integration tests (tests/test_calendar_features.py) + all
  prior suites green (45 total on owner machine expected).

Note for the record: the corrected baseline features (focused-4) are hereby
RE-DERIVED under these audit rules for external_v1's baseline. This is a
correctness re-derivation mandated before the freeze, not a tuning change;
no model/variant results have been generated under the new builder yet.

Sandbox note: the file-sync gremlin struck twice more (an Edit landed as a
chimera missing a function def; stale bytecode executed old test logic).
Established procedure now: critical writes go through bash, every module
syntax-verified and mtime-bumped before test runs. Owner-side verification
remains the gate.

**Stage 0 exit gate: MET — owner confirmed 45/45 tests locally (2026-07-18).**

---

## Phase 4, Stage 1 — F2 Form 4 ingestion spine built (2026-07-18)

`src/external/edgar_form4.py` + `tests/test_form4_spine.py` (4 tests green;
synthetic ZIP fixtures, no network).

Source verified against sec.gov before building: quarterly Insider
Transactions Data Sets, 2006Q1–2026Q2, two URL prefixes (path changed in
2026), AFF10B5ONE present only in 2023+ sets — consistent with the
reviewer's 10b5-1 checkbox finding.

Frozen spine semantics:
- Qualifying purchases = NONDERIV_TRANS with TRANS_CODE "P", acquired 'A',
  exact positive shares AND price. Sales, derivatives, Form 3/5 excluded.
- Availability clock: EDGAR FILING_DATE embodies the 5:30pm ET acceptance
  cutoff, so state.py's "first session strictly after" is never optimistic.
- 4/A amendments kept + flagged, never merged; dedup frozen at Stage 2.
- aff_10b5_one carried for the forward era only; never a historical feature.
- Symbol matching handles the EDGAR '-' vs register '.' convention;
  unmatched issuers counted per quarter in form4_provenance.csv, not
  silently dropped. ZIPs immutable once downloaded, SHA-256 in provenance,
  manifest per run. Config: external.form4_start_year (default 2009 — gives
  the 3-year owner-classification warm-up before the 2013Q2 common sample).

To run on owner machine (~70 quarterly ZIPs, ~700MB, one-time):
`python -m src.external.edgar_form4`

Next in Stage 1: F5 13F spine (biggest), F3 filing events, F1 XBRL; Track A
collectors + Track B momentum ledger still to stand up.

### F2 spine REAL-DATA RUN complete (2026-07-18, owner machine)

70 quarterly ZIPs ingested (2009Q1–2026Q2; 2026Q3 not yet published):
**37,618 qualifying purchase events, 548/573 register tickers,
2009-01-02 → 2026-06-30.** form4_events.parquet + provenance + manifest.

Face validity: event counts spike exactly where insider-buying theory says —
2020Q1 (1,359; COVID crash), 2021–2022 drawdown quarters (1,000+). The
25–50k "unmatched symbols"/quarter are the rest of the US market (issuers
outside our register) — expected, recorded per quarter in provenance.
25 tickers with zero events include the 9 vendor-dead names.

Cosmetic: FILING_DATE parses via dateutil fallback (SEC uses DD-MON-YYYY);
warning noisy but parsing verified exact (fail-closed on any NaT).

**Known-answer test PASSED:** Dimon's famous 2016-02-11 JPM purchase appears
exactly — four lots (45k+330k+40k+85k = 500,000 shares) at $53.13–53.30,
~$26.6M, owner CIK 1195345. The spine reproduces documented reality.
Yearly distribution also sane (2020/2021/2022 insider-buying spikes).

### F5 spine BUILT: CUSIP bridge + 13F ingester (2026-07-18)

13F filings identify securities by CUSIP; two new modules (8 tests green):

- `src/external/cusip_bridge.py` — effective-dated CUSIP↔ticker bridge from
  SEC fails-to-deliver half-month files (free, CUSIP+SYMBOL+date; liquid
  names virtually always present). Per-(cusip,ticker) first/last-seen
  ranges; overlapping ticker eras for one CUSIP flagged `ambiguous_overlap`
  and lookup FAILS LOUDLY on ambiguity. 45-day slack for half-month
  granularity. Run: `python -m src.external.cusip_bridge` (ftd_start_year
  default 2012; ~350 small files).
- `src/external/edgar_13f.py` — ingests all Form 13F Data Sets across BOTH
  naming eras (2013q2..2023q4 quarterly + 2024+ month-window files; catalog
  generator tested against the real names incl. leap-Feb). Keeps 13F-HR and
  13F-HR/A only (notices out); common shares only (SSHPRNAMTTYPE=SH, blank
  PUTCALL); sums split discretion rows per (accession,cusip); computes each
  register position's value percentile rank within the manager's FULL
  portfolio (S5.2 conviction ingredient) before discarding non-register
  rows; VALUE stored as-filed with the units caveat ($k pre-2023);
  amendments flagged on their own filing dates. Unmapped CUSIPs counted per
  file. Run AFTER the bridge: `python -m src.external.edgar_13f`
  (~2.5GB of ZIPs one-time; largest download of the project).

Deferred to Stage 2 (frozen there, per plan): amendment dedup rule, the
common-snapshot 45-day cutoff for M_q manager universes, and the six F5
feature formulas themselves.

### F3 spine BUILT: EDGAR filing events (2026-07-18)

`src/external/edgar_events.py` + 4 tests (synthetic fixtures):

- **Ticker→CIK bridge derived from our own Form 4 spine** (issuer_cik on
  every event; covers the 548 tickers incl. delisted names). A ticker with
  MULTIPLE CIKs fails loudly — identifier drift is resolved by hand.
- **Filer-side events via data.sec.gov submissions API** (incl. paginated
  history): 8-K/8-K/A item extraction with EXACT acceptanceDateTime.
  Frozen set: item_402; distress_2.04/2.05/2.06/3.01 (one event per
  accession/item); nt_filing (NT 10-K / NT 10-Q). Item 2.02 (earnings)
  correctly ignored. Misaligned JSON arrays fail closed.
- **Subject-side initial SC 13D** via the issuer's EDGAR atom feed
  (paginated); 13D/A amendments excluded; filing-date clocked (+1 session
  convention; acceptance datetime unavailable subject-side).
- Per-issuer failures recorded to filing_events_failures.csv, never
  swallowed. SEC fair-access pacing (~0.12s between requests; full run
  ~550 issuers ≈ 10–20 min).

Run order on owner machine (bridge before 13F; events anytime after Form 4):
1. `python -m src.external.cusip_bridge`   (~350 small FTD files)
2. `python -m src.external.edgar_13f`      (~2.5GB, the big one)
3. `python -m src.external.edgar_events`   (~15 min of API calls)

Session tally (2026-07-18): Stage 0 closed (45 tests), F2 spine built + run
+ known-answer verified (Dimon), F5 spine built (bridge + ingester), F3
spine built. Test suite now 53. REMAINING before Stage 2 gate: F1 XBRL
spine (hardest: accession-keyed companyfacts, YTD→standalone quarters, tag
fallbacks), Track A forward collectors, Track B momentum shadow ledger,
then the Stage 2 freeze + pre-results reviewer audit.

### First real-data run of bridge/events spines: two fixes (2026-07-18)

Owner's first run surfaced two defects, both fixed + retested (55 tests):

1. **cnsfails202205b.zip has no .txt member** — some SEC FTD archives ship
   the data file without an extension. Fix: single-member archives accepted
   regardless of extension; per-file failures now RECORDED in the manifest
   and skipped (a one-half-month gap is covered by the lookup slack) instead
   of killing the run 96 files in.
2. **Multi-CIK tickers are real, not resolvable "by hand"** — ~10+ register
   tickers (A, APA, APO, AVGO, AXP, BG, CB, CEG, ...) carry multiple issuer
   CIKs in Form 4 data: reorg successor entities (Broadcom Ltd→Inc, ACE→
   Chubb, Bunge re-domiciliations) plus filer-typed symbol junk. Hard-fail
   replaced with a FROZEN evidence rule: a (ticker,CIK) pair survives with
   ≥3 events AND ≥5% of the ticker's events (each ticker keeps at least its
   best-evidenced CIK); filings unioned across surviving CIKs, deduped by
   accession; discards logged to data/external/cik_bridge_discards.csv.
   Documented BEFORE any label/return data has touched external features —
   this is data plumbing, not tuning.

### Real-data runs COMPLETE for F5 + F3 spines (2026-07-19, owner machine)

- **13F:** 26,176,125 manager-position rows, 570/573 tickers, 11,821
  managers, all 55 data-set files ingested. ANOMALY LOGGED: PERIODOFREPORT
  values back to 1987-03-31 — filer typos in as-filed data. Disposition: a
  frozen period-validity filter (2013Q2 ≤ period ≤ filing_date) at Stage 2;
  affected rows counted then, never silently dropped now.
- **CIK bridge:** 548 tickers; 25 with successor CIKs; 24 low-evidence
  pairs discarded (cik_bridge_discards.csv) — matches the reorg/typo model.
- **Filing events:** 4,526 events / 506 tickers. Distribution sane:
  sc13d 1,847; distress 2.05/2.06/3.01/2.04 = 1,046/558/337/203;
  nt_filing 374; item_402 161 (restatements rare in large caps ✓).
  1 issuer failure pending inspection (filing_events_failures.csv).
- CUSIP bridge completed (13F mapping coverage 570/573 implies success);
  ambiguous-CUSIP count to be read from its manifest.

Stage 1 remaining: F1 XBRL spine only. Then Tracks A/B, then Stage 2 gate.

### CIK bridge audit finding + fix (2026-07-19, still pre-label plumbing)

Discard audit caught one WRONG discard: TPL's pre-2021 trust CIK
0000097517 (515 Form 4 events, 4.5% share) was dropped by the AND rule
because Horizon Kinetics' near-daily filings under the successor CIK
dilute the share ratio. The trust era overlaps the 2019–2021 window, so
the discard would have created a silent PIT gap in TPL filing history.
Fix: absolute-evidence override in `cik_bridge_from_form4` — a pair with
>= 50 events survives regardless of share. Typos (1–2 events) still die;
remaining 23 discards verified sane (typos, or predecessors inactive
pre-2019: old Merck CIK 64978, old Chubb Corp 20171). New unit test (TPL
pattern); events suite 6/6 green.

Other run-audit results: cusip bridge manifest clean (208 halfmonths
ingested, 142 not published, 0 failed); 13F provenance row counts
consistent across all 55 files; the single filing-events failure is FAST
(transient dropped connection — rerun recovers it).

NEW `scripts/verify_stage1.py` (read-only): Berkshire AAPL 2023Q4
known-answer test (~905.56M sh, CIK 1067983), 13F period-typo counts,
bridge ambiguous-overlap listing, TPL pre-2021 coverage, event totals.

ACTION (owner): rerun `python -m src.external.edgar_events` (picks up
TPL predecessor + FAST), then `python scripts/verify_stage1.py`.

### Stage 1 verification PASSED (2026-07-19, owner machine)

`edgar_events` rerun with the bridge fix + `scripts/verify_stage1.py`
(logs/edgar_events.log, logs/verify_stage1.log):

- **Known-answer test EXACT: Berkshire Hathaway AAPL 2023Q4 =
  905,560,000 shares**, matching the public 13F-HR record to the share.
  The 26.2M-row 13F ingestion is plumbing-verified.
- Events: 4,535 events / 506 tickers, **0 failures** (FAST recovered;
  TPL trust-CIK era restored: 9 pre-2021 events, was 0).
- CUSIP bridge: **0 ambiguous-overlap pairs** — the Stage 2 ambiguity
  gate is clear as of this data vintage (re-check at freeze).
- 13F period typos: 56,381 rows pre-2013 (0.2%), 0 rows period>filed;
  excluded by the frozen Stage 2 validity filter, counted not deleted.

F2/F3/F5 spines are now all built, tested, run, and verified.
Stage 1 remaining: F1 XBRL fundamentals spine (recipe in HANDOFF.md).

### F1 XBRL fundamentals spine BUILT (2026-07-19, sandbox-tested)

`src/external/edgar_xbrl.py` per the HANDOFF.md recipe:

- Source: SEC Financial Statement Data Sets quarterly ZIPs (2009Q2+),
  three URL prefixes tried (mirrors the hosting moves seen on the
  insider sets). Raw ZIPs immutable under data/external/raw/xbrl/.
- sub.txt: 10-K/10-Q + /A only; exact `accepted` datetime (date-only
  vintages tolerated); amendments kept + flagged (`is_amendment`,
  `prevrpt`); unparseable acceptance fails closed.
- num.txt: FROZEN_TAG_GROUPS only (revenue ×6 fallbacks,
  operating_income, cfo ×2, net_income ×2, assets, gross_profit,
  shares_outstanding ×3 incl. dei cover-page count) — fallback ORDER
  is part of the Stage 2 spec; spine stores every matching tag.
  coreg must be blank; uom ∈ {USD, shares}; qtrs 0–4; cross-taxonomy
  duplicate keys resolve to newest version deterministically.
- CIK→ticker mapping REUSES `cik_bridge_from_form4` (single source of
  truth, incl. the ≥50-event absolute override). Multi-ticker CIKs emit
  one row per ticker, counted in stats.
- `standalone_from_ytd` helper (direct qtrs=1 preferred; YTD(k)−YTD(k−1)
  with a 60–120-day anchor window; Q4 = annual − 9-mo YTD; missing
  anchor → NOT emitted). Unit-tested incl. sum-back-to-FY; APPLIED at
  Stage 2, not in spine output — the spine stays raw facts only.
- Output: xbrl_facts.parquet (long: ticker, cik, accession, form, fy/fp,
  period_end, accepted, flags, concept, tag, qtrs, uom, value) +
  provenance CSV + manifest (frozen tag groups recorded in manifest).
- tests/test_xbrl_spine.py: 8 tests (filtering/dedup/flags, multi-ticker
  CIK, fail-closed acceptance, 5 YTD-derivation cases). External+Stage 0
  suites 36/36 green in sandbox.
- NEW scripts/verify_xbrl.py: known-answer AAPL FY2023 10-K (revenue
  $383,285M, assets $352,583M), acceptance-timestamp sanity, per-concept
  ticker coverage (revenue/assets ≥450 gate; gross_profit expectedly
  thinner for banks/insurers).

Owner run pending (~4–7 GB of quarterly ZIPs, likely 1–2h first time).

**First-run fix (2026-07-19):** 2009-era sub.txt acceptance strings carry
a fractional second ("2009-04-15 16:44:00.0") → parse chain is now three
explicit formats (with-fraction, without, date-only), still fail-closed
on anything else. New unit test; suite 9/9. Real-data smoke test on the
owner's already-downloaded 2009q2.zip: CSX Q1-2009 revenue $2.247B ✓,
ADBE fiscal-May quarters with qtrs=1/2 durations ✓, tag fallbacks
(Revenues + SalesRevenue*Net) captured side-by-side ✓. Note: 2009q2 has
only 22 XBRL submissions total — the voluntary-filer era; coverage
becomes broad 2010–2011 as the SEC mandate phased in (expected, matches
the plan's "SEC coverage too thin before ~2012" risk note).

**Second-run fix (2026-07-19) — dimensional-fact leak, caught by the
known-answer test.** First full run: 795,067 rows, 547 tickers, assets ✓
but AAPL FY2023 revenue read $172,153M ≠ $383,285M. Root cause: contrary
to the module's original docstring, num.txt DOES contain dimensional
facts (a `segments` column, e.g. "Geographical=OtherCountries;"), and a
segment member sharing the (tag, ddate, qtrs, uom) key shadowed the
consolidated row through the version-dedup. Fix: rows must have blank
`segments` (in addition to blank coreg); vintages predating the column
are treated as consolidated-only (column optional, others still
fail-closed). Two new tests (segment exclusion incl. the exact Apple
pattern; missing-column tolerance); suite 11/11. Real-data check on
cached 2023q4.zip: exactly one AAPL revenue row, $383.285B ✓. This is
precisely why every spine gets a known-answer test before any feature
touches it. Owner rerun pending (zips cached — CPU-only, ~15–25 min).

### STAGE 1 COMPLETE (2026-07-19) — all four spines verified

F1 rerun PASSED all checks (logs/verify_xbrl.log): AAPL FY2023 revenue
$383,285M exact ✓, assets $352,583M exact ✓; 746,341 consolidated fact
rows (~49k dimensional rows correctly removed vs the leaky first run),
547 tickers, 33,611 accessions, 8,683 amendment rows, acceptance
2009-04-15 → 2026-03-31. Coverage: assets/cfo/net_income 547,
revenue 535, shares 521, operating_income 432, gross_profit 229
(banks/insurers don't report GrossProfit — the label-blind coverage
gates at Stage 2 handle this by design).

All four external_v1 ingestion spines (F1 XBRL, F2 Form 4, F3 events,
F5 13F + CUSIP bridge) are now built, unit-tested (63-test suite),
run on real data, and verified against public known answers (Dimon JPM
Form 4; Berkshire AAPL 13F; Apple FY2023 10-K). No label or return data
has touched any external feature. Next per HANDOFF.md: Track B momentum
shadow ledger, Track A collectors, §10 PIT audit, Stage 2 freeze.

### Git repository initialized (2026-07-24) — Stage 2 prerequisite

Audit finding at session start: **the project was never under version
control** (no .git), yet EXTERNAL_V1_PLAN.md ground rule 1 (reviewer
round-2 finding #10) requires the frozen spec to be committed under an
immutable git tag because "editable markdown alone no longer counts."
Stage 2 could not have been satisfied as written.

`git init` + `.gitignore` + first commit `54281c9` "Stage 1 complete:
Stage 0 infra + four external_v1 SEC ingestion spines" — 78 files,
14,596 lines, captured at the last pre-registration-neutral state (no
label/return data has touched external features). Ignored: `*.parquet`,
`data/raw/prices/`, `data/external/raw/` (9.6 GB of SEC archives),
`.venv/`, `work_so_far/` (rebuilt per reviewer round). Committed
instead: all code/tests/docs, `data/manifests/*.json` (SHA-256 of every
artifact), provenance CSVs, candidates/exclusions/vendor-skip lists,
universe.csv. Note: `work_so_far/` no longer exists on disk — it must be
rebuilt from committed sources for reviewer round 3.

### Track B BUILT: momentum shadow ledger (2026-07-24)

`src/shadow/momentum_ledger.py` + `tests/test_momentum_ledger.py`
(21 tests; external+Stage 0+Track B suites 63/63 green).

Purpose: accumulate genuinely out-of-sample forward outcomes for the
post-selection momentum hypothesis (mom_126_skip5 top-10/buffer-15
weekly), whose historical record is worthless as evidence because it was
chosen after seeing 2019–2026. Paper only; `capital_authorized` is a
hardcoded False in the status report.

FROZEN SPEC (changing any of it restarts the 104-week clock): score
identical to build_features (`px.shift(5)/px.shift(126)-1` on the
compounded clean-ret_1d index, 127 trailing observed sessions required);
declared annual universe membership, no re-selection; top-10 with
top-15 retention buffer; equal weights; 7.5 bps/side; EW declared
universe primary benchmark, SPY secondary.

Design decisions worth recording:
1. **Two-phase append-only ledger.** `emit_signal` publishes a signal
   block BEFORE any fill price exists and refuses to re-emit a date;
   `record_fills` fills only blocks whose fill session already has
   prices and refuses to double-fill; `accrue_outcomes` resumes strictly
   after the last accrued session. Lookahead is structurally impossible
   rather than merely avoided.
2. **P&L timing = the benchmarked convention, not HANDOFF's phrasing.**
   HANDOFF step B said "simulated fills at next open"; the hypothesis
   was benchmarked with EXEC_LAG=1 (positions in force from the close of
   session t+1). Freezing "exactly as benchmarked" wins, so P&L uses the
   t+1 close convention. The next session's OPEN is still recorded per
   fill (`fill_open`, `open_gap_bps` vs the signal close) purely as an
   executability diagnostic — it measures what real-world entry slippage
   would have been without contaminating the pre-registered comparison.
3. **Missing return on a held name is a hard error**, never 0% — the
   imputation that flatters dead positions.
4. Costs charged on the fill session against one-sided traded notional
   (same arithmetic as the Phase 3 engine, `bps * sum|dw|`); the status
   report recomputes a 2x-cost stress but never as the headline.
5. Weekly aggregation is by frozen signal week, so "weeks" in the gate
   report means rebalance cycles, not calendar weeks.

Run weekly (idempotent — safe to run repeatedly in a week):
`python -m src.shadow.momentum_ledger` (add `--status` for a
report-only view; `--asof YYYY-MM-DD` to replay a specific session).
Writes data/shadow/momentum_{signals,fills,outcomes}.csv + manifest.

**OPEN PRE-DECLARATION (must be set before ~104 weeks of outcomes
accrue, i.e. before results can influence it):** the reviewer's gate is
a positive paired *after-tax* active return. Weekly rebalancing implies
short-term rates. The ledger stores pre-tax outcomes plus per-fill
holding data; the marginal short-term rate to apply must be declared by
the owner and recorded here BEFORE the 104-week evaluation. Not urgent
(≥2 years out) but it is a pre-registration item, not a later choice.

### Session-handoff docs (2026-07-19)

`HANDOFF.md` created at project root: cold-start orientation for future
AI sessions (story, binding governance, current state, ordered next
steps, operating procedures incl. the mount-sync workaround and the
owner-runs-jobs/Tee-Object workflow). XGBoost/TSMixer disposition added
to EXTERNAL_V1_PLAN.md "Parked for future pre-registered cohorts"
(promised 2026-07-19, now delivered). No code changes.
