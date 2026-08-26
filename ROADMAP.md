# Stock Ranker — Profitability Roadmap

Goal: a long-only, weekly-rebalanced stock ranking system that beats an equal-weight
universe benchmark **after costs**, validated honestly enough to put real money on.

## Locked Decisions (2026-06-10)

| Decision | Choice | Why |
|---|---|---|
| Objective | Profitability only | Hackathon framing is dead |
| Horizon | 5-day (weekly rebalance) | ~5x less turnover than daily; daily edges get eaten by costs |
| Strategy | Long-only top-k (k≈10) | Executable anywhere, no borrow fees |
| Universe | ~100 liquid large-caps | Enough cross-sectional spread for ranking to mean something |
| Label | 5-day forward return, cross-sectionally z-scored per date | We care about *ordering*, not magnitude |
| Benchmark | Equal-weight universe buy-and-hold (primary), SPY (secondary) | Beating SPY with 100 large-caps proves nothing |

## What Changed From the Old Plan

- **Dropped:** next-day horizon, 10-stock universe, shorting, Robinhood execution,
  "predict features for t+1 then feed to LR", "helpful noise" reasoning,
  hand-crafted "alternating pattern" drop penalty, historical LLM sentiment backtesting.
- **Kept:** ridge baseline first, cross-sectional ranking, walk-forward validation,
  technical features, sentiment (but forward-only, Phase 6).
- **Drop-penalty idea survives as:** risk-adjusted score = predicted return / predicted vol
  (or a downside-semivariance penalty), tested like any other feature.

## Anti-Leakage Checklist (applies to every phase)

1. Features at date t use data through close of t only; trade at next open.
2. All normalization (z-scores, scalers) fit on training window only.
3. Chronological splits only. Walk-forward everywhere.
4. Point-in-time universe membership (no picking today's winners for 2018 backtests).
5. Final holdout (last ~12 months) touched **once**, at the end of Phase 5.
6. No LLM-scored historical sentiment in any backtest — ever.

---

## Phase 1 — Data Infrastructure (week 1-2)

- Universe: top ~100 US large-caps by dollar volume, reconstituted annually
  point-in-time (use historical index membership or dollar-volume ranks per year).
- Daily OHLCV + adjusted close, 2016-present (yfinance to start; plan for a paid
  source if data quality bites).
- Storage: parquet files, one feature table keyed by (date, ticker).
- Cost model **now, not later**: assume 5-10 bps per side (spread + slippage) for
  liquid large-caps; make it a config parameter.

**Exit criteria:** clean (date, ticker) panel, no gaps/splits errors, spot-checked
against known prices.

## Phase 2 — Baseline Signal (week 2-3)

- Features (all computed through t): momentum 5/21/63/126d, 21d vol, volume z-score,
  RSI, MACD, distance from 52w high, drawdown from recent high, beta to SPY,
  sector-relative return. All cross-sectionally z-scored per date (fit-on-train).
- Model: ridge regression → predicted 5-day cross-sectional return rank.
- Validation: walk-forward — train 3y, predict 1 month, slide. Retrain monthly.
- Metric: rank IC (Spearman) per date, mean IC, IC t-stat. **An IC of 0.02-0.04
  with t-stat > 2 is a real signal; don't expect more.**

**Exit criteria:** leakage-audited pipeline; honest IC numbers (positive or not).

## Phase 3 — Backtest Engine (week 3-4)

- Weekly: rank, hold top 10 equal-weight, rebalance only names that drop out of
  top ~15 (buffer cuts turnover ~40%).
- Track: net-of-cost return, Sharpe, max drawdown, turnover, hit rate vs benchmark.
- Benchmarks: equal-weight universe, SPY, and a *naive momentum top-10* — if your
  model can't beat plain 6-month momentum, the ML isn't adding anything.
- Report deflated Sharpe given number of configurations tried.

**Exit criteria:** backtest where every number is net of costs and you can explain
every trade.

## Phase 4 — Risk Layer (week 4-5)

- Max 2 names per sector in top-10 (or sector-neutralize scores).
- Vol targeting: scale exposure to target ~15% annualized; scale down when
  realized portfolio vol spikes.
- Regime filter (test, don't assume): reduce exposure when SPY < 200dma.
- Kill-switch rule for live trading: pause if drawdown exceeds 1.5x backtest max.

**Exit criteria:** risk-adjusted variant beats raw variant on Sharpe + max DD
in walk-forward.

## Phase 5 — Model Improvements (gated: only if Phase 2-3 shows real signal)

- XGBoost / LightGBM on same features; elastic net; EWMA sample weighting
  (recent data weighted more) — each tested walk-forward vs ridge.
- Feature pruning via per-feature IC stability across time (the "two-pass" idea).
- Deep learning only if tree models beat ridge meaningfully — unlikely at this
  data scale; don't force it.
- **Then and only then:** run the locked holdout once. Go/no-go.

**Go criteria for live money:** holdout net Sharpe > 0.8, beats equal-weight
universe and naive momentum, max DD tolerable.

## Phase 6 — Sentiment (forward-only)

- Start collecting daily news + LLM sentiment scores **now**, timestamped, into a
  point-in-time store — but use it only for forward evaluation.
- After 3-6 months of collected data: test whether sentiment adds IC on top of
  the price model. No historical LLM backtests.

## Phase 7 — Paper → Live

- 2-3 months paper trading via Alpaca (free API, supports paper accounts).
  Compare paper results to backtest expectations weekly — divergence means leakage
  or cost-model error.
- Go live small (Alpaca or IBKR; Robinhood lacks decent API execution). Size such
  that max-DD scenario is money you're fine losing. Remember short-term cap gains
  tax eats ~24-37% of profits.

---

## Honest Expectations

A working version of this earns a few % per year over the benchmark, with regular
multi-month stretches of underperformance. If a backtest shows 30%+ annual
outperformance, the correct response is to hunt for the bug, not celebrate.
The most likely failure mode isn't a crash — it's a backtest that lied.
