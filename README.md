# Stock Ranker

Long-only, weekly-rebalanced stock ranking system. See `ROADMAP.md` for the full
plan and locked decisions, `WORKLOG.md` for what happened each phase.

> **2026-07-06: the pipeline was rebuilt after an external code review found
> lookahead bugs (WORKLOG Phase 3.5). All previously generated artifacts in
> `data/processed/` are stale — rerun everything in order. The old V2 result
> (IC +0.021) is void.**

## Corrected rerun (current step)

```
python -m unittest discover -s tests   # 29 tests must pass first
python run_phase1.py   # refresh download + panel + universe + validation
python run_phase2.py   # re-validates, then features + walk-forward models
python run_phase3.py   # net-of-cost backtest vs benchmarks
```

What to expect:

- **Phase 1 validation may hard-fail** on coverage gaps for delisted universe
  members. That's by design (fail-closed). Don't relax the gate — bring me
  `data/processed/validation_report.txt` and we resolve each name explicitly.
- **Phase 3 may raise `MissingReturnError`** for a held ticker with no return
  (delisting/halt). Same procedure: each case gets an explicit, documented
  resolution or scenario bounds (0%/−30%/−100%), never a silent 0%.
- The rerun is **diagnostic, not confirmatory** — 2020–2026 is development
  data. Stop rule pre-registered in WORKLOG Phase 3.5: corrected V2 must beat
  naive momentum net of costs and stay positive at 2x costs, else the
  price-only branch closes and we pivot to forward sentiment.

## Phase 1 — Data Infrastructure

The download must run on **your machine** (the sandbox can't reach market data
APIs). One-time setup, then one command:

```
cd C:\Users\21980\Desktop\stock_ranker
pip install -r requirements.txt
python run_phase1.py
```

This runs four steps (each can also be run alone via `python -m src.ingest.<step>`):

1. **download_prices** — pulls daily OHLCV since 2014 for all 572 candidates in
   `data/raw/candidates.csv` (current S&P 500 + ex-members removed for market-cap
   decline since 2015). Takes ~15-30 min. Resumable — rerun if interrupted.
   Failures land in `data/raw/download_failures.csv`; acquired/delisted names
   failing is expected.
2. **build_panel** — merges everything into `data/processed/panel.parquet`,
   one row per (date, ticker), with dollar volume and daily returns.
3. **select_universe** — picks the top 100 by *prior-year* median dollar volume,
   per year since 2016 (point-in-time, no lookahead) → `data/processed/universe.csv`.
4. **validate** — writes `data/processed/validation_report.txt`. Hard failures
   (duplicates, bad prices) must be fixed; soft flags (extreme returns,
   delistings) need eyeballing, not necessarily fixing.

### Known limitations (documented, accepted for now)

- **Residual survivorship bias:** companies acquired/delisted since 2015 are
  missing (yfinance has no data for them). Since large-cap acquisitions usually
  happen at a premium, excluding them slightly *understates* backtest returns —
  the safe direction.
- yfinance is a free, unofficial source. If validation shows widespread split or
  adjustment errors, the planned upgrade path is a paid source (Tiingo / Polygon).

### Phase 1 exit criteria (from ROADMAP.md)

Clean (date, ticker) panel, no hard validation failures, spot-checked against
known prices. Once that's confirmed → Phase 2 (baseline signal).
