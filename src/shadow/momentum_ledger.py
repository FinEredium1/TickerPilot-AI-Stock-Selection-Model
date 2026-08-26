"""Track B: momentum shadow cohort -- FROZEN, PAPER-ONLY forward ledger.

Hypothesis under test (EXTERNAL_V1_PLAN.md "Parallel track B"): plain
6-month momentum skipping the last week (``mom_126_skip5``), top-10 with a
top-15 retention buffer, rebalanced weekly, net of 7.5bps/side, beats the
declared equal-weight universe benchmark (primary) and SPY (secondary).

STATUS OF THIS HYPOTHESIS: **post-selection, unvalidated.** It exists only
because momentum was the benchmark that beat our closed price-only V2
branch on 2019-2026 -- i.e. it was chosen AFTER looking at that sample, so
its historical record is worthless as evidence. This ledger accumulates
genuinely out-of-sample forward outcomes instead. Nothing here authorizes
capital: the reviewer's gates are >=104 weekly outcomes with a positive
paired after-tax active return, survival at 2x costs, and no single-name
or single-year domination.

FROZEN SPEC (do not change; changing it restarts the 104-week clock)
  score        mom_126_skip5 = px.shift(5)/px.shift(126) - 1, where px is
               the per-ticker compounded index of cleaned ret_1d -- byte
               -identical to src/features/build_features.py's definition.
  validity     127 trailing OBSERVED sessions (calendar_utils), else NaN.
  universe     the declared annual membership for the signal date's year
               (data/processed/universe.csv), no look-ahead re-selection.
  selection    hold top 10 by score; an incumbent is retained while it
               remains inside the top 15; vacancies filled by the highest
               ranked non-incumbents.
  weights      equal, 1/10 of NAV at each rebalance.
  timing       signal at Friday's close (or the last session on/before it);
               positions in force from the CLOSE of the next session --
               exactly the EXEC_LAG=1 convention of the benchmarked engine.
               The next session's OPEN is recorded too, purely as an
               executability diagnostic (see WORKLOG 2026-07-20).
  costs        7.5 bps per side, charged on the fill session against
               one-sided traded notional; 2x-cost stress recomputed in the
               status report, never as the headline.
  benchmarks   equal-weight declared universe (primary), SPY (secondary),
               both cost-free and identically dated.

APPEND-ONLY DISCIPLINE. Three ledgers under data/shadow/ are only ever
appended to: a signal block for a date is written once and refuses to be
rewritten; a fill is recorded once, and only from prices that did not
exist when the signal was emitted; outcomes accrue forward from the last
accrued session. Every run writes a SHA-256 manifest.

Run weekly (idempotent -- safe to run any number of times per week):
    python -m src.shadow.momentum_ledger
Report only, no writes:
    python -m src.shadow.momentum_ledger --status
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_config
from src.utils.manifest import write_manifest
from src.features.calendar_utils import session_calendar, reindex_to_sessions, valid_window_mask

SHADOW_DIR = os.path.join("data", "shadow")
SIGNALS_PATH = os.path.join(SHADOW_DIR, "momentum_signals.csv")
FILLS_PATH = os.path.join(SHADOW_DIR, "momentum_fills.csv")
OUTCOMES_PATH = os.path.join(SHADOW_DIR, "momentum_outcomes.csv")

# --- frozen constants -------------------------------------------------------
TOP_K = 10
BUFFER_K = 15
SKIP = 5
LOOKBACK = 126
TRAILING_SESSIONS = 127        # matches build_features._TRAILING_SESSIONS
SIGNAL_WEEKDAY = 4             # Friday; the last session on/before it is used
FUTILITY_WEEKS = 26
DECISION_WEEKS = 104

SIGNAL_COLUMNS = ["run_utc", "signal_date", "fill_session", "ticker", "rank",
                  "score", "weight_target", "action"]
FILL_COLUMNS = ["run_utc", "signal_date", "fill_session", "ticker",
                "weight_before", "weight_after", "traded_fraction",
                "cost_frac", "fill_open", "signal_close", "open_gap_bps"]
OUTCOME_COLUMNS = ["run_utc", "date", "n_holdings", "port_gross_ret",
                   "cost_frac", "port_net_ret", "ew_ret", "spy_ret",
                   "active_net_vs_ew", "active_net_vs_spy"]


class LedgerError(ValueError):
    """Raised when an append would corrupt the ledger's forward-only record."""


# --- pure computation -------------------------------------------------------
def momentum_scores(panel: pd.DataFrame, asof: pd.Timestamp,
                    calendar_ticker: str = "SPY") -> pd.Series:
    """mom_126_skip5 at ``asof`` for every ticker, session-validity enforced.

    Uses ONLY rows dated <= asof (a hard no-look-ahead boundary) and the
    identical construction to build_features: compounded clean ret_1d index,
    px.shift(5)/px.shift(126) - 1, invalid unless the trailing 127 sessions
    were all observed for that ticker.
    """
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    panel = panel[panel["date"] <= asof]
    if panel.empty:
        raise LedgerError(f"panel has no rows on or before {asof.date()}")
    calendar = session_calendar(panel, calendar_ticker)
    if asof not in set(calendar):
        raise LedgerError(f"{asof.date()} is not an exchange session")

    scores: dict[str, float] = {}
    for ticker, group in panel.groupby("ticker", sort=False):
        if ticker == calendar_ticker:
            continue
        history = (group.set_index("date")[["ret_1d"]]
                   .sort_index(kind="mergesort"))
        if history.index.has_duplicates or history.empty:
            continue
        aligned = reindex_to_sessions(history, calendar)
        observed = aligned.pop("observed")
        if aligned.index.empty or aligned.index[-1] != asof:
            continue                      # no observation at the signal date
        px = (1 + aligned["ret_1d"].fillna(0)).cumprod()
        value = px.shift(SKIP) / px.shift(LOOKBACK) - 1
        valid = valid_window_mask(observed, TRAILING_SESSIONS)
        value = value.where(valid)
        last = value.iloc[-1]
        if pd.notna(last) and np.isfinite(last):
            scores[ticker] = float(last)
    return (pd.Series(scores, dtype=float).rename("score")
            .sort_values(ascending=False))


def select_holdings(scores: pd.Series, prior_holdings: list[str],
                    top_k: int = TOP_K, buffer_k: int = BUFFER_K) -> list[str]:
    """Frozen buffer rule: keep incumbents inside the top ``buffer_k``, then
    fill remaining slots with the best-ranked non-incumbents."""
    ranked = list(scores.sort_values(ascending=False).index)
    buffer_set = set(ranked[:buffer_k])
    kept = [t for t in prior_holdings if t in buffer_set][:top_k]
    out = list(kept)
    for ticker in ranked:
        if len(out) >= top_k:
            break
        if ticker not in out:
            out.append(ticker)
    return out


def next_session(calendar: pd.DatetimeIndex, after: pd.Timestamp) -> pd.Timestamp | None:
    """First exchange session strictly after ``after`` (None if not yet known)."""
    later = calendar[calendar > after]
    return None if len(later) == 0 else later[0]


def signal_date_for(calendar: pd.DatetimeIndex, asof: pd.Timestamp,
                    weekday: int = SIGNAL_WEEKDAY) -> pd.Timestamp | None:
    """Most recent session that is the frozen signal weekday (or the last
    session before a holiday-shortened week), at or before ``asof``."""
    sessions = calendar[calendar <= asof]
    if len(sessions) == 0:
        return None
    frame = pd.DataFrame({"session": sessions})
    frame["week"] = frame["session"].dt.to_period("W-SUN")
    last_of_week = frame.groupby("week")["session"].max()
    eligible = last_of_week[last_of_week <= asof]
    return None if eligible.empty else pd.Timestamp(eligible.iloc[-1])


def turnover_and_costs(weights_before: pd.Series, weights_after: pd.Series,
                       cost_bps: float) -> tuple[pd.Series, float]:
    """Per-ticker traded fraction of NAV and the total one-sided cost.

    Cost convention (identical to the Phase 3 engine): sum of absolute
    weight changes is two-sided traded notional; the charge is
    ``bps * sum|dw|`` because each side pays ``bps`` on its own notional.
    """
    tickers = weights_before.index.union(weights_after.index)
    before = weights_before.reindex(tickers).fillna(0.0)
    after = weights_after.reindex(tickers).fillna(0.0)
    traded = (after - before).abs()
    cost = float(traded.sum()) * cost_bps / 10_000.0
    return traded, cost


def accrue_session(weights: pd.Series, session_returns: pd.Series) -> tuple[pd.Series, float]:
    """One session of drift. Returns (post-drift weights, gross return).

    A held name missing a return for the session is an ERROR: silently
    treating it as 0% is the imputation that flatters dead positions.
    """
    if weights.empty:
        return weights, 0.0
    rets = session_returns.reindex(weights.index)
    if rets.isna().any():
        missing = list(rets.index[rets.isna()])
        raise LedgerError(f"missing session returns for held names: {missing}")
    gross = float((weights * rets).sum())
    grown = weights * (1.0 + rets)
    total = grown.sum()
    if total <= 0:
        raise LedgerError("portfolio value collapsed to zero; investigate")
    return grown / total, gross


def gate_status(outcomes: pd.DataFrame, cost_bps: float = 7.5) -> dict:
    """Reviewer gates, reported never decided. Weekly aggregation is by the
    frozen signal week so 'weeks' means rebalance cycles, not calendar weeks.
    """
    if outcomes.empty:
        return {"weeks": 0, "sessions": 0, "status": "no outcomes yet"}
    frame = outcomes.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["week"] = frame["date"].dt.to_period("W-SUN")
    weekly = frame.groupby("week").agg(
        net=("port_net_ret", lambda s: (1 + s).prod() - 1),
        gross=("port_gross_ret", lambda s: (1 + s).prod() - 1),
        cost=("cost_frac", "sum"),
        ew=("ew_ret", lambda s: (1 + s).prod() - 1),
        spy=("spy_ret", lambda s: (1 + s).prod() - 1),
    )
    active_ew = weekly["net"] - weekly["ew"]
    net_2x = weekly["gross"] - 2.0 * weekly["cost"]
    active_ew_2x = net_2x - weekly["ew"]
    n = len(weekly)
    return {
        "weeks": int(n),
        "sessions": int(len(frame)),
        "first_session": str(frame["date"].min().date()),
        "last_session": str(frame["date"].max().date()),
        "cum_net": float((1 + weekly["net"]).prod() - 1),
        "cum_ew": float((1 + weekly["ew"]).prod() - 1),
        "cum_spy": float((1 + weekly["spy"]).prod() - 1),
        "mean_weekly_active_vs_ew": float(active_ew.mean()),
        "mean_weekly_active_vs_ew_2x_costs": float(active_ew_2x.mean()),
        "weeks_active_positive": int((active_ew > 0).sum()),
        "total_cost_drag": float(weekly["cost"].sum()),
        "futility_check_due": n >= FUTILITY_WEEKS,
        "decision_weeks_remaining": max(0, DECISION_WEEKS - n),
        "capital_authorized": False,   # structurally: this ledger never authorizes capital
    }


# --- ledger IO --------------------------------------------------------------
def _read_ledger(path: str, columns: list[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise LedgerError(f"{path} is missing columns {missing}; refusing to touch it")
    return frame


def _append_ledger(path: str, rows: pd.DataFrame, columns: list[str]) -> None:
    """Append-only write: existing bytes are never rewritten."""
    if rows.empty:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = not os.path.exists(path)
    rows[columns].to_csv(path, mode="a", header=header, index=False)


def current_holdings(fills: pd.DataFrame) -> tuple[list[str], pd.Series]:
    """Holdings and weights implied by the LAST recorded fill block."""
    if fills.empty:
        return [], pd.Series(dtype=float)
    last_block = fills[fills["signal_date"] == fills["signal_date"].max()]
    held = last_block[last_block["weight_after"] > 0]
    weights = pd.Series(held["weight_after"].to_numpy(),
                        index=held["ticker"].astype(str), dtype=float)
    return list(weights.index), weights


def emit_signal(panel: pd.DataFrame, universe: pd.DataFrame,
                signals: pd.DataFrame, fills: pd.DataFrame,
                signal_date: pd.Timestamp, calendar: pd.DatetimeIndex,
                run_utc: str) -> pd.DataFrame:
    """Build the signal block for ``signal_date`` (no fill knowledge used).

    Refuses to re-emit a date already in the ledger: a signal, once
    published, is immutable evidence.
    """
    existing = set(signals["signal_date"].astype(str))
    if str(signal_date.date()) in existing:
        raise LedgerError(f"signal for {signal_date.date()} already emitted")

    members = set(universe.loc[universe["year"] == signal_date.year, "ticker"])
    if not members:
        raise LedgerError(f"no declared universe membership for {signal_date.year}")
    scores = momentum_scores(panel, signal_date)
    scores = scores[scores.index.isin(members)]
    if len(scores) < BUFFER_K:
        raise LedgerError(
            f"only {len(scores)} scorable members on {signal_date.date()}; "
            f"need >= {BUFFER_K}"
        )

    prior_holdings, _ = current_holdings(fills)
    holdings = select_holdings(scores, prior_holdings)
    fill_session = next_session(calendar, signal_date)
    ranks = {t: i + 1 for i, t in enumerate(scores.index)}

    rows = []
    for ticker in holdings:
        rows.append({
            "run_utc": run_utc,
            "signal_date": str(signal_date.date()),
            "fill_session": "" if fill_session is None else str(fill_session.date()),
            "ticker": ticker,
            "rank": ranks[ticker],
            "score": round(float(scores[ticker]), 8),
            "weight_target": round(1.0 / len(holdings), 8),
            "action": "hold" if ticker in prior_holdings else "buy",
        })
    for ticker in prior_holdings:
        if ticker not in holdings:
            rows.append({
                "run_utc": run_utc,
                "signal_date": str(signal_date.date()),
                "fill_session": "" if fill_session is None else str(fill_session.date()),
                "ticker": ticker,
                "rank": ranks.get(ticker, -1),
                "score": round(float(scores[ticker]), 8) if ticker in scores else np.nan,
                "weight_target": 0.0,
                "action": "sell",
            })
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


def record_fills(panel_wide_open: pd.DataFrame, panel_wide_close: pd.DataFrame,
                 signals: pd.DataFrame, fills: pd.DataFrame,
                 cost_bps: float, run_utc: str) -> pd.DataFrame:
    """Fill every emitted signal block whose fill session now has prices.

    The fill session is strictly after the signal date by construction, so
    no fill can use information that existed when the signal was published.
    """
    if signals.empty:
        return pd.DataFrame(columns=FILL_COLUMNS)
    filled_dates = set(fills["signal_date"].astype(str))
    out_blocks = []
    running_weights = current_holdings(fills)[1]

    pending = sorted({str(d) for d in signals["signal_date"].astype(str)}
                     - filled_dates)
    for signal_date in pending:
        block = signals[signals["signal_date"].astype(str) == signal_date]
        fill_session = str(block["fill_session"].iloc[0])
        if not fill_session or fill_session == "nan":
            continue                                  # fill session unknown yet
        fill_ts = pd.Timestamp(fill_session)
        if fill_ts not in panel_wide_close.index:
            continue                                  # not yet traded; wait
        targets = block[block["weight_target"] > 0]
        weights_after = pd.Series(targets["weight_target"].to_numpy(),
                                  index=targets["ticker"].astype(str), dtype=float)
        total = weights_after.sum()
        if total > 0:
            weights_after = weights_after / total     # renormalize defensively
        traded, cost = turnover_and_costs(running_weights, weights_after, cost_bps)

        signal_ts = pd.Timestamp(signal_date)
        rows = []
        for ticker in traded.index:
            fill_open = np.nan
            if ticker in panel_wide_open.columns:
                fill_open = float(panel_wide_open.at[fill_ts, ticker]) \
                    if fill_ts in panel_wide_open.index else np.nan
            signal_close = np.nan
            if (ticker in panel_wide_close.columns
                    and signal_ts in panel_wide_close.index):
                signal_close = float(panel_wide_close.at[signal_ts, ticker])
            gap = (np.nan if not np.isfinite(fill_open) or not np.isfinite(signal_close)
                   or signal_close <= 0
                   else (fill_open / signal_close - 1.0) * 10_000.0)
            rows.append({
                "run_utc": run_utc,
                "signal_date": signal_date,
                "fill_session": fill_session,
                "ticker": ticker,
                "weight_before": round(float(running_weights.get(ticker, 0.0)), 8),
                "weight_after": round(float(weights_after.get(ticker, 0.0)), 8),
                "traded_fraction": round(float(traded[ticker]), 8),
                "cost_frac": round(cost * float(traded[ticker]) / float(traded.sum()), 10)
                if traded.sum() > 0 else 0.0,
                "fill_open": fill_open,
                "signal_close": signal_close,
                "open_gap_bps": gap,
            })
        out_blocks.append(pd.DataFrame(rows, columns=FILL_COLUMNS))
        running_weights = weights_after[weights_after > 0]
    if not out_blocks:
        return pd.DataFrame(columns=FILL_COLUMNS)
    return pd.concat(out_blocks, ignore_index=True)


def accrue_outcomes(returns: pd.DataFrame, universe: pd.DataFrame,
                    fills: pd.DataFrame, outcomes: pd.DataFrame,
                    run_utc: str, benchmark: str = "SPY") -> pd.DataFrame:
    """Accrue net/gross returns for every session after the last accrued one.

    Positions are in force from the CLOSE of their fill session, so the first
    return a fill block earns is the session AFTER the fill session -- the
    benchmarked EXEC_LAG=1 convention. Costs are charged on the fill session
    itself.
    """
    if fills.empty:
        return pd.DataFrame(columns=OUTCOME_COLUMNS)
    blocks = (fills.assign(fill_session=lambda f: pd.to_datetime(f["fill_session"]))
              .sort_values("fill_session"))
    first_session = blocks["fill_session"].min()
    last_accrued = (pd.to_datetime(outcomes["date"]).max()
                    if not outcomes.empty else None)

    sessions = returns.index[returns.index >= first_session]
    if last_accrued is not None:
        sessions = sessions[sessions > last_accrued]
    if len(sessions) == 0:
        return pd.DataFrame(columns=OUTCOME_COLUMNS)

    # Rebuild the weight state as of the start of the accrual window by
    # replaying every block up to it (cheap: one row per rebalance).
    weights = pd.Series(dtype=float)
    replay_end = sessions[0]
    for fill_session, block in blocks.groupby("fill_session"):
        if fill_session < replay_end:
            held = block[block["weight_after"] > 0]
            weights = pd.Series(held["weight_after"].to_numpy(),
                                index=held["ticker"].astype(str), dtype=float)
    fill_map = {ts: block for ts, block in blocks.groupby("fill_session")}
    cost_map = {ts: float(block["cost_frac"].sum())
                for ts, block in blocks.groupby("fill_session")}

    rows = []
    for session in sessions:
        session_returns = returns.loc[session]
        cost = 0.0
        if session in fill_map:
            # Cost hits on the fill session; the new book earns from its close.
            cost = cost_map[session]
            held = fill_map[session]
            held = held[held["weight_after"] > 0]
            new_weights = pd.Series(held["weight_after"].to_numpy(),
                                    index=held["ticker"].astype(str), dtype=float)
            gross = 0.0 if weights.empty else accrue_session(weights, session_returns)[1]
            weights = new_weights
        else:
            weights, gross = accrue_session(weights, session_returns)

        members = sorted(universe.loc[universe["year"] == session.year, "ticker"])
        member_rets = session_returns.reindex(members).dropna()
        ew = float(member_rets.mean()) if len(member_rets) else np.nan
        spy = (float(session_returns[benchmark])
               if benchmark in session_returns.index else np.nan)
        net = gross - cost
        rows.append({
            "run_utc": run_utc,
            "date": str(session.date()),
            "n_holdings": int(len(weights)),
            "port_gross_ret": round(gross, 10),
            "cost_frac": round(cost, 10),
            "port_net_ret": round(net, 10),
            "ew_ret": round(ew, 10) if np.isfinite(ew) else np.nan,
            "spy_ret": round(spy, 10) if np.isfinite(spy) else np.nan,
            "active_net_vs_ew": round(net - ew, 10) if np.isfinite(ew) else np.nan,
            "active_net_vs_spy": round(net - spy, 10) if np.isfinite(spy) else np.nan,
        })
    return pd.DataFrame(rows, columns=OUTCOME_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true",
                        help="report gate status only; write nothing")
    parser.add_argument("--asof", default=None,
                        help="treat this session as 'today' (YYYY-MM-DD)")
    args = parser.parse_args()

    cfg = load_config()
    cost_bps = float(cfg["costs"]["per_side_bps"])
    panel = pd.read_parquet(abspath(cfg["data"]["panel_file"]))
    panel["date"] = pd.to_datetime(panel["date"])
    universe = pd.read_csv(abspath(cfg["data"]["universe_file"]))

    signals = _read_ledger(abspath(SIGNALS_PATH), SIGNAL_COLUMNS)
    fills = _read_ledger(abspath(FILLS_PATH), FILL_COLUMNS)
    outcomes = _read_ledger(abspath(OUTCOMES_PATH), OUTCOME_COLUMNS)

    if args.status:
        status = gate_status(outcomes, cost_bps)
        print("Momentum shadow cohort -- PAPER ONLY, capital never authorized")
        for key, value in status.items():
            print(f"  {key:<36} {value}")
        return

    run_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    calendar = session_calendar(panel, cfg["validation"]["calendar_ticker"])
    asof = pd.Timestamp(args.asof) if args.asof else calendar.max()
    returns = panel.pivot(index="date", columns="ticker", values="ret_1d").sort_index()
    opens = panel.pivot(index="date", columns="ticker", values="open").sort_index()
    closes = panel.pivot(index="date", columns="ticker", values="close").sort_index()

    signal_date = signal_date_for(calendar, asof)
    if signal_date is None:
        raise SystemExit("no eligible signal session found")
    if str(signal_date.date()) in set(signals["signal_date"].astype(str)):
        print(f"Signal for {signal_date.date()} already emitted; skipping emission")
        new_signals = pd.DataFrame(columns=SIGNAL_COLUMNS)
    else:
        new_signals = emit_signal(panel, universe, signals, fills,
                                  signal_date, calendar, run_utc)
        _append_ledger(abspath(SIGNALS_PATH), new_signals, SIGNAL_COLUMNS)
        buys = new_signals[new_signals["action"] == "buy"]["ticker"].tolist()
        sells = new_signals[new_signals["action"] == "sell"]["ticker"].tolist()
        print(f"Signal {signal_date.date()}: {len(new_signals)} rows "
              f"({len(buys)} buys, {len(sells)} sells)")
        if buys:
            print(f"  buy : {', '.join(buys)}")
        if sells:
            print(f"  sell: {', '.join(sells)}")
        signals = pd.concat([signals, new_signals], ignore_index=True)

    new_fills = record_fills(opens, closes, signals, fills, cost_bps, run_utc)
    if not new_fills.empty:
        _append_ledger(abspath(FILLS_PATH), new_fills, FILL_COLUMNS)
        fills = pd.concat([fills, new_fills], ignore_index=True)
        for signal_date_str, block in new_fills.groupby("signal_date"):
            gaps = block["open_gap_bps"].dropna()
            print(f"Filled {signal_date_str} on {block['fill_session'].iloc[0]}: "
                  f"cost {block['cost_frac'].sum()*10_000:.1f}bps, "
                  f"median open gap {gaps.median():.1f}bps"
                  if len(gaps) else
                  f"Filled {signal_date_str} on {block['fill_session'].iloc[0]}")

    new_outcomes = accrue_outcomes(returns, universe, fills, outcomes, run_utc)
    if not new_outcomes.empty:
        _append_ledger(abspath(OUTCOMES_PATH), new_outcomes, OUTCOME_COLUMNS)
        outcomes = pd.concat([outcomes, new_outcomes], ignore_index=True)
        print(f"Accrued {len(new_outcomes)} sessions "
              f"({new_outcomes['date'].iloc[0]} to {new_outcomes['date'].iloc[-1]})")

    write_manifest("momentum_shadow",
                   inputs=[cfg["data"]["panel_file"], cfg["data"]["universe_file"]],
                   outputs=[SIGNALS_PATH, FILLS_PATH, OUTCOMES_PATH],
                   extra={"signal_date": str(signal_date.date()),
                          "new_signal_rows": int(len(new_signals)),
                          "new_fill_rows": int(len(new_fills)),
                          "new_outcome_rows": int(len(new_outcomes)),
                          "frozen_spec": {"top_k": TOP_K, "buffer_k": BUFFER_K,
                                          "skip": SKIP, "lookback": LOOKBACK,
                                          "cost_bps": cost_bps}})
    status = gate_status(outcomes, cost_bps)
    print(f"\nGates: {status['weeks']} of {DECISION_WEEKS} weeks accrued; "
          f"capital_authorized={status['capital_authorized']}")


if __name__ == "__main__":
    main()
