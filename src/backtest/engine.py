"""Phase 3 portfolio simulators.

Timing convention (matching ``build_features.py``): a score observed at the
close of signal date *t* is traded at the close of exchange session *t+1*.
The new portfolio therefore starts earning returns on the following session.

The strategy rebalances every ``rebal_stride`` exchange sessions.  Importantly,
the schedule is built from the return calendar, not by taking every Nth row that
happens to survive in the score file.  A run ends after the final scheduled
portfolio has earned one complete holding interval; it never drifts onward to
the end of an unrelated price panel.

Missing returns are deliberately fail-closed.  A missing held return can be a
data gap, halt, cash acquisition, or delisting and those events require security
master/corporate-action data.  Treating them as 0% and later dropping the stale
position creates an optimistic backtest, so the simulators raise
``MissingReturnError`` instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class BacktestDataError(ValueError):
    """Raised when inputs cannot support an auditable simulation."""


class MissingReturnError(BacktestDataError):
    """Raised when a held security has no finite return for a session."""


def rebalance_targets(ranked: list[str], holdings: list[str],
                      top_k: int, buffer_k: int) -> list[str]:
    """Keep holdings inside the rank buffer, then fill from the ranking."""
    in_buffer = set(ranked[:buffer_k])
    keep = [h for h in holdings if h in in_buffer]
    fill = [t for t in ranked if t not in keep]
    return (keep + fill)[:top_k]


def _validated_returns(rets: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(rets, pd.DataFrame) or rets.empty:
        raise BacktestDataError("returns must be a non-empty date x ticker DataFrame")
    out = rets.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name=out.index.name)
    if out.index.has_duplicates:
        raise BacktestDataError("return calendar contains duplicate dates")
    if out.columns.has_duplicates:
        raise BacktestDataError("return matrix contains duplicate ticker columns")
    return out.sort_index()


def _validate_cost(cost_bps: float) -> float:
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and non-negative")
    return float(cost_bps) * 1e-4


def _portfolio_return_and_drift(
    day: pd.Timestamp, row: pd.Series, weights: dict[str, float]
) -> tuple[float, dict[str, float]]:
    """Return today's portfolio return and close-to-close drifted weights."""
    if not weights:
        return 0.0, {}

    bad = []
    ticker_returns: dict[str, float] = {}
    for ticker, weight in weights.items():
        if abs(weight) <= 1e-15:
            continue
        value = row.get(ticker, np.nan)
        if pd.isna(value) or not np.isfinite(value):
            bad.append(ticker)
        else:
            ticker_returns[ticker] = float(value)
    if bad:
        shown = ", ".join(sorted(map(str, bad))[:10])
        suffix = " ..." if len(bad) > 10 else ""
        raise MissingReturnError(
            f"{day.date()}: missing/non-finite return for held ticker(s): "
            f"{shown}{suffix}. Supply a verified terminal return or corporate-action "
            "outcome; the backtest will not assume 0%."
        )

    too_low = [ticker for ticker, value in ticker_returns.items() if value < -1.0]
    if too_low:
        raise BacktestDataError(
            f"{day.date()}: return below -100% for held ticker(s): "
            + ", ".join(sorted(map(str, too_low)))
        )

    portfolio_return = sum(weights[t] * ticker_returns[t] for t in ticker_returns)
    if not np.isfinite(portfolio_return) or portfolio_return <= -1.0:
        raise BacktestDataError(
            f"{day.date()}: portfolio value is non-positive after return "
            f"{portfolio_return!r}"
        )

    denominator = 1.0 + portfolio_return
    drifted = {
        ticker: weight * (1.0 + ticker_returns[ticker]) / denominator
        for ticker, weight in weights.items()
        if ticker in ticker_returns
        and abs(weight * (1.0 + ticker_returns[ticker])) > 1e-15
    }
    return float(portfolio_return), drifted


def _simulate(
    rets: pd.DataFrame,
    days: pd.DatetimeIndex,
    instructions: dict[pd.Timestamp, tuple[pd.Timestamp, list[str], bool]],
    *,
    top_k: int,
    buffer_k: int,
    cost_bps: float,
) -> dict:
    """Simulate close-to-close returns with close-of-day rebalance instructions.

    Each instruction is ``execution day -> (signal day, names, buffered)``.
    Buffered instructions contain a complete ranking.  Unbuffered instructions
    contain the exact equal-weight target membership.
    """
    cost_per_notional = _validate_cost(cost_bps)
    if len(days) == 0:
        raise BacktestDataError("simulation period is empty")

    weights: dict[str, float] = {}
    gross_nav = 1.0
    net_nav = 1.0
    gross_returns: list[float] = []
    net_returns: list[float] = []
    gross_navs: list[float] = []
    net_navs: list[float] = []
    daily_cost_rates: list[float] = []
    turns: list[dict] = []
    holdings_log: list[tuple[pd.Timestamp, list[str]]] = []

    for day in days:
        net_nav_open = net_nav
        day_return, weights = _portfolio_return_and_drift(day, rets.loc[day], weights)
        gross_nav *= 1.0 + day_return
        net_nav *= 1.0 + day_return

        cost_rate = 0.0
        if day in instructions:
            signal_day, names, buffered = instructions[day]
            if len(names) != len(set(names)):
                raise BacktestDataError(f"{signal_day.date()}: duplicate tickers in target input")
            if buffered:
                target = rebalance_targets(names, list(weights), top_k, buffer_k)
                if len(target) != top_k:
                    raise BacktestDataError(
                        f"{signal_day.date()}: ranking produced {len(target)} holdings; "
                        f"top_k={top_k}"
                    )
            else:
                target = list(names)
                if not target:
                    raise BacktestDataError(f"{signal_day.date()}: empty benchmark membership")

            unknown = [ticker for ticker in target if ticker not in rets.columns]
            if unknown:
                raise BacktestDataError(
                    f"{signal_day.date()}: target ticker(s) absent from return matrix: "
                    + ", ".join(sorted(map(str, unknown))[:10])
                )

            # The close used for execution must itself be observable.  A name
            # that vanished between signal and execution cannot be purchased at
            # a stale price and then discovered as missing one session later.
            execution_returns = rets.loc[day, target]
            unavailable = execution_returns.index[
                execution_returns.isna()
                | ~np.isfinite(execution_returns.to_numpy(dtype=float))
            ].tolist()
            if unavailable:
                raise MissingReturnError(
                    f"{day.date()}: no executable close for target ticker(s): "
                    + ", ".join(sorted(map(str, unavailable))[:10])
                )

            target_weights = {ticker: 1.0 / len(target) for ticker in target}
            turnover = sum(
                abs(target_weights.get(ticker, 0.0) - weights.get(ticker, 0.0))
                for ticker in set(target_weights) | set(weights)
            )
            cost_rate = turnover * cost_per_notional
            if cost_rate >= 1.0:
                raise BacktestDataError(
                    f"{day.date()}: transaction cost consumes {cost_rate:.1%} of NAV"
                )

            nav_before_cost = net_nav
            cost_amount = nav_before_cost * cost_rate
            net_nav = nav_before_cost - cost_amount
            turns.append({
                "date": day,
                "signal_date": signal_day,
                "turnover": turnover,
                "cost_rate": cost_rate,
                "cost_amount": cost_amount,
                "net_nav_after_cost": net_nav,
            })
            weights = target_weights
            holdings_log.append((day, target))

        gross_returns.append(day_return)
        # Costs are charged against post-return NAV, so the exact daily factor
        # is (1 + gross return) * (1 - cost rate), including the cross term.
        net_returns.append(net_nav / net_nav_open - 1.0)
        gross_navs.append(gross_nav)
        net_navs.append(net_nav)
        daily_cost_rates.append(cost_rate)

    idx = pd.DatetimeIndex(days)
    turnover_columns = [
        "date", "signal_date", "turnover", "cost_rate", "cost_amount",
        "net_nav_after_cost",
    ]
    return {
        "gross": pd.Series(gross_returns, index=idx, name="gross"),
        "net": pd.Series(net_returns, index=idx, name="net"),
        "gross_nav": pd.Series(gross_navs, index=idx, name="gross_nav"),
        "net_nav": pd.Series(net_navs, index=idx, name="net_nav"),
        "cost_rate": pd.Series(daily_cost_rates, index=idx, name="cost_rate"),
        "turnover": pd.DataFrame(turns, columns=turnover_columns),
        "holdings": holdings_log,
        # Kept for API compatibility.  The fail-closed policy means a completed
        # run necessarily has zero unresolved missing holding-returns.
        "missing_return_days": 0,
    }


def _rankings_and_schedule(
    rets: pd.DataFrame,
    scores: pd.DataFrame,
    rebal_stride: int,
    exec_lag: int,
) -> tuple[pd.DatetimeIndex, dict[pd.Timestamp, tuple[pd.Timestamp, list[str], bool]]]:
    required = {"date", "ticker", "score"}
    if not isinstance(scores, pd.DataFrame) or not required.issubset(scores.columns):
        raise BacktestDataError("scores must contain date, ticker, and score columns")
    if scores.empty:
        raise BacktestDataError("scores are empty")
    if not isinstance(rebal_stride, (int, np.integer)) or rebal_stride <= 0:
        raise ValueError("rebal_stride must be a positive integer")
    if not isinstance(exec_lag, (int, np.integer)) or exec_lag < 0:
        raise ValueError("exec_lag must be a non-negative integer")

    clean = scores.loc[:, ["date", "ticker", "score"]].copy()
    clean["date"] = pd.to_datetime(clean["date"])
    if clean[["date", "ticker", "score"]].isna().any().any():
        raise BacktestDataError("scores contain missing date, ticker, or score values")
    numeric_scores = pd.to_numeric(clean["score"], errors="coerce")
    if not np.isfinite(numeric_scores).all():
        raise BacktestDataError("scores contain non-numeric or non-finite values")
    clean["score"] = numeric_scores.astype(float)
    if clean.duplicated(["date", "ticker"]).any():
        raise BacktestDataError("scores contain duplicate (date, ticker) rows")

    calendar = rets.index
    score_dates = pd.DatetimeIndex(clean["date"].unique()).sort_values()
    off_calendar = score_dates.difference(calendar)
    if len(off_calendar):
        sample = ", ".join(str(d.date()) for d in off_calendar[:5])
        raise BacktestDataError(f"score dates absent from return calendar: {sample}")

    first_pos = int(calendar.get_loc(score_dates[0]))
    last_pos = int(calendar.get_loc(score_dates[-1]))
    candidate_positions = np.arange(first_pos, last_pos + 1, rebal_stride, dtype=int)
    candidate_dates = calendar[candidate_positions]
    missing_scheduled = candidate_dates.difference(score_dates)
    if len(missing_scheduled):
        sample = ", ".join(str(d.date()) for d in missing_scheduled[:5])
        raise BacktestDataError(
            "scores are missing on scheduled exchange session(s): " + sample
        )

    # Only open portfolios for which a complete holding interval is observable.
    complete = candidate_positions + exec_lag + rebal_stride < len(calendar)
    signal_positions = candidate_positions[complete]
    signal_dates = calendar[signal_positions]
    if len(signal_dates) == 0:
        raise BacktestDataError(
            "no signal has enough subsequent return sessions for execution and "
            "a complete holding interval"
        )

    ranked_by_date = {
        date: group.sort_values(
            ["score", "ticker"], ascending=[False, True], kind="mergesort"
        )["ticker"].tolist()
        for date, group in clean.groupby("date", sort=False)
        if date in set(signal_dates)
    }
    instructions: dict[pd.Timestamp, tuple[pd.Timestamp, list[str], bool]] = {}
    for signal_day, signal_pos in zip(signal_dates, signal_positions):
        execution_day = calendar[signal_pos + exec_lag]
        instructions[execution_day] = (signal_day, ranked_by_date[signal_day], True)

    first_execution_pos = signal_positions[0] + exec_lag
    final_day_pos = signal_positions[-1] + exec_lag + rebal_stride
    days = calendar[first_execution_pos: final_day_pos + 1]
    return days, instructions


def run_backtest(rets: pd.DataFrame, scores: pd.DataFrame, top_k: int = 10,
                 buffer_k: int = 15, cost_bps: float = 7.5,
                 rebal_stride: int = 5, exec_lag: int = 1) -> dict:
    """Run the buffered top-K strategy on a bounded exchange-session schedule.

    ``rets`` is a date x ticker matrix of close-to-close returns. ``scores`` is
    a long frame with ``date``, ``ticker``, and ``score``.  Missing held returns
    raise ``MissingReturnError``; callers must resolve the security event rather
    than silently impute a return.
    """
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(buffer_k, (int, np.integer)) or buffer_k < top_k:
        raise ValueError("buffer_k must be an integer greater than or equal to top_k")

    clean_rets = _validated_returns(rets)
    days, instructions = _rankings_and_schedule(
        clean_rets, scores, rebal_stride, exec_lag
    )
    result = _simulate(
        clean_rets,
        days,
        instructions,
        top_k=top_k,
        buffer_k=buffer_k,
        cost_bps=cost_bps,
    )
    result["signal_dates"] = pd.DatetimeIndex(
        [instruction[0] for instruction in instructions.values()]
    )
    result["execution_dates"] = pd.DatetimeIndex(instructions.keys())
    return result


def run_annual_universe_benchmark(
    rets: pd.DataFrame,
    universe: pd.DataFrame,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    cost_bps: float = 0.0,
) -> dict:
    """Equal-weight each year's declared universe and hold it for the year.

    The portfolio is initialized at the close of ``start``.  At a calendar-year
    transition, the new membership is traded at the close of the first exchange
    session in that year (one execution session after the old year's data became
    final) and earns returns from the next session.  Between annual rebalances,
    weights drift naturally; this is buy-and-hold, not daily re-equal-weighting.

    ``gross`` is the cost-free declared benchmark.  If ``cost_bps`` is nonzero,
    ``net`` is the same annual schedule with explicit transaction costs.
    """
    required = {"year", "ticker"}
    if not isinstance(universe, pd.DataFrame) or not required.issubset(universe.columns):
        raise BacktestDataError("universe must contain year and ticker columns")
    if universe.empty:
        raise BacktestDataError("universe is empty")

    clean_rets = _validated_returns(rets)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts not in clean_rets.index or end_ts not in clean_rets.index:
        raise BacktestDataError("benchmark start and end must be exchange sessions")
    if end_ts < start_ts:
        raise ValueError("benchmark end precedes start")
    days = clean_rets.index[
        (clean_rets.index >= start_ts) & (clean_rets.index <= end_ts)
    ]

    membership = universe.loc[:, ["year", "ticker"]].copy()
    if membership[["year", "ticker"]].isna().any().any():
        raise BacktestDataError("universe contains missing year or ticker values")
    if membership.duplicated(["year", "ticker"]).any():
        raise BacktestDataError("universe contains duplicate (year, ticker) rows")
    membership["year"] = membership["year"].astype(int)
    members_by_year = {
        int(year): sorted(group["ticker"].tolist())
        for year, group in membership.groupby("year")
    }

    rebalance_days = [days[0]]
    rebalance_days.extend(
        days[i] for i in range(1, len(days)) if days[i].year != days[i - 1].year
    )
    instructions: dict[pd.Timestamp, tuple[pd.Timestamp, list[str], bool]] = {}
    for day in rebalance_days:
        if day.year not in members_by_year:
            raise BacktestDataError(f"universe has no membership for {day.year}")
        instructions[day] = (day, members_by_year[day.year], False)

    result = _simulate(
        clean_rets,
        days,
        instructions,
        top_k=1,       # unused for exact-membership instructions
        buffer_k=1,    # unused for exact-membership instructions
        cost_bps=cost_bps,
    )
    result["execution_dates"] = pd.DatetimeIndex(instructions.keys())
    return result
