"""Phase 3: bounded, net-of-cost V2 backtest against executable benchmarks.

Strategies:
  v2_net / v2_gross         top-10 V2, top-15 buffer, 7.5 bps/side
  naive_momentum_net        same engine/costs, score = mom_126_skip5
  ew_universe_buy_hold      annual declared membership, equal-weight at entry,
                            naturally drifting between annual rebalances
  ew_universe_buy_hold_net  identical annual schedule with transaction costs
  spy_buy_hold              SPY bought at the first comparison-day close

All series use one exact exchange-session window.  Missing benchmark returns
are errors; no series is extended or patched with zero returns.

Run from project root: ``python run_phase3.py``
Outputs: data/processed/backtest_report.txt, backtest_curves.csv,
         backtest_holdings.csv, backtest_transactions.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath
from src.features.build_features import HORIZON, EXEC_LAG
from src.backtest.engine import (
    BacktestDataError,
    run_annual_universe_benchmark,
    run_backtest,
)
from src.backtest.metrics import active_report_line, report_line, year_table

TOP_K = 10
BUFFER_K = 15


def _common_executable_index(rets: pd.DataFrame, *results: dict) -> pd.DatetimeIndex:
    """Return the complete exchange-session range common to every result."""
    if not results:
        raise ValueError("at least one backtest result is required")
    starts = [result["net"].index.min() for result in results]
    ends = [result["net"].index.max() for result in results]
    start = max(starts)
    end = min(ends)
    if pd.isna(start) or pd.isna(end) or end < start:
        raise BacktestDataError("strategy backtests have no common executable period")

    index = pd.DatetimeIndex(rets.index)
    common = index[(index >= start) & (index <= end)]
    if len(common) == 0:
        raise BacktestDataError("common executable period is empty")
    for number, result in enumerate(results, start=1):
        missing = common.difference(result["net"].index)
        if len(missing):
            raise BacktestDataError(
                f"strategy result {number} is missing {len(missing)} exchange sessions "
                "inside the common period"
            )
    return common


def _exact_slice(series: pd.Series, index: pd.DatetimeIndex, name: str) -> pd.Series:
    """Slice without imputation and reject any missing/non-finite observation."""
    missing_dates = index.difference(series.index)
    if len(missing_dates):
        raise BacktestDataError(
            f"{name} is missing {len(missing_dates)} dates in the comparison period"
        )
    out = series.loc[index].astype(float).rename(name)
    if out.isna().any() or not np.isfinite(out.to_numpy()).all():
        bad = out.index[out.isna() | ~np.isfinite(out.to_numpy())]
        sample = ", ".join(str(day.date()) for day in bad[:5])
        raise BacktestDataError(f"{name} has missing/non-finite returns on {sample}")
    return out


def _terminal_return(series: pd.Series) -> float:
    return float((1.0 + series).prod() - 1.0)


def _annualized_turnover(turnover: pd.Series, n_days: int) -> float:
    if n_days <= 0 or turnover.empty:
        return np.nan
    return float(turnover.sum() * 252.0 / n_days)


def main() -> None:
    cfg = load_config()
    cost_bps = float(cfg["costs"]["per_side_bps"])

    panel = pd.read_parquet(abspath(cfg["data"]["panel_file"]))
    panel["date"] = pd.to_datetime(panel["date"])
    rets = panel.pivot(index="date", columns="ticker", values="ret_1d").sort_index()

    universe = pd.read_csv(abspath(cfg["data"]["universe_file"]))
    preds = pd.read_parquet(abspath("data/processed/predictions_v2_alpha.parquet"))
    preds["date"] = pd.to_datetime(preds["date"])

    feats = pd.read_parquet(abspath("data/processed/features.parquet"))
    feats["date"] = pd.to_datetime(feats["date"])
    mom = feats[feats["date"].isin(preds["date"].unique())][
        ["date", "ticker", "mom_126_skip5"]
    ].rename(columns={"mom_126_skip5": "score"})

    print("Running V2 strategy...")
    v2 = run_backtest(
        rets,
        preds[["date", "ticker", "score"]],
        TOP_K,
        BUFFER_K,
        cost_bps,
        HORIZON,
        EXEC_LAG,
    )
    print("Running naive momentum benchmark...")
    naive = run_backtest(
        rets, mom, TOP_K, BUFFER_K, cost_bps, HORIZON, EXEC_LAG
    )

    common_index = _common_executable_index(rets, v2, naive)
    start, end = common_index[0], common_index[-1]

    print("Running annual-universe equal-weight buy-and-hold benchmark...")
    ew = run_annual_universe_benchmark(
        rets, universe, start, end, cost_bps=cost_bps
    )

    if "SPY" not in rets.columns:
        raise BacktestDataError("SPY is absent from the return matrix")
    spy = _exact_slice(rets["SPY"], common_index, "spy_buy_hold")
    # Every portfolio is initialized at the first comparison-day close.  SPY
    # therefore earns no pre-entry return on that first row, just like V2/EW.
    spy.iloc[0] = 0.0

    series = {
        "v2_net": _exact_slice(v2["net"], common_index, "v2_net"),
        "v2_gross": _exact_slice(v2["gross"], common_index, "v2_gross"),
        "naive_momentum_net": _exact_slice(
            naive["net"], common_index, "naive_momentum_net"
        ),
        "ew_universe_buy_hold": _exact_slice(
            ew["gross"], common_index, "ew_universe_buy_hold"
        ),
        "ew_universe_buy_hold_net": _exact_slice(
            ew["net"], common_index, "ew_universe_buy_hold_net"
        ),
        "spy_buy_hold": spy,
    }
    curves = pd.DataFrame(series, index=common_index)
    if not curves.index.equals(common_index) or curves.isna().any().any():
        raise BacktestDataError("comparison curves are not exactly aligned")

    v2_turnover = v2["turnover"]["turnover"]
    naive_turnover = naive["turnover"]["turnover"]
    ew_turnover = ew["turnover"]["turnover"]
    v2_cost_drag = _terminal_return(series["v2_gross"]) - _terminal_return(series["v2_net"])
    ew_cost_drag = (
        _terminal_return(series["ew_universe_buy_hold"])
        - _terminal_return(series["ew_universe_buy_hold_net"])
    )

    lines = [
        f"Phase 3 backtest  |  top-{TOP_K}, buffer {BUFFER_K}, "
        f"{cost_bps:g}bps/side, signal every {HORIZON} exchange sessions, "
        f"exec lag {EXEC_LAG} session",
        f"common executable period {start.date()} to {end.date()}  "
        f"({len(common_index)} exchange sessions)",
        "Missing held returns and benchmark quotes: fail closed (no 0% imputation)",
        "",
        *(report_line(name, returns) for name, returns in series.items()),
        "",
        "Paired active-return diagnostics:",
        active_report_line(
            "v2_net minus naive_momentum_net",
            series["v2_net"],
            series["naive_momentum_net"],
            hac_lag=HORIZON,
        ),
        active_report_line(
            "v2_net minus EW cost-free",
            series["v2_net"],
            series["ew_universe_buy_hold"],
            hac_lag=HORIZON,
        ),
        active_report_line(
            "v2_net minus EW costed",
            series["v2_net"],
            series["ew_universe_buy_hold_net"],
            hac_lag=HORIZON,
        ),
        "",
        f"v2 turnover: mean {v2_turnover.mean():.1%}/rebalance, "
        f"{_annualized_turnover(v2_turnover, len(common_index)):.1f}x NAV/year "
        f"traded; exact terminal cost drag {v2_cost_drag:.2%}",
        f"naive momentum turnover: mean {naive_turnover.mean():.1%}/rebalance, "
        f"{_annualized_turnover(naive_turnover, len(common_index)):.1f}x NAV/year traded",
        f"annual EW turnover: mean {ew_turnover.mean():.1%}/rebalance; "
        f"exact terminal cost drag {ew_cost_drag:.2%}",
        "",
        "By-year returns:",
        year_table(series),
    ]
    report = "\n".join(lines)
    print("\n" + report)

    with open(abspath("data/processed/backtest_report.txt"), "w") as handle:
        handle.write(report + "\n")
    curves.to_csv(abspath("data/processed/backtest_curves.csv"))
    pd.DataFrame(
        [
            (date, ",".join(holdings))
            for date, holdings in v2["holdings"]
            if start <= date <= end
        ],
        columns=["date", "holdings"],
    ).to_csv(abspath("data/processed/backtest_holdings.csv"), index=False)
    transactions = pd.concat(
        [
            v2["turnover"].assign(strategy="v2"),
            naive["turnover"].assign(strategy="naive_momentum"),
            ew["turnover"].assign(strategy="ew_universe"),
        ],
        ignore_index=True,
    )
    transactions = transactions[
        (transactions["date"] >= start) & (transactions["date"] <= end)
    ].sort_values(["date", "strategy"], kind="mergesort")
    transactions.to_csv(
        abspath("data/processed/backtest_transactions.csv"), index=False
    )
    print(
        "\nSaved backtest_report.txt, backtest_curves.csv, "
        "backtest_holdings.csv, backtest_transactions.csv"
    )


if __name__ == "__main__":
    main()
