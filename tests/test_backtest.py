"""Focused synthetic tests for the Phase 3 accounting and benchmark rules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from run_phase3 import _common_executable_index, _exact_slice  # noqa: E402
from src.backtest.engine import (  # noqa: E402
    BacktestDataError,
    MissingReturnError,
    run_annual_universe_benchmark,
    run_backtest,
)
from src.backtest.metrics import (  # noqa: E402
    active_stats,
    hac_mean_t,
    perf_stats,
    year_table,
)


def _score_rows(dates: list[pd.Timestamp], leader_by_date=None) -> pd.DataFrame:
    rows = []
    leader_by_date = leader_by_date or {}
    for date in dates:
        leader = leader_by_date.get(date, "A")
        other = "B" if leader == "A" else "A"
        rows.extend([
            {"date": date, "ticker": leader, "score": 1.0},
            {"date": date, "ticker": other, "score": 0.0},
        ])
    return pd.DataFrame(rows)


class StrategyEngineTests(unittest.TestCase):
    def test_schedule_uses_exchange_sessions_not_surviving_score_rows(self):
        calendar = pd.bdate_range("2020-01-02", periods=20)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        # A missing nonscheduled score date must not shift later rebalances.
        score_dates = [day for day in calendar[:11] if day != calendar[2]]
        result = run_backtest(
            rets,
            _score_rows(score_dates),
            top_k=1,
            buffer_k=1,
            cost_bps=0.0,
            rebal_stride=5,
            exec_lag=1,
        )

        self.assertEqual(
            list(result["signal_dates"]),
            [calendar[0], calendar[5], calendar[10]],
        )
        self.assertEqual(
            [date for date, _ in result["holdings"]],
            [calendar[1], calendar[6], calendar[11]],
        )

    def test_run_ends_after_final_complete_holding_interval(self):
        calendar = pd.bdate_range("2020-01-02", periods=30)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        scores = _score_rows(list(calendar[:11]))
        result = run_backtest(
            rets, scores, top_k=1, buffer_k=1, cost_bps=0.0,
            rebal_stride=5, exec_lag=1,
        )

        self.assertEqual(result["net"].index[0], calendar[1])
        self.assertEqual(result["net"].index[-1], calendar[16])
        self.assertLess(result["net"].index[-1], calendar[-1])

    def test_missing_held_return_fails_closed(self):
        calendar = pd.bdate_range("2020-01-02", periods=8)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        rets.loc[calendar[2], "A"] = np.nan
        scores = _score_rows([calendar[0]])

        with self.assertRaisesRegex(MissingReturnError, r"2020-01-06.*A"):
            run_backtest(
                rets, scores, top_k=1, buffer_k=1, cost_bps=0.0,
                rebal_stride=5, exec_lag=1,
            )

    def test_missing_execution_close_fails_before_opening_position(self):
        calendar = pd.bdate_range("2020-01-02", periods=8)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        rets.loc[calendar[1], "A"] = np.nan

        with self.assertRaisesRegex(MissingReturnError, "no executable close.*A"):
            run_backtest(
                rets, _score_rows([calendar[0]]), top_k=1, buffer_k=1,
                cost_bps=0.0, rebal_stride=5, exec_lag=1,
            )

    def test_cost_is_charged_to_post_return_nav_with_cross_term(self):
        calendar = pd.bdate_range("2020-01-02", periods=8)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        rets.loc[calendar[3], "A"] = 0.10
        scores = _score_rows(
            [calendar[0], calendar[2]],
            {calendar[0]: "A", calendar[2]: "B"},
        )
        result = run_backtest(
            rets, scores, top_k=1, buffer_k=1, cost_bps=100.0,
            rebal_stride=2, exec_lag=1,
        )

        # Full replacement has turnover=2 and costs 2%.  On the +10% day,
        # exact net return is 1.10 * 0.98 - 1, not 10% - 2%.
        self.assertAlmostEqual(result["turnover"].iloc[1]["turnover"], 2.0)
        self.assertAlmostEqual(result["net"].loc[calendar[3]], 1.10 * 0.98 - 1.0)
        self.assertAlmostEqual(result["net_nav"].loc[calendar[3]], 0.99 * 1.10 * 0.98)

    def test_missing_scheduled_exchange_session_is_an_error(self):
        calendar = pd.bdate_range("2020-01-02", periods=20)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        score_dates = [day for day in calendar[:11] if day != calendar[5]]
        with self.assertRaisesRegex(BacktestDataError, "scheduled exchange session"):
            run_backtest(
                rets, _score_rows(score_dates), top_k=1, buffer_k=1,
                cost_bps=0.0, rebal_stride=5, exec_lag=1,
            )


class AnnualBenchmarkTests(unittest.TestCase):
    def test_annual_equal_weight_is_buy_and_hold_not_daily_rebalanced(self):
        calendar = pd.bdate_range("2020-01-02", periods=5)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A", "B"])
        rets.loc[calendar[1], "A"] = 1.0
        rets.loc[calendar[2], "B"] = 1.0
        universe = pd.DataFrame({"year": [2020, 2020], "ticker": ["A", "B"]})

        result = run_annual_universe_benchmark(
            rets, universe, calendar[0], calendar[-1], cost_bps=0.0
        )

        self.assertEqual(result["gross"].iloc[0], 0.0)
        self.assertAlmostEqual(result["gross"].iloc[1], 0.5)
        # After A doubles, weights drift to 2/3 A and 1/3 B.
        self.assertAlmostEqual(result["gross"].iloc[2], 1.0 / 3.0)

    def test_annual_benchmark_also_fails_on_missing_held_return(self):
        calendar = pd.bdate_range("2020-01-02", periods=4)
        rets = pd.DataFrame(0.0, index=calendar, columns=["A"])
        rets.loc[calendar[1], "A"] = np.nan
        universe = pd.DataFrame({"year": [2020], "ticker": ["A"]})

        with self.assertRaises(MissingReturnError):
            run_annual_universe_benchmark(
                rets, universe, calendar[0], calendar[-1], cost_bps=0.0
            )


class AlignmentAndMetricTests(unittest.TestCase):
    def test_common_period_is_complete_calendar_intersection(self):
        calendar = pd.bdate_range("2020-01-02", periods=10)
        rets = pd.DataFrame({"A": np.zeros(len(calendar))}, index=calendar)
        left = {"net": pd.Series(0.0, index=calendar[1:9])}
        right = {"net": pd.Series(0.0, index=calendar[2:])}

        common = _common_executable_index(rets, left, right)
        self.assertEqual(list(common), list(calendar[2:9]))

    def test_exact_slice_never_fills_a_missing_benchmark_date(self):
        calendar = pd.bdate_range("2020-01-02", periods=4)
        series = pd.Series(0.0, index=calendar.delete(2))
        with self.assertRaisesRegex(BacktestDataError, "missing 1 dates"):
            _exact_slice(series, calendar, "benchmark")

    def test_max_drawdown_includes_initial_capital(self):
        returns = pd.Series([-0.10, 0.05])
        self.assertAlmostEqual(perf_stats(returns)["MaxDD"], -0.10)

    def test_active_stats_are_paired_and_hac_is_finite(self):
        calendar = pd.bdate_range("2020-01-02", periods=30)
        benchmark = pd.Series(0.001, index=calendar)
        strategy = benchmark + pd.Series(
            np.tile([0.002, -0.001, 0.001], 10), index=calendar
        )

        stats = active_stats(strategy, benchmark, hac_lag=5)
        expected_active = (0.002 - 0.001 + 0.001) / 3 * 252
        self.assertAlmostEqual(stats["ActiveAnn"], expected_active)
        self.assertTrue(np.isfinite(stats["HACMeanT"]))
        self.assertTrue(np.isfinite(hac_mean_t(strategy - benchmark, 5)))

        with self.assertRaisesRegex(ValueError, "identical indexes"):
            active_stats(strategy.iloc[1:], benchmark, hac_lag=5)

    def test_year_table_works_without_dataframe_applymap(self):
        index = pd.bdate_range("2020-01-02", periods=2)
        table = year_table({"strategy": pd.Series([0.01, -0.01], index=index)})
        self.assertIn("strategy", table)
        self.assertIn("2020", table)


if __name__ == "__main__":
    unittest.main()
