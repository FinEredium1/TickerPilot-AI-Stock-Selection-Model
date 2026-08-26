"""Track B shadow-ledger tests: frozen selection rule, no-look-ahead fills,
append-only refusals, cost arithmetic, outcome accrual, gate reporting.

Synthetic DataFrames only (the sandbox cannot read parquet).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.shadow.momentum_ledger import (  # noqa: E402
    FILL_COLUMNS,
    LedgerError,
    OUTCOME_COLUMNS,
    SIGNAL_COLUMNS,
    accrue_outcomes,
    accrue_session,
    emit_signal,
    gate_status,
    momentum_scores,
    next_session,
    record_fills,
    select_holdings,
    signal_date_for,
    turnover_and_costs,
)

N_SESSIONS = 200
CAL = pd.bdate_range("2025-01-02", periods=N_SESSIONS)


def synthetic_panel(n_tickers: int = 20, gap_ticker: str | None = None,
                    gap_session: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SPY plus ``n_tickers`` names with deterministic, strictly ordered drifts
    so momentum ranks are known exactly: T00 fastest ... T19 slowest."""
    frames = []
    for i in range(n_tickers):
        ticker = f"T{i:02d}"
        dates = CAL
        if ticker == gap_ticker and gap_session is not None:
            dates = CAL.delete(gap_session)
        drift = 0.002 - 0.0001 * i          # monotone in i
        close = 100 * np.cumprod(np.full(len(dates), 1 + drift))
        frames.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "open": close * 0.999,
            "close": close, "adj_close": close, "volume": 1e6,
            "dollar_volume": close * 1e6,
        }))
    spy_close = 100 * np.cumprod(np.full(len(CAL), 1.0005))
    frames.append(pd.DataFrame({
        "date": CAL, "ticker": "SPY", "open": spy_close * 0.999,
        "close": spy_close, "adj_close": spy_close, "volume": 1e6,
        "dollar_volume": spy_close * 1e6,
    }))
    panel = pd.concat(frames, ignore_index=True)
    panel["ret_1d"] = panel.groupby("ticker")["adj_close"].pct_change(fill_method=None)
    universe = pd.DataFrame([(y, f"T{i:02d}")
                             for y in sorted({d.year for d in CAL})
                             for i in range(n_tickers)],
                            columns=["year", "ticker"])
    return panel, universe


class ScoreTests(unittest.TestCase):
    def test_ranks_follow_drift_and_exclude_benchmark(self) -> None:
        panel, _ = synthetic_panel()
        scores = momentum_scores(panel, CAL[-1])
        self.assertNotIn("SPY", scores.index)
        self.assertEqual(list(scores.index[:3]), ["T00", "T01", "T02"])
        self.assertTrue(scores.is_monotonic_decreasing)

    def test_no_lookahead_boundary(self) -> None:
        """A score at date t must ignore every row after t."""
        panel, _ = synthetic_panel()
        early = CAL[150]
        full = momentum_scores(panel, early)
        truncated = momentum_scores(panel[panel["date"] <= early], early)
        pd.testing.assert_series_equal(full, truncated)

    def test_session_gap_invalidates_score(self) -> None:
        panel, _ = synthetic_panel(gap_ticker="T00", gap_session=180)
        scores = momentum_scores(panel, CAL[-1])
        self.assertNotIn("T00", scores.index)      # window spans the gap
        self.assertIn("T01", scores.index)

    def test_non_session_asof_rejected(self) -> None:
        panel, _ = synthetic_panel()
        with self.assertRaises(LedgerError):
            momentum_scores(panel, pd.Timestamp("2025-01-04"))  # a Saturday


class SelectionTests(unittest.TestCase):
    SCORES = pd.Series({f"T{i:02d}": 1.0 - i / 100 for i in range(20)})

    def test_cold_start_takes_top_k(self) -> None:
        holdings = select_holdings(self.SCORES, [])
        self.assertEqual(holdings, [f"T{i:02d}" for i in range(10)])

    def test_incumbent_inside_buffer_is_retained(self) -> None:
        # T12 is ranked 13th: outside top-10 but inside top-15 -> kept.
        holdings = select_holdings(self.SCORES, ["T12"])
        self.assertIn("T12", holdings)
        self.assertEqual(len(holdings), 10)
        self.assertNotIn("T09", holdings)   # the marginal slot it displaces

    def test_incumbent_outside_buffer_is_dropped(self) -> None:
        holdings = select_holdings(self.SCORES, ["T17"])
        self.assertNotIn("T17", holdings)
        self.assertEqual(holdings, [f"T{i:02d}" for i in range(10)])

    def test_stability_when_nothing_moves(self) -> None:
        prior = [f"T{i:02d}" for i in range(10)]
        self.assertEqual(select_holdings(self.SCORES, prior), prior)


class TimingTests(unittest.TestCase):
    def test_signal_date_is_last_session_of_week(self) -> None:
        cal = pd.DatetimeIndex(CAL)
        # Wednesday 2025-01-08 -> that week's last session so far
        asof = pd.Timestamp("2025-01-08")
        self.assertEqual(signal_date_for(cal, asof), asof)
        friday = pd.Timestamp("2025-01-10")
        self.assertEqual(signal_date_for(cal, friday), friday)
        # Sunday: falls back to Friday
        self.assertEqual(signal_date_for(cal, pd.Timestamp("2025-01-12")), friday)

    def test_next_session_is_strictly_after(self) -> None:
        cal = pd.DatetimeIndex(CAL)
        friday = pd.Timestamp("2025-01-10")
        self.assertEqual(next_session(cal, friday), pd.Timestamp("2025-01-13"))
        self.assertIsNone(next_session(cal, cal[-1]))


class CostTests(unittest.TestCase):
    def test_two_sided_turnover_charged_once_per_side(self) -> None:
        before = pd.Series({"A": 0.5, "B": 0.5})
        after = pd.Series({"A": 0.5, "C": 0.5})
        traded, cost = turnover_and_costs(before, after, 7.5)
        self.assertAlmostEqual(traded.sum(), 1.0)          # sell B + buy C
        self.assertAlmostEqual(cost, 1.0 * 7.5 / 10_000)

    def test_cold_start_costs_one_side(self) -> None:
        traded, cost = turnover_and_costs(
            pd.Series(dtype=float), pd.Series({"A": 1.0}), 7.5)
        self.assertAlmostEqual(cost, 7.5 / 10_000)


class AccrualTests(unittest.TestCase):
    def test_drift_and_renormalization(self) -> None:
        weights = pd.Series({"A": 0.5, "B": 0.5})
        rets = pd.Series({"A": 0.10, "B": -0.10})
        after, gross = accrue_session(weights, rets)
        self.assertAlmostEqual(gross, 0.0)
        self.assertAlmostEqual(after["A"], 0.55 / 1.0)
        self.assertAlmostEqual(after.sum(), 1.0)

    def test_missing_return_for_held_name_is_an_error(self) -> None:
        with self.assertRaises(LedgerError):
            accrue_session(pd.Series({"A": 1.0}), pd.Series({"B": 0.01}))


class LedgerFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.panel, self.universe = synthetic_panel()
        self.calendar = pd.DatetimeIndex(CAL)
        self.returns = self.panel.pivot(index="date", columns="ticker",
                                        values="ret_1d").sort_index()
        self.opens = self.panel.pivot(index="date", columns="ticker",
                                      values="open").sort_index()
        self.closes = self.panel.pivot(index="date", columns="ticker",
                                       values="close").sort_index()
        self.empty_signals = pd.DataFrame(columns=SIGNAL_COLUMNS)
        self.empty_fills = pd.DataFrame(columns=FILL_COLUMNS)

    def test_emit_then_fill_then_accrue(self) -> None:
        signal_date = CAL[150]
        signals = emit_signal(self.panel, self.universe, self.empty_signals,
                              self.empty_fills, signal_date, self.calendar, "RUN1")
        self.assertEqual(len(signals), 10)
        self.assertTrue((signals["action"] == "buy").all())
        self.assertEqual(signals["fill_session"].iloc[0], str(CAL[151].date()))
        self.assertAlmostEqual(signals["weight_target"].sum(), 1.0, places=6)

        fills = record_fills(self.opens, self.closes, signals,
                             self.empty_fills, 7.5, "RUN1")
        self.assertEqual(len(fills), 10)
        self.assertAlmostEqual(fills["cost_frac"].sum(), 7.5 / 10_000, places=9)
        # open_gap_bps compares the NEXT session's open with the signal
        # close, so it carries the overnight move as well as the 0.999
        # open factor. Verify it exactly against the panel for one name.
        row = fills[fills["ticker"] == "T00"].iloc[0]
        expected = (self.opens.at[CAL[151], "T00"]
                    / self.closes.at[CAL[150], "T00"] - 1.0) * 10_000
        self.assertAlmostEqual(row["open_gap_bps"], expected, places=6)
        self.assertTrue(np.isfinite(fills["open_gap_bps"]).all())

        outcomes = accrue_outcomes(self.returns, self.universe, fills,
                                   pd.DataFrame(columns=OUTCOME_COLUMNS), "RUN1")
        self.assertGreater(len(outcomes), 0)
        first = outcomes.iloc[0]
        self.assertEqual(first["date"], str(CAL[151].date()))
        # Cost lands on the fill session; the book earns from its close.
        self.assertAlmostEqual(first["cost_frac"], 7.5 / 10_000, places=9)
        self.assertAlmostEqual(first["port_gross_ret"], 0.0, places=12)
        self.assertLess(first["port_net_ret"], 0.0)
        self.assertGreater(outcomes.iloc[1]["port_gross_ret"], 0.0)

    def test_re_emitting_a_signal_date_is_refused(self) -> None:
        signal_date = CAL[150]
        signals = emit_signal(self.panel, self.universe, self.empty_signals,
                              self.empty_fills, signal_date, self.calendar, "RUN1")
        with self.assertRaises(LedgerError):
            emit_signal(self.panel, self.universe, signals, self.empty_fills,
                        signal_date, self.calendar, "RUN2")

    def test_fills_are_never_duplicated(self) -> None:
        signals = emit_signal(self.panel, self.universe, self.empty_signals,
                              self.empty_fills, CAL[150], self.calendar, "RUN1")
        fills = record_fills(self.opens, self.closes, signals,
                             self.empty_fills, 7.5, "RUN1")
        again = record_fills(self.opens, self.closes, signals, fills, 7.5, "RUN2")
        self.assertTrue(again.empty)

    def test_signal_without_price_data_yet_is_not_filled(self) -> None:
        """A signal on the last known session has no fill session -> no fill."""
        signals = emit_signal(self.panel, self.universe, self.empty_signals,
                              self.empty_fills, CAL[-1], self.calendar, "RUN1")
        self.assertEqual(signals["fill_session"].iloc[0], "")
        fills = record_fills(self.opens, self.closes, signals,
                             self.empty_fills, 7.5, "RUN1")
        self.assertTrue(fills.empty)

    def test_second_rebalance_uses_prior_holdings_and_buffer(self) -> None:
        s1 = emit_signal(self.panel, self.universe, self.empty_signals,
                         self.empty_fills, CAL[150], self.calendar, "RUN1")
        f1 = record_fills(self.opens, self.closes, s1, self.empty_fills, 7.5, "RUN1")
        s2 = emit_signal(self.panel, self.universe, s1, f1,
                         CAL[155], self.calendar, "RUN2")
        # Deterministic drifts mean the same top-10 -> all holds, zero turnover.
        self.assertTrue((s2["action"] == "hold").all())
        f2 = record_fills(self.opens, self.closes,
                          pd.concat([s1, s2], ignore_index=True), f1, 7.5, "RUN2")
        self.assertAlmostEqual(f2["cost_frac"].sum(), 0.0, places=12)

    def test_accrual_resumes_after_last_recorded_session(self) -> None:
        signals = emit_signal(self.panel, self.universe, self.empty_signals,
                              self.empty_fills, CAL[150], self.calendar, "RUN1")
        fills = record_fills(self.opens, self.closes, signals,
                             self.empty_fills, 7.5, "RUN1")
        first = accrue_outcomes(self.returns, self.universe, fills,
                                pd.DataFrame(columns=OUTCOME_COLUMNS), "RUN1")
        partial = first.iloc[:3]
        rest = accrue_outcomes(self.returns, self.universe, fills, partial, "RUN2")
        self.assertEqual(rest["date"].iloc[0], first["date"].iloc[3])
        self.assertEqual(len(partial) + len(rest), len(first))


class GateTests(unittest.TestCase):
    def test_empty_and_populated_reports(self) -> None:
        self.assertEqual(gate_status(pd.DataFrame(columns=OUTCOME_COLUMNS))["weeks"], 0)
        dates = pd.bdate_range("2025-01-06", periods=30)
        outcomes = pd.DataFrame({
            "run_utc": "R", "date": [str(d.date()) for d in dates],
            "n_holdings": 10, "port_gross_ret": 0.001,
            "cost_frac": [0.00075] + [0.0] * 29, "port_net_ret": 0.001,
            "ew_ret": 0.0005, "spy_ret": 0.0004,
            "active_net_vs_ew": 0.0005, "active_net_vs_spy": 0.0006,
        })
        status = gate_status(outcomes)
        self.assertEqual(status["weeks"], 6)
        self.assertFalse(status["capital_authorized"])
        self.assertEqual(status["decision_weeks_remaining"], 104 - 6)
        # 2x costs must be strictly worse than headline net
        self.assertLess(status["mean_weekly_active_vs_ew_2x_costs"],
                        status["mean_weekly_active_vs_ew"])


if __name__ == "__main__":
    unittest.main()
