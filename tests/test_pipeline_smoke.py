"""End-to-end synthetic smoke test for the corrected research pipeline."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.backtest.engine import (  # noqa: E402
    run_annual_universe_benchmark,
    run_backtest,
)
from src.features.build_features import (  # noqa: E402
    EXEC_LAG,
    HORIZON,
    build_feature_table,
)
from src.models.baseline import FOCUSED, walk_forward  # noqa: E402


class CorrectedPipelineSmokeTest(unittest.TestCase):
    def test_full_pipeline_scores_unlabeled_tail_and_backtests(self):
        """Exercise panel -> features -> walk-forward scores -> portfolios."""
        rng = np.random.default_rng(20260706)
        dates = pd.bdate_range("2018-01-02", periods=1150)
        market = rng.normal(0.0002, 0.008, len(dates))
        market[0] = np.nan

        rows: list[pd.DataFrame] = []
        spy_volume = 80_000_000 * (1.0 + 0.05 * np.sin(np.arange(len(dates)) / 17.0))
        rows.append(pd.DataFrame({
            "date": dates,
            "ticker": "SPY",
            "ret_1d": market,
            "dollar_volume": spy_volume,
        }))

        tickers = [f"T{number:02d}" for number in range(24)]
        time = np.arange(len(dates))
        for number, ticker in enumerate(tickers):
            idiosyncratic = rng.normal(0.0, 0.010 + number * 0.00005, len(dates))
            returns = (0.75 + number / 100.0) * np.nan_to_num(market) + idiosyncratic
            returns[0] = np.nan
            dollar_volume = (
                (8_000_000 + number * 250_000)
                * (1.0 + 0.08 * np.sin(time / (11.0 + number / 10.0)))
                * np.exp(rng.normal(0.0, 0.02, len(dates)))
            )
            rows.append(pd.DataFrame({
                "date": dates,
                "ticker": ticker,
                "ret_1d": returns,
                "dollar_volume": dollar_volume,
            }))

        panel = pd.concat(rows, ignore_index=True)
        years = sorted(set(dates.year))
        universe = pd.DataFrame(
            [(year, ticker) for year in years for ticker in tickers],
            columns=["year", "ticker"],
        )

        features = build_feature_table(panel, universe)
        self.assertEqual(features["date"].max(), dates[-1])
        self.assertTrue(features.loc[features["date"] == dates[-1], "label_z"].isna().all())

        predictions = walk_forward(
            features,
            FOCUSED,
            "label_alpha_z",
            HORIZON + EXEC_LAG,
        )
        self.assertFalse(predictions.empty)
        self.assertEqual(predictions["date"].max(), features["date"].max())
        self.assertTrue(predictions.loc[
            predictions["date"] == predictions["date"].max(), "label"
        ].isna().all())

        returns = panel.pivot(index="date", columns="ticker", values="ret_1d")
        strategy = run_backtest(
            returns,
            predictions[["date", "ticker", "score"]],
            top_k=5,
            buffer_k=8,
            cost_bps=7.5,
            rebal_stride=HORIZON,
            exec_lag=EXEC_LAG,
        )
        self.assertFalse(strategy["net"].empty)
        self.assertFalse(strategy["net"].isna().any())
        self.assertLessEqual(strategy["net"].index[-1], dates[-1])

        benchmark = run_annual_universe_benchmark(
            returns,
            universe,
            strategy["net"].index[0],
            strategy["net"].index[-1],
            cost_bps=7.5,
        )
        self.assertTrue(benchmark["net"].index.equals(strategy["net"].index))
        self.assertFalse(benchmark["net"].isna().any())


if __name__ == "__main__":
    unittest.main()
