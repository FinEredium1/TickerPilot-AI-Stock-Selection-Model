"""Focused regression tests for the Phase 1 reliability gates."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

import run_phase1  # noqa: E402
from src.ingest.build_panel import build_panel  # noqa: E402
from src.ingest.validate import validate  # noqa: E402
from src.utils.common import DEFAULT_CONFIG, load_candidates, load_config  # noqa: E402


def _config() -> dict:
    return {
        "validation": {
            "max_abs_daily_return": 0.50,
            "min_price": 1.0,
            "min_universe_coverage": 0.95,
            "calendar_ticker": "SPY",
            "stale_after_days": 30,
        }
    }


def _panel(dates: pd.DatetimeIndex, ticker: str) -> pd.DataFrame:
    return pd.DataFrame({
        "date": dates,
        "ticker": ticker,
        "close": 10.0,
        "adj_close": 10.0,
        "volume": 100,
        "ret_1d": 0.0,
    })


def _universe(tickers: list[str], year: int = 2020) -> pd.DataFrame:
    return pd.DataFrame({
        "year": year,
        "ticker": tickers,
        "rank": range(1, len(tickers) + 1),
        "median_dollar_volume": 1_000.0,
    })


class ConfigAndCandidatesTests(unittest.TestCase):
    def test_shipped_default_config_resolves_outside_code_directory(self) -> None:
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                cfg = load_config()
            finally:
                os.chdir(original)
        self.assertEqual(Path(DEFAULT_CONFIG), CODE_ROOT / "configs" / "default.yaml")
        self.assertEqual(cfg["data"]["panel_file"], "data/processed/panel.parquet")

    def test_malformed_candidate_status_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            path.write_text("ticker,status\nAAPL,Current Member\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "malformed status"):
                load_candidates(str(path))

    def test_candidate_filename_collision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            path.write_text("ticker,status\nBRK.B,current\nBRK_B,current\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same local price filename"):
                load_candidates(str(path))


class ValidationTests(unittest.TestCase):
    def test_selected_ticker_with_zero_rows_is_a_hard_failure(self) -> None:
        dates = pd.bdate_range("2020-01-02", periods=20)
        panel = pd.concat([_panel(dates, "SPY"), _panel(dates, "AAA")], ignore_index=True)
        hard, _ = validate(panel, _universe(["AAA", "MISSING"]), _config())
        self.assertTrue(any("MISSING has 0/20" in message for message in hard), hard)

    def test_large_selected_year_gap_is_hard_not_soft(self) -> None:
        dates = pd.bdate_range("2020-01-02", periods=20)
        panel = pd.concat([_panel(dates, "SPY"), _panel(dates[:18], "AAA")], ignore_index=True)
        hard, soft = validate(panel, _universe(["AAA"]), _config())
        self.assertTrue(any("AAA has 18/20" in message for message in hard), hard)
        self.assertFalse(any("AAA has 18/20" in message for message in soft), soft)

    def test_small_selected_year_gap_is_review_flag(self) -> None:
        dates = pd.bdate_range("2020-01-02", periods=20)
        panel = pd.concat([_panel(dates, "SPY"), _panel(dates[:19], "AAA")], ignore_index=True)
        hard, soft = validate(panel, _universe(["AAA"]), _config())
        self.assertFalse(any("AAA has" in message for message in hard), hard)
        self.assertTrue(any("AAA has 19/20" in message for message in soft), soft)


class PanelAndRunnerTests(unittest.TestCase):
    def test_candidate_mapping_preserves_dot_ticker(self) -> None:
        dates = pd.bdate_range("2020-01-02", periods=3)
        prices = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.0, 11.0, 12.0],
            "adj_close": [10.0, 11.0, 12.0],
            "volume": [100, 100, 100],
        }, index=dates)
        prices.index.name = "date"
        with tempfile.TemporaryDirectory() as directory:
            prices.to_parquet(Path(directory) / "BRK_B.parquet")
            panel = build_panel(directory, {"BRK_B.parquet": "BRK.B"})
        self.assertEqual(set(panel["ticker"]), {"BRK.B"})

    def test_phase1_propagates_validation_failure(self) -> None:
        results = [SimpleNamespace(returncode=0) for _ in range(3)]
        results.append(SimpleNamespace(returncode=1))
        with patch("run_phase1.subprocess.run", side_effect=results) as runner:
            with self.assertRaisesRegex(SystemExit, "src.ingest.validate failed"):
                run_phase1.main()
        self.assertEqual(runner.call_count, 4)


if __name__ == "__main__":
    unittest.main()
