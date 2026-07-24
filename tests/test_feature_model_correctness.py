"""Focused regression tests for feature-history and walk-forward leakage."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.features.build_features import (
    FEATURES,
    _per_ticker,
    build_feature_table,
)
from src.models import baseline


class FeatureHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2018-01-01", "2021-12-31")
        spy_return = 0.0002 + 0.008 * rng.normal(size=len(dates))
        frames = [pd.DataFrame({
            "date": dates,
            "ticker": "SPY",
            "ret_1d": spy_return,
            "dollar_volume": 1e10 * (
                1 + 0.10 * np.sin(np.arange(len(dates)) / 20)
            ),
        })]
        for number in range(20):
            returns = (
                0.0001
                + (0.60 + number / 100) * spy_return
                + (0.004 + number / 10000) * rng.normal(size=len(dates))
            )
            volume = 1e8 * (1 + number / 20) * (
                1
                + 0.15 * np.sin(np.arange(len(dates)) / (13 + number / 10))
                + 0.05 * rng.normal(size=len(dates))
            )
            frames.append(pd.DataFrame({
                "date": dates,
                "ticker": f"T{number:02}",
                "ret_1d": returns,
                "dollar_volume": volume,
            }))

        cls.panel = pd.concat(frames, ignore_index=True)
        cls.universe = pd.DataFrame(
            [(year, f"T{number:02}")
             for year in (2019, 2021)
             for number in range(20)],
            columns=["year", "ticker"],
        )
        # Deliberately unsorted: chronological behavior must not depend on
        # input row order.
        cls.features = build_feature_table(
            cls.panel.sample(frac=1, random_state=3), cls.universe
        )

    def test_full_history_precedes_membership_filter(self):
        reentry = self.features[self.features["date"].dt.year.eq(2021)]
        self.assertEqual(reentry["date"].min(), pd.Timestamp("2021-01-01"))

        # The final 2019 signal's label uses returns in non-member year 2020;
        # it must not disappear merely because membership changes at year-end.
        final_2019 = (self.features[self.features["date"].dt.year.eq(2019)]
                      .sort_values("date").groupby("ticker").tail(1))
        self.assertEqual(len(final_2019), 20)
        self.assertTrue(final_2019["label_z"].notna().all())

    def test_unmatured_labels_do_not_remove_prediction_rows(self):
        final_date = self.features["date"].max()
        tail = self.features[self.features["date"].eq(final_date)]
        self.assertEqual(len(tail), 20)
        self.assertTrue(tail[FEATURES].notna().all().all())
        self.assertTrue(tail["label_z"].isna().all())

    def test_rsi_zero_loss_boundaries(self):
        dates = pd.bdate_range("2020-01-01", periods=300)
        spy = pd.Series(np.linspace(-0.01, 0.01, len(dates)), index=dates)
        rising = pd.DataFrame({
            "ret_1d": np.full(len(dates), 0.001),
            "dollar_volume": np.arange(len(dates)) + 100,
        }, index=dates)
        flat = rising.assign(ret_1d=0.0)
        self.assertEqual(_per_ticker(rising, spy)["rsi_14"].iloc[-1], 100.0)
        self.assertEqual(_per_ticker(flat, spy)["rsi_14"].iloc[-1], 50.0)

    def test_duplicate_ticker_dates_fail_loudly(self):
        duplicated = pd.concat([self.panel, self.panel.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_feature_table(duplicated, self.universe)


class WalkForwardTests(unittest.TestCase):
    @staticmethod
    def _features():
        dates = pd.bdate_range("2022-01-03", periods=25)
        rows = []
        for date_number, date in enumerate(dates):
            for ticker_number in range(20):
                x = date_number + ticker_number / 1000
                label = 0.25 * x
                if date_number >= 22:
                    label = np.nan
                rows.append((date, f"T{ticker_number:02}", x, label))
        return pd.DataFrame(rows, columns=["date", "ticker", "x", "target"])

    def test_walk_forward_purges_inner_fit_and_scores_unlabeled_tail(self):
        calls = []
        original_ridge_fit = baseline.ridge_fit

        def recording_fit(X, y, lam):
            calls.append(X.copy())
            return original_ridge_fit(X, y, lam)

        with patch.multiple(
            baseline,
            TRAIN_DAYS=12,
            STEP_DAYS=3,
            VAL_DAYS=4,
            LAMBDAS=[1.0],
        ), patch.object(baseline, "ridge_fit", side_effect=recording_fit):
            predictions = baseline.walk_forward(
                self._features(), ["x"], "target", gap=2
            )

        # First outer train dates are 0..11. Inner validation is 8..11,
        # dates 6..7 are purged, so the first ridge fit sees only dates 0..5.
        self.assertTrue(calls)
        self.assertLess(calls[0].max(), 6)

        final_date = predictions["date"].max()
        final_rows = predictions[predictions["date"].eq(final_date)]
        self.assertEqual(len(final_rows), 20)
        self.assertTrue(final_rows["label"].isna().all())

    def test_daily_ic_counts_complete_pairs(self):
        first = pd.Timestamp("2024-01-02")
        second = pd.Timestamp("2024-01-03")
        frame = pd.DataFrame({
            "date": [first] * 25 + [second] * 20,
            "score": list(range(25)) + list(range(20)),
            "target": list(range(19)) + [np.nan] * 6 + list(range(20)),
        })
        ic = baseline.daily_ic(frame, "target")
        self.assertNotIn(first, ic.index)
        self.assertAlmostEqual(ic.loc[second], 1.0)

    def test_report_handles_no_mature_ic(self):
        frame = pd.DataFrame({
            "date": [pd.Timestamp("2024-01-02")],
            "ticker": ["T00"],
            "score": [1.0],
            "label": [np.nan],
            "lambda": [1.0],
        })
        report = baseline.report_block("test", frame, stride=5)
        self.assertIn("t-stat(naive) n/a", report)
        self.assertIn("all 5 offsets", report)


if __name__ == "__main__":
    unittest.main()
