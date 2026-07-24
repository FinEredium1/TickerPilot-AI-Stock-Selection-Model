"""Stage 0 tests: calendar utilities, sparse state carry-forward, expanding
scaling, and manifest hashing. No parquet dependency."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.features.calendar_utils import (  # noqa: E402
    CalendarError,
    coverage_report,
    reindex_to_sessions,
    session_calendar,
    valid_window_mask,
)
from src.external.state import availability_sessions, carry_forward  # noqa: E402
from src.external.scaling import apply_stats, compute_train_stats  # noqa: E402
from src.utils.manifest import sha256_file, write_manifest  # noqa: E402


def make_calendar(n: int = 40) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=n))


class CalendarTests(unittest.TestCase):
    def test_session_calendar_from_spy(self) -> None:
        cal = make_calendar()
        panel = pd.DataFrame({
            "date": list(cal) + list(cal[:10]),
            "ticker": ["SPY"] * len(cal) + ["AAA"] * 10,
        })
        out = session_calendar(panel, "SPY")
        self.assertTrue(out.equals(cal))

    def test_missing_calendar_ticker_raises(self) -> None:
        panel = pd.DataFrame({"date": make_calendar()[:5], "ticker": ["AAA"] * 5})
        with self.assertRaises(CalendarError):
            session_calendar(panel, "SPY")

    def test_reindex_inserts_gap_rows_inside_lifespan_only(self) -> None:
        cal = make_calendar(10)
        observed_dates = cal.delete(4)[1:-1]  # starts late, ends early, one gap
        history = pd.DataFrame({"x": np.arange(len(observed_dates))},
                               index=observed_dates)
        out = reindex_to_sessions(history, cal)
        self.assertEqual(len(out), 8)              # sessions 1..8 inclusive
        self.assertEqual(int((~out["observed"]).sum()), 1)
        self.assertTrue(np.isnan(out.loc[cal[4], "x"]))

    def test_window_validity_blocks_gap_spanning_windows(self) -> None:
        cal = make_calendar(10)
        observed = pd.Series(True, index=cal)
        observed.iloc[4] = False
        mask = valid_window_mask(observed, window=3)
        # Windows ending at sessions 4,5,6 span the missing session 4.
        self.assertFalse(mask.iloc[4] or mask.iloc[5] or mask.iloc[6])
        self.assertTrue(mask.iloc[3] and mask.iloc[7:].all())
        self.assertFalse(mask.iloc[:2].any())      # warm-up
        # Same ticker via observed-row counting would have claimed validity:
        # 3 observed rows exist ending at session 5 — the old, wrong behavior.

    def test_coverage_report_counts_inside_span(self) -> None:
        cal = make_calendar(10)
        panel = pd.DataFrame({
            "date": list(cal) + list(cal.delete(5)[2:]),
            "ticker": ["SPY"] * 10 + ["AAA"] * 7,
        })
        rep = coverage_report(panel, cal).set_index("ticker")
        self.assertEqual(int(rep.loc["AAA", "missing_inside_span"]), 1)
        self.assertEqual(int(rep.loc["SPY", "missing_inside_span"]), 0)


class StateTests(unittest.TestCase):
    def test_availability_is_next_session_strictly_after(self) -> None:
        cal = make_calendar(10)
        accepted = pd.Series([
            cal[2] + pd.Timedelta(hours=16),        # after close Wed -> Thu
            cal[4] + pd.Timedelta(days=1),          # Saturday -> Monday
            cal[-1] + pd.Timedelta(days=3),         # past calendar end -> NaT
        ])
        out = availability_sessions(accepted, cal)
        self.assertEqual(out.iloc[0], cal[3])
        self.assertEqual(out.iloc[1], cal[5])
        self.assertTrue(pd.isna(out.iloc[2]))

    def test_carry_forward_values_ages_and_staleness(self) -> None:
        cal = make_calendar(20)
        events = pd.DataFrame({
            "ticker": ["AAA", "AAA"],
            "accepted": [cal[1], cal[9]],
            "v": [1.0, 2.0],
        })
        out = carry_forward(events, cal, ["v"], max_age_sessions=5)
        aaa = out.set_index("date")
        self.assertEqual(aaa.index[0], cal[2])           # first availability
        self.assertEqual(aaa.loc[cal[2], "v"], 1.0)
        self.assertEqual(aaa.loc[cal[2], "v_age"], 0)
        self.assertEqual(aaa.loc[cal[6], "v"], 1.0)      # carried, age 4
        self.assertEqual(aaa.loc[cal[6], "v_age"], 4)
        self.assertTrue(np.isnan(aaa.loc[cal[8], "v"]))  # age 6 > 5: stale
        self.assertEqual(aaa.loc[cal[10], "v"], 2.0)     # second event lands
        self.assertEqual(aaa.loc[cal[10], "v_age"], 0)

    def test_amendment_never_rewrites_history(self) -> None:
        cal = make_calendar(15)
        events = pd.DataFrame({
            "ticker": ["AAA", "AAA"],
            "accepted": [cal[1], cal[7]],   # amendment accepted later
            "v": [10.0, 99.0],
        })
        out = carry_forward(events, cal, ["v"]).set_index("date")
        self.assertEqual(out.loc[cal[5], "v"], 10.0)   # pre-amendment history
        self.assertEqual(out.loc[cal[8], "v"], 99.0)   # amendment on its own date

    def test_same_day_availability_last_accepted_wins(self) -> None:
        cal = make_calendar(10)
        events = pd.DataFrame({
            "ticker": ["AAA", "AAA"],
            "accepted": [cal[3] + pd.Timedelta(hours=9),
                         cal[3] + pd.Timedelta(hours=17)],
            "v": [1.0, 2.0],
        })
        out = carry_forward(events, cal, ["v"]).set_index("date")
        self.assertEqual(out.loc[cal[4], "v"], 2.0)


class ScalingTests(unittest.TestCase):
    def test_stats_from_train_only_and_nan_passthrough(self) -> None:
        rng = np.random.default_rng(0)
        train = pd.DataFrame({"a": rng.normal(10, 2, 500)})
        test = pd.DataFrame({"a": [10.0, np.nan, 14.0]})
        stats = compute_train_stats(train, ["a"])
        out = apply_stats(test, stats)
        self.assertAlmostEqual(out["a"].iloc[0], 0.0, delta=0.3)
        self.assertTrue(np.isnan(out["a"].iloc[1]))
        self.assertGreater(out["a"].iloc[2], 1.0)

    def test_degenerate_sparse_indicator_not_divided(self) -> None:
        train = pd.DataFrame({"flag": [0.0] * 400 + [1.0]})
        stats = compute_train_stats(train, ["flag"])
        location, scale = stats["flag"]
        self.assertEqual(location, 0.0)
        self.assertTrue(np.isnan(scale))          # no division by ~zero MAD
        out = apply_stats(pd.DataFrame({"flag": [1.0]}), stats)
        self.assertEqual(out["flag"].iloc[0], 1.0)  # centered passthrough

    def test_insufficient_history_passes_through(self) -> None:
        train = pd.DataFrame({"a": [1.0, 2.0]})
        stats = compute_train_stats(train, ["a"], min_observations=50)
        out = apply_stats(pd.DataFrame({"a": [3.0]}), stats)
        self.assertEqual(out["a"].iloc[0], 3.0)


class ManifestTests(unittest.TestCase):
    def test_hash_changes_with_content_and_missing_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            p = os.path.join(directory, "f.txt")
            with open(p, "w") as f:
                f.write("hello")
            h1 = sha256_file(p)
            with open(p, "w") as f:
                f.write("hello!")
            self.assertNotEqual(h1, sha256_file(p))

    def test_write_manifest_records_src_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_manifest("unittest_probe",
                                  inputs=["does_not_exist.bin"],
                                  out_dir=directory)
            import json
            with open(path) as f:
                manifest = json.load(f)
            self.assertEqual(manifest["inputs"][0]["status"], "MISSING")
            self.assertEqual(len(manifest["src_tree_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
