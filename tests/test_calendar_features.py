"""Stage 0 integration: session-validity masks inside build_feature_table.

Proves the observed-row-counting defect is dead: a ticker missing one
exchange session gets NaN (dropped) features for every window spanning the
gap, NaN labels for forward windows crossing it, and no row at all for the
unobserved session — while complete tickers are untouched.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.features.build_features import (  # noqa: E402
    EXEC_LAG,
    HORIZON,
    build_feature_table,
)

N_SESSIONS = 400


def synthetic_panel(gap_session: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SPY (complete calendar), gappy AAA, complete BBB, and 20 complete
    filler tickers so per-date cross-sectional z-scores never degenerate when
    AAA's rows are invalidated."""
    rng = np.random.default_rng(7)
    cal = pd.bdate_range("2023-01-02", periods=N_SESSIONS)
    tickers = ["SPY", "AAA", "BBB"] + [f"C{i:02d}" for i in range(20)]
    frames = []
    for ticker in tickers:
        dates = cal
        if ticker == "AAA" and gap_session is not None:
            dates = cal.delete(gap_session)
        n = len(dates)
        close = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n))
        frames.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "close": close,
            "adj_close": close, "volume": 1e6,
            "dollar_volume": close * 1e6,
        }))
    panel = pd.concat(frames, ignore_index=True)
    panel["ret_1d"] = panel.groupby("ticker")["adj_close"].pct_change(fill_method=None)
    years = sorted({d.year for d in cal})
    members = [t for t in tickers if t != "SPY"]
    universe = pd.DataFrame(
        [(y, t) for y in years for t in members], columns=["year", "ticker"]
    )
    return panel, universe


class CalendarFeatureIntegrationTests(unittest.TestCase):
    def test_gap_invalidates_spanning_windows_and_labels(self) -> None:
        gap = 300
        panel, universe = synthetic_panel(gap_session=gap)
        cal = pd.bdate_range("2023-01-02", periods=N_SESSIONS)
        gap_date = cal[gap]
        feats = build_feature_table(panel, universe)
        aaa = feats[feats["ticker"] == "AAA"].set_index("date")
        bbb = feats[feats["ticker"] == "BBB"].set_index("date")

        # 1. The unobserved session itself produces no AAA row.
        self.assertNotIn(gap_date, aaa.index)
        self.assertIn(gap_date, bbb.index)

        # 2. Short-window feature (mom_5, 6 trailing sessions): AAA rows whose
        # window spans the gap are DROPPED (feature-complete eligibility),
        # so AAA is absent for the sessions just after the gap...
        for k in range(1, 6):
            self.assertNotIn(cal[gap + k], aaa.index)
        # ...but returns once every window clears the gap (mom_5 clears at
        # gap+6; longer windows keep AAA out until 253 sessions pass, which
        # exceeds this panel's tail — so absence beyond is also expected).

        # 3. Labels crossing the gap from BEFORE it are NaN for AAA: a label
        # at t needs sessions t+1..t+6 observed.
        span = EXEC_LAG + HORIZON
        for k in range(1, span + 1):
            t = cal[gap - k]
            if t in aaa.index:
                self.assertTrue(
                    np.isnan(aaa.loc[t, "label_z"]),
                    f"label at {t.date()} bridges the {gap_date.date()} gap",
                )
        # BBB labels at the same dates are intact.
        t_check = cal[gap - 2]
        self.assertFalse(np.isnan(bbb.loc[t_check, "label_z"]))

        # 4. AAA feature rows BEFORE the gap are unaffected.
        t_before = cal[gap - 10]
        self.assertIn(t_before, aaa.index)
        self.assertFalse(np.isnan(aaa.loc[t_before, "mom_126_skip5"]))

    def test_complete_ticker_identical_with_and_without_peer_gap(self) -> None:
        panel_gap, universe = synthetic_panel(gap_session=300)
        panel_full, _ = synthetic_panel(gap_session=None)
        bbb_gap = (build_feature_table(panel_gap, universe)
                   .query("ticker == 'BBB'").set_index("date"))
        bbb_full = (build_feature_table(panel_full, universe)
                    .query("ticker == 'BBB'").set_index("date"))
        # BBB's raw windows are identical; only cross-sectional z-scores can
        # differ (AAA drops out of some dates). Compare a per-ticker column
        # before z-scoring is impossible here, so check shape + index equality
        # and that no BBB rows were invalidated.
        self.assertTrue(bbb_gap.index.equals(bbb_full.index))
        self.assertFalse(bbb_gap["mom_5"].isna().any())


if __name__ == "__main__":
    unittest.main()
