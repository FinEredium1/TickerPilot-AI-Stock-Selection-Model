"""F5 spine tests: CUSIP bridge + 13F extraction (synthetic fixtures)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.external.cusip_bridge import (  # noqa: E402
    BridgeError,
    build_bridge,
    extract_pairs,
    lookup,
)
from src.external.edgar_13f import catalog, extract_file_holdings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402


def make_ftd_zip(directory: str) -> str:
    lines = ["SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE"]
    lines += [
        "20240102|037833100|AAPL|1000|APPLE INC|185.5",
        "20240103|037833100|AAPL|500|APPLE INC|186.0",
        "20240102|084670702|BRK-B|10|BERKSHIRE|360.0",
        "20240102|999999999|ZZZZ|5|NOT REGISTERED|1.0",
    ]
    path = os.path.join(directory, "cnsfails202401a.zip")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("cnsfails202401a.txt", "\n".join(lines))
    return path


def make_13f_zip(directory: str) -> str:
    sub = pd.DataFrame({
        "ACCESSION_NUMBER": ["M1", "M2", "M3"],
        "FILING_DATE": ["2024-02-14", "2024-02-14", "2024-02-14"],
        "SUBMISSIONTYPE": ["13F-HR", "13F-HR/A", "13F-NT"],
        "CIK": ["1001", "1002", "1003"],
        "PERIODOFREPORT": ["2023-12-31"] * 3,
    })
    info = pd.DataFrame({
        # M1: AAPL split across two discretion rows + one put row + other stock
        "ACCESSION_NUMBER": ["M1", "M1", "M1", "M1", "M2", "M3"],
        "CUSIP": ["037833100", "037833100", "037833100", "88160R101",
                  "037833100", "037833100"],
        "VALUE": ["100", "50", "999", "300", "80", "70"],
        "SSHPRNAMT": ["10", "5", "99", "30", "8", "7"],
        "SSHPRNAMTTYPE": ["SH", "SH", "SH", "SH", "SH", "SH"],
        "PUTCALL": ["", "", "Put", "", "", ""],
    })
    path = os.path.join(directory, "2023q4_form13f.zip")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("SUBMISSION.tsv", sub.to_csv(sep="\t", index=False))
        archive.writestr("INFOTABLE.tsv", info.to_csv(sep="\t", index=False))
    return path


class BridgeTests(unittest.TestCase):
    def test_extract_build_and_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pairs = extract_pairs(make_ftd_zip(directory), {"AAPL", "BRK.B"})
        self.assertEqual(set(pairs["ticker"]), {"AAPL", "BRK.B"})  # dash->dot
        self.assertNotIn("999999999", set(pairs["cusip"]))
        bridge = build_bridge([pairs])
        self.assertFalse(bridge["ambiguous_overlap"].any())
        self.assertEqual(
            lookup(bridge, "037833100", pd.Timestamp("2024-01-20")), "AAPL"
        )
        self.assertIsNone(lookup(bridge, "037833100", pd.Timestamp("2020-01-01")))

    def test_overlapping_ticker_eras_flagged_and_lookup_raises(self) -> None:
        pairs = pd.DataFrame({
            "cusip": ["111111111"] * 4,
            "ticker": ["OLD", "OLD", "NEW", "NEW"],
            "settle_date": pd.to_datetime(
                ["2024-01-02", "2024-03-01", "2024-02-01", "2024-04-01"]
            ),
        })
        bridge = build_bridge([pairs])
        self.assertTrue(bridge["ambiguous_overlap"].all())
        with self.assertRaises(BridgeError):
            lookup(bridge, "111111111", pd.Timestamp("2024-02-15"))


class F13Tests(unittest.TestCase):
    def test_extraction_filters_aggregation_and_ranks(self) -> None:
        mapping = {"037833100": "AAPL"}
        with tempfile.TemporaryDirectory() as directory:
            holdings, stats = extract_file_holdings(make_13f_zip(directory), mapping)
        # M3 is a notice -> excluded entirely. M1 keeps AAPL (two SH rows
        # summed, put row dropped) + the unmapped 88160R101 counted.
        self.assertEqual(stats["holdings_reports"], 2)
        self.assertEqual(stats["unmapped_cusips"], 1)
        m1 = holdings[(holdings["accession"] == "M1")].iloc[0]
        self.assertEqual(m1["ticker"], "AAPL")
        self.assertEqual(m1["shares"], 15.0)          # 10 + 5, put excluded
        self.assertEqual(m1["value_as_filed"], 150.0)
        self.assertEqual(m1["portfolio_positions"], 2)  # AAPL + 88160R101
        # AAPL (150) < other position (300): rank 1 of 2 -> 0.5 percentile
        self.assertAlmostEqual(m1["value_pct_rank"], 0.5)
        m2 = holdings[(holdings["accession"] == "M2")].iloc[0]
        self.assertTrue(bool(m2["is_amendment"]))
        self.assertAlmostEqual(m2["value_pct_rank"], 1.0)  # only position

    def test_catalog_covers_both_eras(self) -> None:
        names = catalog(datetime(2025, 3, 1, tzinfo=timezone.utc))
        self.assertIn("2013q2_form13f.zip", names)
        self.assertIn("2023q4_form13f.zip", names)
        self.assertIn("01jan2024-29feb2024_form13f.zip", names)
        self.assertIn("01dec2024-28feb2025_form13f.zip", names)
        self.assertNotIn("2024q1_form13f.zip", names)


if __name__ == "__main__":
    unittest.main()
