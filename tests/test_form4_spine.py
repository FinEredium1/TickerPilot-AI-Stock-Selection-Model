"""Stage 1 tests: Form 4 ingestion spine (synthetic ZIP fixtures, no network)."""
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

from src.external.edgar_form4 import (  # noqa: E402
    Form4Error,
    build_ticker_map,
    extract_quarter_events,
)


def make_zip(directory: str, with_aff: bool = True) -> str:
    submission = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A2", "A3", "A4", "A5"],
        "FILING_DATE": ["2024-02-01"] * 5,
        "DOCUMENT_TYPE": ["4", "4", "4/A", "3", "4"],
        "ISSUERCIK": ["111", "222", "111", "111", "333"],
        "ISSUERTRADINGSYMBOL": ["AAPL", "BRK-B", "AAPL", "AAPL", "ZZZZ"],
    })
    if with_aff:
        submission["AFF10B5ONE"] = ["0", "1", "0", "0", "0"]
    trans = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A1", "A2", "A3", "A5"],
        "TRANS_CODE":       ["P",  "S",  "P",  "P",  "P"],
        "TRANS_SHARES":     ["100", "50", "200", "10", "5"],
        "TRANS_PRICEPERSHARE": ["10.0", "11.0", "", "20.0", "1.0"],
        "TRANS_ACQUIRED_DISP_CD": ["A", "D", "A", "A", "A"],
        "SECURITY_TITLE": ["Common Stock"] * 5,
    })
    owners = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A2", "A3", "A4", "A5"],
        "RPTOWNERCIK": ["9001", "9002", "9001", "9001", "9003"],
    })
    path = os.path.join(directory, "2024q1_form345.zip")
    with zipfile.ZipFile(path, "w") as archive:
        for name, frame in (("SUBMISSION.tsv", submission),
                            ("NONDERIV_TRANS.tsv", trans),
                            ("REPORTINGOWNER.tsv", owners)):
            archive.writestr(name, frame.to_csv(sep="\t", index=False))
    return path


TICKER_MAP = build_ticker_map(pd.DataFrame({"ticker": ["AAPL", "BRK.B"]}))


class Form4SpineTests(unittest.TestCase):
    def test_filters_and_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            events, stats = extract_quarter_events(make_zip(directory), TICKER_MAP)
        # A1/P kept; A1/S dropped (sale); A2/P dropped (no price);
        # A3/P kept (amendment); A4 dropped (Form 3); A5 dropped (unmatched).
        self.assertEqual(len(events), 2)
        self.assertEqual(set(events["accession"]), {"A1", "A3"})
        row = events[events["accession"] == "A1"].iloc[0]
        self.assertEqual(row["ticker"], "AAPL")
        self.assertEqual(row["value"], 1000.0)
        self.assertEqual(row["owner_cik"], "9001")
        self.assertFalse(bool(row["is_amendment"]))
        self.assertTrue(bool(events[events["accession"] == "A3"]
                             .iloc[0]["is_amendment"]))
        # unmatched counts Form 4/4-A submissions whose symbol is not in the
        # register: only ZZZZ (Form 3 rows are excluded before counting).
        self.assertEqual(stats["unmatched_symbols"], 1)

    def test_dot_dash_symbol_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = make_zip(directory)
            events, _ = extract_quarter_events(path, TICKER_MAP)
        # BRK-B row was dropped only for its missing price, so the mapping is
        # exercised via the ticker_map itself:
        self.assertEqual(TICKER_MAP["BRK-B"], "BRK.B")
        self.assertEqual(TICKER_MAP["BRK.B"], "BRK.B")

    def test_missing_aff_column_tolerated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = make_zip(directory, with_aff=False)
            events, _ = extract_quarter_events(path, TICKER_MAP)
        self.assertTrue(events["aff_10b5_one"].isna().all())

    def test_unparseable_filing_date_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = make_zip(directory)
            # Corrupt the submission dates
            with zipfile.ZipFile(path) as archive:
                sub = pd.read_csv(archive.open("SUBMISSION.tsv"), sep="\t", dtype=str)
                trans = pd.read_csv(archive.open("NONDERIV_TRANS.tsv"), sep="\t", dtype=str)
                owners = pd.read_csv(archive.open("REPORTINGOWNER.tsv"), sep="\t", dtype=str)
            sub["FILING_DATE"] = "not-a-date"
            bad = os.path.join(directory, "bad.zip")
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("SUBMISSION.tsv", sub.to_csv(sep="\t", index=False))
                archive.writestr("NONDERIV_TRANS.tsv", trans.to_csv(sep="\t", index=False))
                archive.writestr("REPORTINGOWNER.tsv", owners.to_csv(sep="\t", index=False))
            with self.assertRaises(Form4Error):
                extract_quarter_events(bad, TICKER_MAP)


if __name__ == "__main__":
    unittest.main()
