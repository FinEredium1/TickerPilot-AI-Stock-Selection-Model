"""F3 spine tests: submissions parsing, event extraction, 13D atom, CIK
bridge conflicts (synthetic fixtures, no network)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.external.edgar_events import (  # noqa: E402
    EventsError,
    cik_bridge_from_form4,
    events_from_filings,
    parse_13d_atom,
    parse_submissions_json,
)


class SubmissionsTests(unittest.TestCase):
    def test_parse_and_extract_frozen_events(self) -> None:
        payload = {"filings": {"recent": {
            "accessionNumber": ["X1", "X2", "X3", "X4", "X5"],
            "form": ["8-K", "8-K", "NT 10-Q", "10-K", "8-K/A"],
            "acceptanceDateTime": [
                "2024-03-01T16:45:00.000Z", "2024-03-05T09:00:00.000Z",
                "2024-04-01T17:31:00.000Z", "2024-02-20T12:00:00.000Z",
                "2024-03-06T10:00:00.000Z",
            ],
            "items": ["4.02,9.01", "2.02", "", "", "2.05,2.06"],
            "filingDate": ["2024-03-01", "2024-03-05", "2024-04-01",
                            "2024-02-20", "2024-03-06"],
        }}}
        filings = parse_submissions_json(payload)
        events = events_from_filings(filings, "AAA")
        kinds = sorted(events["event"])
        # X1 -> item_402; X2 (2.02 earnings) -> nothing; X3 -> nt_filing;
        # X5 (amendment) -> two distress items.
        self.assertEqual(kinds, ["distress_2.05", "distress_2.06",
                                 "item_402", "nt_filing"])
        self.assertEqual(
            events[events["event"] == "item_402"].iloc[0]["accepted"],
            pd.Timestamp("2024-03-01 16:45:00"),
        )

    def test_misaligned_arrays_fail_closed(self) -> None:
        payload = {"filings": {"recent": {
            "accessionNumber": ["X1", "X2"], "form": ["8-K"],
            "acceptanceDateTime": [], "items": [], "filingDate": [],
        }}}
        with self.assertRaises(EventsError):
            parse_submissions_json(payload)


class AtomTests(unittest.TestCase):
    ATOM = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <category term="SC 13D" label="form type"/>
        <updated>2024-05-01T12:00:00-04:00</updated>
        <id>urn:tag:sec.gov,2008:accession-number=0001-24-000001</id>
      </entry>
      <entry>
        <category term="SC 13D/A" label="form type"/>
        <updated>2024-06-01T12:00:00-04:00</updated>
        <id>urn:tag:sec.gov,2008:accession-number=0001-24-000002</id>
      </entry>
    </feed>"""

    def test_initial_13d_kept_amendment_excluded(self) -> None:
        events = parse_13d_atom(self.ATOM.encode(), "BBB")
        self.assertEqual(len(events), 1)
        row = events.iloc[0]
        self.assertEqual(row["event"], "sc13d")
        self.assertEqual(row["accepted"], pd.Timestamp("2024-05-01"))
        self.assertEqual(row["accession"], "0001-24-000001")


class CikBridgeTests(unittest.TestCase):
    def test_normalization_and_single_cik(self) -> None:
        form4 = pd.DataFrame({
            "ticker": ["AAA"] * 3 + ["BBB"] * 3,
            "issuer_cik": ["0000000123", "123", "123",
                            "456", "456", "456"],
        })
        bridge, discards = cik_bridge_from_form4(form4)
        self.assertEqual(bridge["AAA"], ["0000000123"])  # zero-pad merge
        self.assertEqual(bridge["BBB"], ["0000000456"])
        self.assertTrue(discards.empty)

    def test_typo_cik_discarded_successors_kept(self) -> None:
        # CCC: 20 events under CIK 111, 1 typo event under CIK 999 -> typo
        # discarded. DDD: reorg successors 40/10 events -> both kept.
        form4 = pd.DataFrame({
            "ticker": ["CCC"] * 21 + ["DDD"] * 50,
            "issuer_cik": ["111"] * 20 + ["999"]
                          + ["222"] * 40 + ["333"] * 10,
        })
        bridge, discards = cik_bridge_from_form4(form4)
        self.assertEqual(bridge["CCC"], ["0000000111"])
        self.assertEqual(set(bridge["DDD"]),
                         {"0000000222", "0000000333"})
        self.assertEqual(len(discards), 1)
        self.assertEqual(discards.iloc[0]["cik"], "0000000999")

    def test_absolute_evidence_overrides_share_dilution(self) -> None:
        # TPL pattern: predecessor CIK with many events but tiny share
        # because a hyperactive filer dominates the successor. The
        # absolute-evidence override keeps it; a 2-event typo still dies.
        form4 = pd.DataFrame({
            "ticker": ["GGG"] * 1600,
            "issuer_cik": ["444"] * 1528 + ["555"] * 70 + ["666"] * 2,
        })
        bridge, discards = cik_bridge_from_form4(form4)
        self.assertIn("0000000555", bridge["GGG"])   # 4.4% share, 70 events
        self.assertIn("0000000444", bridge["GGG"])
        self.assertEqual(len(discards), 1)
        self.assertEqual(discards.iloc[0]["cik"], "0000000666")

    def test_low_evidence_ticker_keeps_best_cik(self) -> None:
        form4 = pd.DataFrame({"ticker": ["EEE"], "issuer_cik": ["777"]})
        bridge, _ = cik_bridge_from_form4(form4)
        self.assertEqual(bridge["EEE"], ["0000000777"])


if __name__ == "__main__":
    unittest.main()
