"""F1 spine tests: sub/num filtering, tag groups, version dedup, amendment
flags, multi-ticker CIKs, and YTD->standalone derivation (synthetic zip
fixtures, no network)."""
from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from src.external.edgar_xbrl import (  # noqa: E402
    XbrlError,
    extract_quarter_facts,
    standalone_from_ytd,
)


def make_zip(tmp_path: Path, sub_rows: list[dict], num_rows: list[dict]) -> str:
    sub_cols = ["adsh", "cik", "form", "period", "fy", "fp", "filed",
                "accepted", "prevrpt"]
    num_cols = ["adsh", "tag", "version", "coreg", "ddate", "qtrs", "uom",
                "value", "segments"]
    sub_txt = "\t".join(sub_cols) + "\n" + "\n".join(
        "\t".join(str(r.get(c, "")) for c in sub_cols) for r in sub_rows
    )
    num_txt = "\t".join(num_cols) + "\n" + "\n".join(
        "\t".join(str(r.get(c, "")) for c in num_cols) for r in num_rows
    )
    path = tmp_path / "2023q4.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("sub.txt", sub_txt)
        z.writestr("num.txt", num_txt)
    return str(path)


BASE_SUB = {
    "cik": "320193", "form": "10-K", "period": "20230930", "fy": "2023",
    "fp": "FY", "filed": "20231102", "accepted": "2023-11-02 18:08:00",
    "prevrpt": "0",
}


class ExtractTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cik_map = {"0000320193": ["AAPL"]}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_filtering_dedup_and_flags(self) -> None:
        sub = [
            {**BASE_SUB, "adsh": "A1"},
            {**BASE_SUB, "adsh": "A2", "form": "8-K"},          # wrong form
            {**BASE_SUB, "adsh": "A3", "cik": "999"},           # unknown CIK
            {**BASE_SUB, "adsh": "A4", "form": "10-Q/A",
             "prevrpt": "0", "accepted": "2023-12-01"},         # date-only ok
        ]
        num = [
            # A1: revenue kept; two taxonomy versions -> newest value wins
            {"adsh": "A1", "tag": "Revenues", "version": "us-gaap/2022",
             "ddate": "20230930", "qtrs": "4", "uom": "USD", "value": "1"},
            {"adsh": "A1", "tag": "Revenues", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "4", "uom": "USD", "value": "383285000000"},
            # co-registrant row excluded
            {"adsh": "A1", "tag": "Assets", "version": "us-gaap/2023",
             "coreg": "SubCo", "ddate": "20230930", "qtrs": "0",
             "uom": "USD", "value": "5"},
            # consolidated assets kept (instant, qtrs 0)
            {"adsh": "A1", "tag": "Assets", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "0", "uom": "USD",
             "value": "352583000000"},
            # non-frozen tag dropped
            {"adsh": "A1", "tag": "Liabilities", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "0", "uom": "USD", "value": "9"},
            # weird duration dropped
            {"adsh": "A1", "tag": "Revenues", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "5", "uom": "USD", "value": "7"},
            # wrong uom dropped
            {"adsh": "A1", "tag": "Revenues", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "4", "uom": "EUR", "value": "7"},
            # dei share count kept with uom shares
            {"adsh": "A1", "tag": "EntityCommonStockSharesOutstanding",
             "version": "dei/2023", "ddate": "20231020", "qtrs": "0",
             "uom": "shares", "value": "15550061000"},
            # A4 amendment: NI kept, flagged
            {"adsh": "A4", "tag": "NetIncomeLoss", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "1", "uom": "USD", "value": "100"},
            # excluded-form / unknown-CIK facts never leak through
            {"adsh": "A2", "tag": "Revenues", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "4", "uom": "USD", "value": "8"},
            {"adsh": "A3", "tag": "Revenues", "version": "us-gaap/2023",
             "ddate": "20230930", "qtrs": "4", "uom": "USD", "value": "8"},
        ]
        facts, stats = extract_quarter_facts(
            make_zip(self.tmp, sub, num), self.cik_map
        )
        self.assertEqual(stats["submissions_matched"], 2)      # A1 + A4
        self.assertEqual(set(facts["accession"]), {"A1", "A4"})
        rev = facts[(facts["concept"] == "revenue")]
        self.assertEqual(len(rev), 1)
        self.assertEqual(rev.iloc[0]["value"], 383285000000.0)  # newest version
        self.assertEqual(
            facts[facts["concept"] == "assets"].iloc[0]["value"], 352583000000.0
        )
        shares = facts[facts["concept"] == "shares_outstanding"]
        self.assertEqual(shares.iloc[0]["uom"], "shares")
        a4 = facts[facts["accession"] == "A4"]
        self.assertTrue(bool(a4.iloc[0]["is_amendment"]))
        self.assertEqual(a4.iloc[0]["accepted"], pd.Timestamp("2023-12-01"))
        self.assertEqual(facts.iloc[0]["ticker"], "AAPL")

    def test_multi_ticker_cik_emits_row_per_ticker(self) -> None:
        sub = [{**BASE_SUB, "adsh": "B1"}]
        num = [{"adsh": "B1", "tag": "Assets", "version": "us-gaap/2023",
                "ddate": "20230930", "qtrs": "0", "uom": "USD", "value": "10"}]
        facts, stats = extract_quarter_facts(
            make_zip(self.tmp, sub, num), {"0000320193": ["AAA", "BBB"]}
        )
        self.assertEqual(sorted(facts["ticker"]), ["AAA", "BBB"])
        self.assertEqual(stats["multi_ticker_ciks"], 1)

    def test_dimensional_segment_rows_excluded(self) -> None:
        # Apple FY2023 pattern: the same tag/ddate/qtrs appears once
        # consolidated (blank segments) and many times with dimension
        # members; only the consolidated row may survive.
        sub = [{**BASE_SUB, "adsh": "S1"}]
        base = {"adsh": "S1", "tag": "Revenues", "version": "us-gaap/2023",
                "ddate": "20230930", "qtrs": "4", "uom": "USD"}
        num = [
            {**base, "value": "383285000000"},
            {**base, "value": "172153000000",
             "segments": "Geographical=OtherCountries;"},
            {**base, "value": "94294000000",
             "segments": "BusinessSegments=EuropeSegment;"},
        ]
        facts, _ = extract_quarter_facts(
            make_zip(self.tmp, sub, num), self.cik_map
        )
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts.iloc[0]["value"], 383285000000.0)

    def test_missing_segments_column_treated_consolidated(self) -> None:
        # Pre-segments vintages: column absent entirely -> all rows kept.
        import zipfile as zf
        sub = [{**BASE_SUB, "adsh": "S2"}]
        path = self.tmp / "old.zip"
        with zf.ZipFile(path, "w") as z:
            z.writestr("sub.txt", "\t".join(
                ["adsh", "cik", "form", "period", "fy", "fp", "filed",
                 "accepted", "prevrpt"]) + "\n" + "\t".join(
                str(sub[0].get(c, "")) for c in
                ["adsh", "cik", "form", "period", "fy", "fp", "filed",
                 "accepted", "prevrpt"]))
            z.writestr("num.txt",
                       "adsh\ttag\tversion\tcoreg\tddate\tqtrs\tuom\tvalue\n"
                       "S2\tAssets\tus-gaap/2009\t\t20090331\t0\tUSD\t42")
        facts, _ = extract_quarter_facts(str(path), self.cik_map)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts.iloc[0]["value"], 42.0)

    def test_2009_fractional_second_acceptance_parses(self) -> None:
        sub = [{**BASE_SUB, "adsh": "D1",
                "accepted": "2009-04-15 16:44:00.0"}]
        num = [{"adsh": "D1", "tag": "Assets", "version": "us-gaap/2009",
                "ddate": "20090331", "qtrs": "0", "uom": "USD", "value": "3"}]
        facts, _ = extract_quarter_facts(
            make_zip(self.tmp, sub, num), self.cik_map
        )
        self.assertEqual(facts.iloc[0]["accepted"],
                         pd.Timestamp("2009-04-15 16:44:00"))

    def test_unparseable_acceptance_fails_closed(self) -> None:
        sub = [{**BASE_SUB, "adsh": "C1", "accepted": "garbage"}]
        with self.assertRaises(XbrlError):
            extract_quarter_facts(make_zip(self.tmp, sub, []), self.cik_map)


class StandaloneFromYtdTests(unittest.TestCase):
    Q = [pd.Timestamp("2023-03-31"), pd.Timestamp("2023-06-30"),
         pd.Timestamp("2023-09-30"), pd.Timestamp("2023-12-31")]

    def test_direct_ytd_diff_and_q4(self) -> None:
        # Standalone truth: Q1=10, Q2=20, Q3=30, Q4=40 -> YTD 10,30,60,100.
        records = pd.DataFrame({
            "ddate": [self.Q[0], self.Q[1], self.Q[2], self.Q[3]],
            "qtrs": [1, 2, 3, 4],
            "value": [10.0, 30.0, 60.0, 100.0],
        })
        out = standalone_from_ytd(records).set_index("ddate")
        self.assertEqual(out.loc[self.Q[0], "method"], "direct")
        self.assertEqual(list(out["value"]), [10.0, 20.0, 30.0, 40.0])
        # Sum-back validation: derived standalone quarters must reproduce FY.
        self.assertAlmostEqual(out["value"].sum(), 100.0)

    def test_direct_quarter_preferred_over_diff(self) -> None:
        records = pd.DataFrame({
            "ddate": [self.Q[0], self.Q[1], self.Q[1]],
            "qtrs": [1, 1, 2],
            "value": [10.0, 21.0, 30.0],
        })
        out = standalone_from_ytd(records).set_index("ddate")
        self.assertEqual(out.loc[self.Q[1], "value"], 21.0)   # direct wins
        self.assertEqual(out.loc[self.Q[1], "method"], "direct")

    def test_missing_anchor_not_emitted(self) -> None:
        # Q3 YTD present but no Q2 YTD/anchor -> Q3 must NOT be invented.
        records = pd.DataFrame({
            "ddate": [self.Q[2]], "qtrs": [3], "value": [60.0],
        })
        out = standalone_from_ytd(records)
        self.assertTrue(out.empty)

    def test_fiscal_year_boundary_no_cross_year_diff(self) -> None:
        # A Q1 YTD (qtrs=1) after a prior-year annual must be direct, and a
        # qtrs=2 with only a >120-day-old anchor is not derivable.
        records = pd.DataFrame({
            "ddate": [pd.Timestamp("2022-12-31"), pd.Timestamp("2023-06-30")],
            "qtrs": [4, 2],
            "value": [100.0, 30.0],
        })
        out = standalone_from_ytd(records)
        self.assertEqual(len(out), 0)  # neither is derivable standalone

    def test_duplicate_key_raises(self) -> None:
        records = pd.DataFrame({
            "ddate": [self.Q[0], self.Q[0]], "qtrs": [1, 1],
            "value": [10.0, 11.0],
        })
        with self.assertRaises(XbrlError):
            standalone_from_ytd(records)


if __name__ == "__main__":
    unittest.main()
