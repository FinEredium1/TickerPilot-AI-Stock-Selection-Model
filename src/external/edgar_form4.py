"""F2 ingestion spine: SEC Insider Transactions Data Sets -> point-in-time
Form 4 purchase events (Stage 1 of external_v1; FEATURES.md S6.2).

Source: quarterly ZIPs (2006Q1+) of flattened Form 3/4/5 XML data:
https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets

Frozen spine semantics (feature formulas come later, at the Stage 2 gate):
  - Keep NONDERIVATIVE transactions with TRANS_CODE == "P" (open-market OR
    private purchase per the SEC's own instructions -- "qualifying
    purchases"), exact positive share count and price, acquired ('A').
  - Availability clock: EDGAR assigns FILING_DATE by the 5:30pm ET acceptance
    cutoff (post-cutoff acceptances get the next business day), so
    "first session strictly after FILING_DATE" (src/external/state.py
    semantics) is correct and never optimistic.
  - Form 4/A amendments are kept and flagged, never merged into originals;
    dedup rules are frozen at Stage 2, not here.
  - AFF10B5ONE is carried but is only meaningful for filings from 2023-04-01
    (checkbox mandate); it must never be used as a historical feature.
  - Ticker match against the candidate register (EDGAR uses '-' where our
    register uses '.'); unmatched issuers are counted, not silently dropped.

Run from project root:  python -m src.external.edgar_form4
Outputs: data/external/raw/form345/<yyyy>q<q>_form345.zip (immutable),
         data/external/form4_events.parquet, provenance + manifest.
"""
from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_candidates, load_config
from src.utils.manifest import sha256_file, write_manifest

URL_PREFIXES = (
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets",
    "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets",
)
USER_AGENT = "stock_ranker research fahmed71@gatech.edu"
RAW_DIR = os.path.join("data", "external", "raw", "form345")
EVENTS_PATH = os.path.join("data", "external", "form4_events.parquet")

SUBMISSION_COLS = ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE",
                   "ISSUERCIK", "ISSUERTRADINGSYMBOL"]
TRANS_COLS = ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES",
              "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD",
              "SECURITY_TITLE"]
OWNER_COLS = ["ACCESSION_NUMBER", "RPTOWNERCIK"]


class Form4Error(ValueError):
    """Raised when a data set cannot be ingested safely."""


def quarter_name(year: int, quarter: int) -> str:
    return f"{year}q{quarter}_form345.zip"


def download_quarter(year: int, quarter: int, raw_dir: str, timeout: int = 60) -> str:
    """Fetch one quarterly ZIP (immutable once present) and return its path."""
    import urllib.request

    os.makedirs(raw_dir, exist_ok=True)
    name = quarter_name(year, quarter)
    dest = os.path.join(raw_dir, name)
    if os.path.exists(dest):
        return dest
    last_error: Exception | None = None
    for prefix in URL_PREFIXES:
        request = urllib.request.Request(
            f"{prefix}/{name}", headers={"User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                blob = response.read()
            if not blob.startswith(b"PK"):
                raise Form4Error(f"{name}: response is not a ZIP archive")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(blob)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - vendor errors vary
            last_error = exc
    raise Form4Error(f"could not download {name}: {last_error}")


def _read_table(archive: zipfile.ZipFile, name: str, usecols: list[str]) -> pd.DataFrame:
    matches = [n for n in archive.namelist() if n.upper().endswith(name.upper())]
    if len(matches) != 1:
        raise Form4Error(f"expected exactly one {name} in archive, found {matches}")
    with archive.open(matches[0]) as handle:
        frame = pd.read_csv(
            io.TextIOWrapper(handle, encoding="utf-8", errors="replace"),
            sep="\t", dtype=str, on_bad_lines="error",
        )
    missing = [c for c in usecols if c not in frame.columns]
    optional_missing = [c for c in missing if c == "AFF10B5ONE"]
    hard_missing = [c for c in missing if c != "AFF10B5ONE"]
    if hard_missing:
        raise Form4Error(f"{name} missing columns: {hard_missing}")
    for col in optional_missing:
        frame[col] = pd.NA
    return frame


def extract_quarter_events(
    zip_path: str, ticker_map: dict[str, str]
) -> tuple[pd.DataFrame, dict]:
    """Extract qualifying purchase events for registered issuers.

    ``ticker_map`` maps EDGAR trading symbols (upper, '-' form) to our
    register tickers. Returns (events, stats).
    """
    with zipfile.ZipFile(zip_path) as archive:
        sub = _read_table(archive, "SUBMISSION.tsv",
                          SUBMISSION_COLS + ["AFF10B5ONE"])
        trans = _read_table(archive, "NONDERIV_TRANS.tsv", TRANS_COLS)
        owners = _read_table(archive, "REPORTINGOWNER.tsv", OWNER_COLS)

    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])].copy()
    sub["symbol_norm"] = (sub["ISSUERTRADINGSYMBOL"].astype(str)
                          .str.strip().str.upper())
    sub["ticker"] = sub["symbol_norm"].map(ticker_map)
    matched = sub.dropna(subset=["ticker"])

    t = trans.copy()
    t["shares"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce")
    t["price"] = pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
    qualifying = t[
        (t["TRANS_CODE"].astype(str).str.strip() == "P")
        & (t["TRANS_ACQUIRED_DISP_CD"].astype(str).str.strip() == "A")
        & (t["shares"] > 0)
        & (t["price"] > 0)
    ]

    merged = qualifying.merge(
        matched[["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE",
                 "ISSUERCIK", "ticker", "AFF10B5ONE"]],
        on="ACCESSION_NUMBER", how="inner",
    ).merge(owners, on="ACCESSION_NUMBER", how="left")

    events = pd.DataFrame({
        "ticker": merged["ticker"],
        "issuer_cik": merged["ISSUERCIK"],
        "accession": merged["ACCESSION_NUMBER"],
        "accepted": pd.to_datetime(merged["FILING_DATE"], errors="coerce"),
        "owner_cik": merged["RPTOWNERCIK"],
        "shares": merged["shares"],
        "price": merged["price"],
        "value": merged["shares"] * merged["price"],
        "is_amendment": merged["DOCUMENT_TYPE"].eq("4/A"),
        "security_title": merged["SECURITY_TITLE"],
        "aff_10b5_one": merged["AFF10B5ONE"],
    })
    bad_dates = int(events["accepted"].isna().sum())
    if bad_dates:
        raise Form4Error(f"{zip_path}: {bad_dates} events with unparseable FILING_DATE")

    stats = {
        "form4_submissions": int(len(sub)),
        "issuer_matched_submissions": int(len(matched)),
        "qualifying_purchase_rows": int(len(qualifying)),
        "events_for_register": int(len(events)),
        "unmatched_symbols": int(sub["ticker"].isna().sum()),
    }
    return events, stats


def build_ticker_map(candidates: pd.DataFrame) -> dict[str, str]:
    """EDGAR symbols use '-' where our register uses '.'; match both forms."""
    mapping: dict[str, str] = {}
    for ticker in candidates["ticker"]:
        upper = str(ticker).upper()
        mapping[upper] = ticker
        mapping[upper.replace(".", "-")] = ticker
    return mapping


def main() -> None:
    cfg = load_config()
    ext = cfg.get("external", {}) or {}
    start_year = int(ext.get("form4_start_year", 2009))
    now = datetime.now(timezone.utc)
    quarters = [(y, q) for y in range(start_year, now.year + 1)
                for q in (1, 2, 3, 4)
                if (y, q) <= (now.year, (now.month - 1) // 3 + 1)]

    candidates = load_candidates(abspath(cfg["data"]["candidates_file"]))
    stock_candidates = candidates[candidates["status"] != "benchmark"]
    ticker_map = build_ticker_map(stock_candidates)

    raw_dir = abspath(RAW_DIR)
    frames, provenance = [], []
    for year, quarter in quarters:
        try:
            path = download_quarter(year, quarter, raw_dir)
        except Form4Error as exc:
            # The current quarter's file may not be published yet.
            print(f"{year}Q{quarter}: unavailable ({exc})")
            continue
        events, stats = extract_quarter_events(path, ticker_map)
        frames.append(events)
        provenance.append({"quarter": f"{year}Q{quarter}",
                           "zip_sha256": sha256_file(path), **stats})
        print(f"{year}Q{quarter}: {stats['events_for_register']} events "
              f"({stats['unmatched_symbols']} unmatched symbols)")
        time.sleep(0.5)

    if not frames:
        raise SystemExit("no quarters ingested")
    all_events = pd.concat(frames, ignore_index=True)
    all_events = all_events.sort_values(
        ["ticker", "accepted", "accession"], kind="mergesort"
    ).reset_index(drop=True)

    out = abspath(EVENTS_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    try:
        all_events.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    prov_path = abspath(os.path.join("data", "external", "form4_provenance.csv"))
    pd.DataFrame(provenance).to_csv(prov_path, index=False)
    write_manifest("form4_events",
                   inputs=[cfg["data"]["candidates_file"]],
                   outputs=[EVENTS_PATH,
                            os.path.join("data", "external", "form4_provenance.csv")],
                   extra={"quarters": len(provenance)})
    print(f"\n{len(all_events):,} qualifying purchase events, "
          f"{all_events['ticker'].nunique()} tickers, "
          f"{all_events['accepted'].min().date()} to "
          f"{all_events['accepted'].max().date()}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
