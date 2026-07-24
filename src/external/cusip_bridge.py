"""Effective-dated CUSIP <-> ticker bridge from SEC fails-to-deliver files.

13F info tables identify securities by CUSIP; our register uses tickers. The
SEC's twice-monthly fails-to-deliver (FTD) files carry CUSIP + SYMBOL +
DESCRIPTION for every security with at least one fail in the half-month --
which, for liquid large/mid-caps, is effectively everything. That gives a
free, public, EFFECTIVE-DATED bridge (a CUSIP maps to the ticker it carried
DURING that half-month, so CUSIP changes and ticker reuses stay honest).

Files: https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
Names: cnsfails{yyyymm}a.zip (1st-15th) / cnsfails{yyyymm}b.zip (16th-end),
each containing one pipe-delimited txt with header:
SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE

Run from project root:  python -m src.external.cusip_bridge
Output: data/external/cusip_bridge.parquet
  columns: cusip, ticker, first_seen, last_seen  (per (cusip, ticker) pair,
  over the ingested window) -- lookup rule for a date t: the pair whose
  [first_seen, last_seen] half-month range covers t; ties fail loudly.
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
from src.utils.manifest import write_manifest

BASE_URL = "https://www.sec.gov/files/data/fails-deliver-data"
USER_AGENT = "stock_ranker research fahmed71@gatech.edu"
RAW_DIR = os.path.join("data", "external", "raw", "ftd")
BRIDGE_PATH = os.path.join("data", "external", "cusip_bridge.parquet")


class BridgeError(ValueError):
    """Raised when the FTD bridge cannot be built safely."""


def halfmonth_names(start_year: int, end: datetime) -> list[str]:
    names = []
    for year in range(start_year, end.year + 1):
        for month in range(1, 13):
            if (year, month) > (end.year, end.month):
                break
            names.append(f"cnsfails{year}{month:02d}a.zip")
            names.append(f"cnsfails{year}{month:02d}b.zip")
    return names


def download_halfmonth(name: str, raw_dir: str, timeout: int = 60) -> str | None:
    import urllib.request

    os.makedirs(raw_dir, exist_ok=True)
    dest = os.path.join(raw_dir, name)
    if os.path.exists(dest):
        return dest
    request = urllib.request.Request(
        f"{BASE_URL}/{name}", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            blob = response.read()
    except Exception:
        return None                      # not yet published / renamed era
    if not blob.startswith(b"PK"):
        return None
    tmp = dest + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dest)
    return dest


def extract_pairs(zip_path: str, register_tickers: set[str]) -> pd.DataFrame:
    """(cusip, ticker, settle_date) pairs for register tickers in one file."""
    with zipfile.ZipFile(zip_path) as archive:
        members = [n for n in archive.namelist() if not n.endswith("/")]
        texts = [n for n in members if n.lower().endswith(".txt")]
        if len(texts) == 1:
            member = texts[0]
        elif len(members) == 1:
            member = members[0]        # some SEC zips ship without .txt ext
        else:
            raise BridgeError(f"{zip_path}: cannot pick data member from {members}")
        with archive.open(member) as handle:
            frame = pd.read_csv(
                io.TextIOWrapper(handle, encoding="utf-8", errors="replace"),
                sep="|", dtype=str, on_bad_lines="skip",
            )
    frame.columns = [c.strip().upper() for c in frame.columns]
    required = {"SETTLEMENT DATE", "CUSIP", "SYMBOL"}
    if not required.issubset(frame.columns):
        raise BridgeError(f"{zip_path}: missing columns {required - set(frame.columns)}")
    frame = frame.dropna(subset=["CUSIP", "SYMBOL"])
    frame["ticker_form"] = (frame["SYMBOL"].str.strip().str.upper()
                            .str.replace("-", ".", regex=False))
    keep = frame[frame["ticker_form"].isin(register_tickers)]
    out = pd.DataFrame({
        "cusip": keep["CUSIP"].str.strip().str.upper(),
        "ticker": keep["ticker_form"],
        "settle_date": pd.to_datetime(keep["SETTLEMENT DATE"],
                                      format="%Y%m%d", errors="coerce"),
    }).dropna(subset=["settle_date"])
    return out.drop_duplicates(["cusip", "ticker", "settle_date"])


def build_bridge(pair_frames: list[pd.DataFrame]) -> pd.DataFrame:
    pairs = pd.concat(pair_frames, ignore_index=True)
    if pairs.empty:
        raise BridgeError("no CUSIP/ticker pairs extracted")
    bridge = (pairs.groupby(["cusip", "ticker"])
              .agg(first_seen=("settle_date", "min"),
                   last_seen=("settle_date", "max"),
                   observations=("settle_date", "nunique"))
              .reset_index())
    # A CUSIP observed with two tickers in OVERLAPPING windows is ambiguous.
    overlaps = []
    for cusip, group in bridge.groupby("cusip"):
        if len(group) > 1:
            g = group.sort_values("first_seen")
            for i in range(1, len(g)):
                if g.iloc[i]["first_seen"] <= g.iloc[i - 1]["last_seen"]:
                    overlaps.append(cusip)
                    break
    bridge["ambiguous_overlap"] = bridge["cusip"].isin(set(overlaps))
    return bridge.sort_values(["cusip", "first_seen"]).reset_index(drop=True)


def lookup(bridge: pd.DataFrame, cusip: str, on_date: pd.Timestamp,
           slack_days: int = 45) -> str | None:
    """Ticker for a CUSIP at a date; range extended by slack (half-month
    files only capture dates with fails). Ambiguous matches raise."""
    rows = bridge[bridge["cusip"] == str(cusip).strip().upper()]
    slack = pd.Timedelta(days=slack_days)
    hits = rows[(rows["first_seen"] - slack <= on_date)
                & (on_date <= rows["last_seen"] + slack)]
    if len(hits) > 1:
        raise BridgeError(f"CUSIP {cusip} ambiguous at {on_date.date()}: "
                          f"{sorted(hits['ticker'])}")
    if hits.empty:
        return None
    return hits.iloc[0]["ticker"]


def main() -> None:
    cfg = load_config()
    ext = cfg.get("external", {}) or {}
    start_year = int(ext.get("ftd_start_year", 2012))
    candidates = load_candidates(abspath(cfg["data"]["candidates_file"]))
    register = set(candidates.loc[candidates["status"] != "benchmark", "ticker"]
                   .str.upper())

    raw_dir = abspath(RAW_DIR)
    frames, fetched, missing, failed = [], 0, 0, []
    for name in halfmonth_names(start_year, datetime.now(timezone.utc)):
        path = download_halfmonth(name, raw_dir)
        if path is None:
            missing += 1
            continue
        try:
            frames.append(extract_pairs(path, register))
            fetched += 1
        except BridgeError as exc:
            # One bad half-month leaves a small dated gap (covered by the
            # lookup slack); record it, never die 300 files in.
            failed.append({"file": name, "error": str(exc)[:300]})
            print(f"SKIP {name}: {exc}")
        if fetched % 24 == 0:
            print(f"{fetched} half-months ingested...")
            time.sleep(0.5)

    bridge = build_bridge(frames)
    out = abspath(BRIDGE_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    try:
        bridge.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    write_manifest("cusip_bridge", outputs=[BRIDGE_PATH],
                   extra={"halfmonths_ingested": fetched,
                          "halfmonths_missing": missing,
                          "halfmonths_failed": failed})
    ambiguous = int(bridge.loc[bridge["ambiguous_overlap"], "cusip"].nunique())
    print(f"\nBridge: {bridge['cusip'].nunique()} CUSIPs, "
          f"{bridge['ticker'].nunique()} tickers, "
          f"{ambiguous} ambiguous-overlap CUSIPs (must be resolved before "
          f"Stage 2 if they touch register issuers)")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
