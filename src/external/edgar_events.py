"""F3 ingestion spine: exact, signed SEC filing events (FEATURES.md S6.3).

Sources (all free, verified conventions):
  - data.sec.gov submissions API: per-CIK JSON listing every filing with form
    type, EXACT acceptanceDateTime, accession, and -- for 8-Ks -- the item
    numbers. Older filings arrive in paginated sibling files.
  - Ticker -> CIK bridge derived from our own Form 4 spine (issuer_cik is
    carried on every event), so delisted register names keep their CIKs.

Frozen event set (S6.3; features/scaling locked at Stage 2):
  - item_402   : 8-K Item 4.02 (non-reliance on prior financials)
  - item_distress: 8-K Items 2.04 / 2.05 / 2.06 / 3.01 (acceleration,
    exit costs, impairments, listing deficiency)
  - nt_filing  : NT 10-K or NT 10-Q accepted
  - sc13d      : initial Schedule 13D about the issuer (13D/A excluded);
    fetched from the issuer's EDGAR filing feed (subject-side), filing-date
    clocked (acceptance datetime unavailable there; date + 1 session is the
    same conservative convention).
Each accession/item combination is one event; amendment forms 8-K/A are
counted like 8-K (the item disclosure is the event; dedup by accession).

Run from project root:  python -m src.external.edgar_events
Output: data/external/filing_events.parquet, provenance + manifest.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from xml.etree import ElementTree

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_config
from src.utils.manifest import write_manifest

USER_AGENT = "stock_ranker research fahmed71@gatech.edu"
FORM4_EVENTS = os.path.join("data", "external", "form4_events.parquet")
EVENTS_PATH = os.path.join("data", "external", "filing_events.parquet")

ITEM_402 = {"4.02"}
ITEM_DISTRESS = {"2.04", "2.05", "2.06", "3.01"}
NT_FORMS = {"NT 10-K", "NT 10-Q"}
ATOM_NS = "{http://www.w3.org/2005/Atom}"


class EventsError(ValueError):
    """Raised when filing events cannot be ingested safely."""


def _get(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def cik_bridge_from_form4(
    form4_events: pd.DataFrame,
    min_events: int = 3,
    min_share: float = 0.05,
    absolute_events: int = 50,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """ticker -> surviving CIK list from our own verified Form 4 events.

    Multiple CIKs per ticker are REAL: corporate reorganizations create
    successor entities (AVGO, CB, BG, ...), and the issuer-symbol field is
    filer-typed so unrelated issuers occasionally claim a symbol. Frozen
    evidence rule: a (ticker, CIK) pair survives with >= ``min_events``
    events AND >= ``min_share`` of the ticker's events, OR with
    >= ``absolute_events`` events regardless of share (a predecessor CIK
    whose share is diluted by hyperactive filers under the successor is
    still overwhelming evidence -- e.g. TPL's pre-2021 trust CIK, 515
    events at 4.5% share because Horizon Kinetics files near-daily under
    the successor). Every ticker keeps at least its single
    highest-evidence CIK. Discards are returned for the audit trail,
    never silently dropped. Filings from multiple surviving CIKs are
    unioned downstream and deduplicated by accession."""
    rows = form4_events[["ticker", "issuer_cik"]].dropna().copy()
    rows["cik"] = (rows["issuer_cik"].astype(str).str.strip()
                   .str.lstrip("0").str.zfill(10))
    counts = (rows.groupby(["ticker", "cik"]).size()
              .rename("events").reset_index())
    counts["share"] = counts["events"] / counts.groupby("ticker")["events"].transform("sum")

    bridge: dict[str, list[str]] = {}
    discard_rows = []
    for ticker, group in counts.groupby("ticker"):
        group = group.sort_values("events", ascending=False)
        keep = group[((group["events"] >= min_events)
                      & (group["share"] >= min_share))
                     | (group["events"] >= absolute_events)]
        if keep.empty:
            keep = group.head(1)          # always keep the best-evidenced CIK
        bridge[ticker] = keep["cik"].tolist()
        for record in group[~group["cik"].isin(set(keep["cik"]))].itertuples():
            discard_rows.append({"ticker": ticker, "cik": record.cik,
                                 "events": record.events,
                                 "share": round(record.share, 4)})
    discards = pd.DataFrame(discard_rows,
                            columns=["ticker", "cik", "events", "share"])
    return bridge, discards


def parse_submissions_json(payload: dict) -> pd.DataFrame:
    """Flatten one submissions JSON block (recent or paginated) to rows."""
    recent = payload.get("filings", {}).get("recent", payload)
    columns = ["accessionNumber", "form", "acceptanceDateTime", "items",
               "filingDate"]
    data = {c: recent.get(c, []) for c in columns}
    n = len(data["accessionNumber"])
    if any(len(v) not in (0, n) for v in data.values()):
        raise EventsError("submissions JSON arrays are misaligned")
    for c in columns:
        if not data[c]:
            data[c] = [None] * n
    return pd.DataFrame(data)


def events_from_filings(filings: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Frozen event rows from one issuer's filing list."""
    rows = []
    for record in filings.itertuples(index=False):
        form = (record.form or "").strip().upper()
        accepted = record.acceptanceDateTime or record.filingDate
        if accepted is None:
            raise EventsError(f"{ticker}: filing without any timestamp")
        if form in ("8-K", "8-K/A"):
            items = {i.strip() for i in (record.items or "").split(",")
                     if i.strip()}
            if items & ITEM_402:
                rows.append((ticker, "item_402", accepted,
                             record.accessionNumber))
            hit = sorted(items & ITEM_DISTRESS)
            for item in hit:
                rows.append((ticker, f"distress_{item}", accepted,
                             record.accessionNumber))
        elif form in NT_FORMS:
            rows.append((ticker, "nt_filing", accepted,
                         record.accessionNumber))
    out = pd.DataFrame(rows, columns=["ticker", "event", "accepted",
                                      "accession"])
    if not out.empty:
        out["accepted"] = pd.to_datetime(out["accepted"], errors="raise",
                                         utc=True).dt.tz_localize(None)
        out = out.drop_duplicates(["ticker", "event", "accession"])
    return out


def fetch_issuer_events(cik: str, ticker: str) -> pd.DataFrame:
    """All frozen filer-side events for one issuer, incl. paginated history."""
    payload = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik}.json"))
    frames = [events_from_filings(parse_submissions_json(payload), ticker)]
    for extra in payload.get("filings", {}).get("files", []):
        older = json.loads(_get(
            f"https://data.sec.gov/submissions/{extra['name']}"))
        frames.append(events_from_filings(parse_submissions_json(older), ticker))
        time.sleep(0.12)
    return pd.concat(frames, ignore_index=True)


def parse_13d_atom(xml_bytes: bytes, ticker: str) -> pd.DataFrame:
    """Initial SC 13D entries from an issuer's EDGAR atom feed."""
    root = ElementTree.fromstring(xml_bytes)
    rows = []
    for entry in root.iter(f"{ATOM_NS}entry"):
        category = entry.find(f"{ATOM_NS}category")
        form = (category.get("term", "") if category is not None else "").strip().upper()
        if form != "SC 13D":               # excludes SC 13D/A
            continue
        updated = entry.findtext(f"{ATOM_NS}updated") or ""
        accession = ""
        entry_id = entry.findtext(f"{ATOM_NS}id") or ""
        if "accession-number=" in entry_id:
            accession = entry_id.split("accession-number=")[-1]
        rows.append((ticker, "sc13d", updated[:10], accession))
    out = pd.DataFrame(rows, columns=["ticker", "event", "accepted", "accession"])
    if not out.empty:
        out["accepted"] = pd.to_datetime(out["accepted"], errors="raise")
        out = out.drop_duplicates(["ticker", "event", "accession"])
    return out


def fetch_issuer_13d(cik: str, ticker: str) -> pd.DataFrame:
    frames, start = [], 0
    while True:
        url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
               f"&CIK={cik}&type=SC+13D&dateb=&owner=include&count=100"
               f"&start={start}&output=atom")
        frame = parse_13d_atom(_get(url), ticker)
        frames.append(frame)
        if len(frame) < 100:
            break
        start += 100
        time.sleep(0.12)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    cfg = load_config()
    form4 = pd.read_parquet(abspath(FORM4_EVENTS))
    bridge, discards = cik_bridge_from_form4(form4)
    multi = sum(1 for v in bridge.values() if len(v) > 1)
    print(f"CIK bridge: {len(bridge)} tickers ({multi} with successor CIKs, "
          f"{len(discards)} low-evidence pairs discarded)")
    discards.to_csv(abspath(os.path.join("data", "external",
                                          "cik_bridge_discards.csv")),
                    index=False)

    frames, failures = [], []
    for i, (ticker, ciks) in enumerate(sorted(bridge.items()), 1):
        for cik in ciks:
            try:
                frames.append(fetch_issuer_events(cik, ticker))
                frames.append(fetch_issuer_13d(cik, ticker))
            except Exception as exc:  # noqa: BLE001
                failures.append({"ticker": ticker, "cik": cik,
                                 "error": str(exc)[:300]})
            time.sleep(0.12)               # SEC fair-access
        if i % 25 == 0:
            done = sum(len(f) for f in frames)
            print(f"[{i}/{len(bridge)}] {done:,} events, "
                  f"{len(failures)} failures")
    events = pd.concat(frames, ignore_index=True)
    events = (events.drop_duplicates(["ticker", "event", "accession"])
              .sort_values(["ticker", "accepted"], kind="mergesort")
              .reset_index(drop=True))

    out = abspath(EVENTS_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    try:
        events.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    fail_path = abspath(os.path.join("data", "external",
                                     "filing_events_failures.csv"))
    pd.DataFrame(failures).to_csv(fail_path, index=False)
    write_manifest("filing_events", inputs=[FORM4_EVENTS],
                   outputs=[EVENTS_PATH], extra={"failures": len(failures)})
    print(f"\n{len(events):,} events, {events['ticker'].nunique()} tickers; "
          f"{len(failures)} issuer failures (see filing_events_failures.csv)")
    print(events["event"].value_counts().to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
