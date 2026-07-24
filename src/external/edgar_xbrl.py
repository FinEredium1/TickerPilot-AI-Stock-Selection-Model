"""F1 ingestion spine: SEC Financial Statement Data Sets -> point-in-time
accession-keyed XBRL facts (Stage 1 of external_v1; FEATURES.md S6.1).

Source: quarterly ZIPs (2009Q2+) of as-filed XBRL financial data:
https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
Each ZIP contains sub.txt (one row per submission, with the EXACT EDGAR
acceptance datetime) and num.txt (one row per consolidated numeric fact,
keyed by accession/tag/ddate/qtrs). num.txt DOES include dimensional
facts (a ``segments`` column, e.g. "BusinessSegments=EuropeSegment;");
only rows with blank segments are consolidated whole-entity facts.

Frozen spine semantics (feature formulas come later, at the Stage 2 gate):
  - Forms 10-K / 10-Q and their /A amendments only. Amendments are kept
    and flagged (``is_amendment``, plus sub.txt's ``prevrpt`` marker on the
    superseded original); nothing is merged or rewritten -- point-in-time
    reconstruction happens downstream from acceptance timestamps.
  - Only the frozen tag groups below are extracted (S6.1 formulas). The
    fallback ORDER within each group is part of the Stage 2 spec; the spine
    stores every matching tag so the preference is applied later, auditable.
  - coreg must be blank (consolidated entity only, no co-registrants)
    and segments must be blank (whole-entity facts only, no dimensional
    members -- verified against Apple FY2023, where the geographic member
    "OtherCountries" would otherwise shadow consolidated revenue). Files
    predating the segments column are treated as consolidated-only.
  - qtrs kept: 0 (instant), 1..4 (durations). CFO/NI often exist only as
    YTD (qtrs 2/3); ``standalone_from_ytd`` derives standalone quarters and
    is unit-tested here, but is APPLIED at Stage 2, not in this output.
  - Conflicting duplicate facts for one (accession, tag, ddate, qtrs, uom)
    key across taxonomy versions resolve to the newest version row.
  - CIK -> ticker mapping reuses the evidence-weighted Form 4 bridge
    (``cik_bridge_from_form4`` -- single source of truth, do not fork).

Run from project root:  python -m src.external.edgar_xbrl
Outputs: data/external/raw/xbrl/<yyyy>q<q>.zip (immutable, ~40-90MB each),
         data/external/xbrl_facts.parquet, provenance + manifest.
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
from src.utils.common import abspath, load_config
from src.utils.manifest import sha256_file, write_manifest
from src.external.edgar_events import cik_bridge_from_form4

URL_PREFIXES = (
    "https://www.sec.gov/files/dera/data/financial-statement-data-sets",
    "https://www.sec.gov/files/structureddata/data/financial-statement-data-sets",
    "https://www.sec.gov/files/datastandardsinnovation/data/financial-statement-data-sets",
)
USER_AGENT = "stock_ranker research fahmed71@gatech.edu"
RAW_DIR = os.path.join("data", "external", "raw", "xbrl")
FACTS_PATH = os.path.join("data", "external", "xbrl_facts.parquet")
FORM4_EVENTS = os.path.join("data", "external", "form4_events.parquet")

KEEP_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

# FROZEN tag groups for the six S6.1 features. Order within each list is the
# Stage 2 fallback preference (first available wins, per accession). Changing
# these lists after the Stage 2 git tag is a protocol violation.
FROZEN_TAG_GROUPS: dict[str, list[str]] = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
    ],
    "operating_income": ["OperatingIncomeLoss"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "assets": ["Assets"],
    "gross_profit": ["GrossProfit"],
    "shares_outstanding": [
        "EntityCommonStockSharesOutstanding",   # dei cover-page count
        "CommonStockSharesOutstanding",
        "CommonStockSharesIssued",
    ],
}
TAG_TO_CONCEPT = {t: c for c, tags in FROZEN_TAG_GROUPS.items() for t in tags}
KEEP_UOMS = {"USD", "shares"}

SUB_COLS = ["adsh", "cik", "form", "period", "fy", "fp", "filed",
            "accepted", "prevrpt"]
NUM_COLS = ["adsh", "tag", "version", "coreg", "ddate", "qtrs", "uom", "value"]
NUM_OPTIONAL_COLS = ["segments"]


class XbrlError(ValueError):
    """Raised when a data set cannot be ingested safely."""


def quarter_name(year: int, quarter: int) -> str:
    return f"{year}q{quarter}.zip"


def download_quarter(year: int, quarter: int, raw_dir: str, timeout: int = 120) -> str:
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
                raise XbrlError(f"{name}: response is not a ZIP archive")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(blob)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - vendor errors vary
            last_error = exc
    raise XbrlError(f"could not download {name}: {last_error}")


def _read_table(archive: zipfile.ZipFile, name: str, usecols: list[str]) -> pd.DataFrame:
    matches = [n for n in archive.namelist() if n.lower().endswith(name.lower())]
    if len(matches) != 1:
        raise XbrlError(f"expected exactly one {name} in archive, found {matches}")
    with archive.open(matches[0]) as handle:
        frame = pd.read_csv(
            io.TextIOWrapper(handle, encoding="utf-8", errors="replace"),
            sep="\t", dtype=str, usecols=lambda c: c in set(usecols),
            on_bad_lines="error",
        )
    hard_missing = [c for c in usecols if c not in frame.columns
                    and c not in NUM_OPTIONAL_COLS]
    if hard_missing:
        raise XbrlError(f"{name} missing columns: {hard_missing}")
    for col in usecols:
        if col not in frame.columns:
            frame[col] = pd.NA
    return frame


def extract_quarter_facts(
    zip_path: str, cik_to_tickers: dict[str, list[str]]
) -> tuple[pd.DataFrame, dict]:
    """Extract frozen-tag facts for registered issuers from one quarterly ZIP.

    ``cik_to_tickers`` maps zero-padded 10-digit CIK strings to register
    tickers (a CIK serving several register tickers emits one row each --
    counted in stats, never silent).
    """
    with zipfile.ZipFile(zip_path) as archive:
        sub = _read_table(archive, "sub.txt", SUB_COLS)
        num = _read_table(archive, "num.txt", NUM_COLS + NUM_OPTIONAL_COLS)

    sub = sub[sub["form"].astype(str).str.strip().str.upper().isin(KEEP_FORMS)].copy()
    sub["cik10"] = sub["cik"].astype(str).str.strip().str.zfill(10)
    sub = sub[sub["cik10"].isin(cik_to_tickers)]
    # Acceptance formats vary by vintage: early files carry a fractional
    # second ("2009-04-15 16:44:00.0"), later files none, rare rows
    # date-only. Exactly these three explicit formats -- nothing inferred.
    sub["accepted_ts"] = pd.NaT
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        missing = sub["accepted_ts"].isna()
        if not missing.any():
            break
        sub.loc[missing, "accepted_ts"] = pd.to_datetime(
            sub.loc[missing, "accepted"], format=fmt, errors="coerce"
        )
    if sub["accepted_ts"].isna().any():
        bad = sub.loc[sub["accepted_ts"].isna(), "adsh"].head(5).tolist()
        raise XbrlError(f"{zip_path}: unparseable acceptance datetimes, e.g. {bad}")

    keep_adsh = set(sub["adsh"])
    n = num[num["adsh"].isin(keep_adsh)].copy()
    n = n[n["tag"].isin(TAG_TO_CONCEPT)]
    coreg_blank = n["coreg"].isna() | (n["coreg"].astype(str).str.strip() == "")
    segments_blank = (n["segments"].isna()
                      | (n["segments"].astype(str).str.strip() == ""))
    n = n[coreg_blank & segments_blank]
    n["qtrs_i"] = pd.to_numeric(n["qtrs"], errors="coerce")
    n["value_f"] = pd.to_numeric(n["value"], errors="coerce")
    n = n[
        n["uom"].isin(KEEP_UOMS)
        & n["qtrs_i"].between(0, 4)
        & n["value_f"].notna()
    ]
    # Cross-taxonomy duplicate keys resolve to the newest version, deterministically.
    n = (n.sort_values(["adsh", "tag", "ddate", "qtrs_i", "uom", "version"],
                       kind="mergesort")
         .drop_duplicates(["adsh", "tag", "ddate", "qtrs_i", "uom"], keep="last"))

    merged = n.merge(
        sub[["adsh", "cik10", "form", "period", "fy", "fp", "filed",
             "accepted_ts", "prevrpt"]],
        on="adsh", how="inner",
    )
    merged["ddate_ts"] = pd.to_datetime(merged["ddate"], format="%Y%m%d",
                                        errors="coerce")
    if merged["ddate_ts"].isna().any():
        raise XbrlError(f"{zip_path}: unparseable ddate values")

    rows = []
    multi_ticker_ciks = 0
    for cik10, group in merged.groupby("cik10", sort=False):
        tickers = cik_to_tickers[cik10]
        if len(tickers) > 1:
            multi_ticker_ciks += 1
        for ticker in tickers:
            g = group.copy()
            g["ticker"] = ticker
            rows.append(g)
    if rows:
        merged = pd.concat(rows, ignore_index=True)
    else:
        merged = merged.iloc[0:0].assign(ticker=pd.Series(dtype=str))

    facts = pd.DataFrame({
        "ticker": merged["ticker"],
        "cik": merged["cik10"],
        "accession": merged["adsh"],
        "form": merged["form"],
        "fiscal_year": merged["fy"],
        "fiscal_period": merged["fp"],
        "period_end": merged["ddate_ts"],
        "accepted": merged["accepted_ts"],
        "is_amendment": merged["form"].astype(str).str.endswith("/A"),
        "prevrpt": merged["prevrpt"].astype(str).str.strip().eq("1"),
        "concept": merged["tag"].map(TAG_TO_CONCEPT),
        "tag": merged["tag"],
        "qtrs": merged["qtrs_i"].astype(int),
        "uom": merged["uom"],
        "value": merged["value_f"],
    })
    stats = {
        "submissions_matched": int(sub["adsh"].nunique()),
        "fact_rows_kept": int(len(facts)),
        "tickers": int(facts["ticker"].nunique()) if len(facts) else 0,
        "multi_ticker_ciks": int(multi_ticker_ciks),
    }
    return facts, stats


def standalone_from_ytd(records: pd.DataFrame) -> pd.DataFrame:
    """Derive standalone quarterly values from mixed direct/YTD duration facts.

    Input: one concept for one issuer from ONE point-in-time vintage --
    columns ``ddate`` (fiscal quarter end, Timestamp), ``qtrs`` (1..4),
    ``value``; at most one value per (ddate, qtrs). Output: one row per
    derivable quarter end with ``value`` and ``method``:
      direct       qtrs==1 reported as-is
      ytd_diff     YTD(k) at d minus YTD(k-1) at the previous quarter end
                   (includes Q4 = annual(4) minus 9-month YTD(3))
    A quarter with no direct value and no prior-YTD anchor 60-120 days back
    is NOT emitted -- unknown is unknown, never interpolated.

    Unit-tested here; APPLIED at Stage 2 behind the frozen spec, not in the
    spine output.
    """
    if records.empty:
        return pd.DataFrame(columns=["ddate", "value", "method"])
    dup = records.duplicated(["ddate", "qtrs"])
    if dup.any():
        raise XbrlError("standalone_from_ytd requires one value per (ddate, qtrs)")
    by_date: dict[pd.Timestamp, dict[int, float]] = {}
    for record in records.itertuples(index=False):
        by_date.setdefault(pd.Timestamp(record.ddate), {})[int(record.qtrs)] = float(
            record.value
        )
    out = []
    dates = sorted(by_date)
    for d in dates:
        durs = by_date[d]
        if 1 in durs:
            out.append({"ddate": d, "value": durs[1], "method": "direct"})
            continue
        derived = None
        for k in (2, 3, 4):
            if k not in durs:
                continue
            anchors = [p for p in dates
                       if 60 <= (d - p).days <= 120 and (k - 1) in by_date[p]]
            if anchors:
                prior = max(anchors)
                derived = {"ddate": d, "value": durs[k] - by_date[prior][k - 1],
                           "method": "ytd_diff"}
                break
        if derived is not None:
            out.append(derived)
    return pd.DataFrame(out, columns=["ddate", "value", "method"])


def build_cik_map() -> dict[str, list[str]]:
    """Zero-padded CIK -> register tickers, from the shared Form 4 bridge."""
    form4 = pd.read_parquet(abspath(FORM4_EVENTS))
    bridge, discards = cik_bridge_from_form4(form4)
    cik_to_tickers: dict[str, list[str]] = {}
    for ticker, ciks in bridge.items():
        for cik in ciks:
            cik_to_tickers.setdefault(cik, []).append(ticker)
    print(f"CIK map: {len(cik_to_tickers)} CIKs covering "
          f"{len(bridge)} tickers ({len(discards)} bridge discards)")
    return cik_to_tickers


def main() -> None:
    cfg = load_config()
    ext = cfg.get("external", {}) or {}
    start_year = int(ext.get("xbrl_start_year", 2009))
    now = datetime.now(timezone.utc)
    quarters = [(y, q) for y in range(start_year, now.year + 1)
                for q in (1, 2, 3, 4)
                if (y, q) <= (now.year, (now.month - 1) // 3 + 1)]

    cik_to_tickers = build_cik_map()
    raw_dir = abspath(RAW_DIR)
    frames, provenance = [], []
    for year, quarter in quarters:
        try:
            path = download_quarter(year, quarter, raw_dir)
        except XbrlError as exc:
            # Pre-2009Q2 and the current quarter may simply not be published.
            print(f"{year}Q{quarter}: unavailable ({exc})")
            continue
        facts, stats = extract_quarter_facts(path, cik_to_tickers)
        frames.append(facts)
        provenance.append({"quarter": f"{year}Q{quarter}",
                           "zip_sha256": sha256_file(path), **stats})
        print(f"{year}Q{quarter}: {stats['fact_rows_kept']:,} fact rows from "
              f"{stats['submissions_matched']:,} submissions")
        time.sleep(0.5)

    if not frames:
        raise SystemExit("no quarters ingested")
    all_facts = pd.concat(frames, ignore_index=True)
    all_facts = all_facts.sort_values(
        ["ticker", "accepted", "accession", "concept", "qtrs", "period_end"],
        kind="mergesort",
    ).reset_index(drop=True)

    out = abspath(FACTS_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    try:
        all_facts.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    prov_path = abspath(os.path.join("data", "external", "xbrl_provenance.csv"))
    pd.DataFrame(provenance).to_csv(prov_path, index=False)
    write_manifest("xbrl_facts",
                   inputs=[FORM4_EVENTS],
                   outputs=[FACTS_PATH,
                            os.path.join("data", "external", "xbrl_provenance.csv")],
                   extra={"quarters": len(provenance),
                          "frozen_tag_groups": {k: v for k, v in
                                                FROZEN_TAG_GROUPS.items()}})
    print(f"\n{len(all_facts):,} fact rows, {all_facts['ticker'].nunique()} tickers, "
          f"{all_facts['accession'].nunique():,} accessions, accepted "
          f"{all_facts['accepted'].min().date()} to {all_facts['accepted'].max().date()}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
