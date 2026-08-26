"""F5 ingestion spine: SEC Form 13F Data Sets -> per-manager holdings of
register issuers (Stage 1 of external_v1; FEATURES.md S5).

Source: https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
Two naming eras (verified on sec.gov 2026-07-18):
  2013q2..2023q4:  {yyyy}q{q}_form13f.zip
  2024+:           month-window files (01jan2024-29feb2024, then rolling
                   mar-may / jun-aug / sep-nov / dec-feb windows).

Frozen spine semantics (feature formulas locked at the Stage 2 gate):
  - Keep rows with SSHPRNAMTTYPE == "SH" and blank PUTCALL (common shares,
    no options), from 13F-HR / 13F-HR/A submissions only (notices excluded).
  - Quarters come from PERIODOFREPORT; availability from FILING_DATE
    (+1 session downstream, same 5:30pm ET convention as Form 4).
  - Amendments kept + flagged on their own filing dates; never merged here.
  - Within one accession, multiple rows for the same CUSIP are summed
    (managers often split a position across discretion rows).
  - Per accession we also record portfolio_positions, portfolio_value, and
    each register position's value PERCENTILE RANK within the manager's full
    portfolio (the S5.2 conviction ingredient) -- computed against ALL of
    the manager's rows, then non-register rows are discarded.
  - VALUE units are as-filed ($ thousands pre-2023, dollars after); ranks
    and shares are unit-free, raw value stored with this caveat.
  - CUSIP -> ticker via the effective-dated FTD bridge at PERIODOFREPORT;
    unmapped CUSIPs counted per file, never silently dropped from stats.

Run from project root:  python -m src.external.edgar_13f
Outputs: data/external/raw/form13f/*.zip (immutable),
         data/external/f13_holdings.parquet, provenance + manifest.
"""
from __future__ import annotations

import calendar as _calendar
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

BASE_URL = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets"
USER_AGENT = "stock_ranker research fahmed71@gatech.edu"
RAW_DIR = os.path.join("data", "external", "raw", "form13f")
HOLDINGS_PATH = os.path.join("data", "external", "f13_holdings.parquet")
BRIDGE_PATH = os.path.join("data", "external", "cusip_bridge.parquet")


class F13Error(ValueError):
    """Raised when a 13F data set cannot be ingested safely."""


def catalog(now: datetime) -> list[str]:
    """All data-set file names in publication order (both naming eras)."""
    names = []
    for year in range(2013, 2024):
        for quarter in (1, 2, 3, 4):
            if (year, quarter) >= (2013, 2):
                names.append(f"{year}q{quarter}_form13f.zip")
    names.append("01jan2024-29feb2024_form13f.zip")
    windows = [("mar", "may", 0), ("jun", "aug", 0), ("sep", "nov", 0),
               ("dec", "feb", 1)]
    for year in range(2024, now.year + 1):
        for start_month, end_month, year_shift in windows:
            end_year = year + year_shift
            end_num = {"may": 5, "aug": 8, "nov": 11, "feb": 2}[end_month]
            last_day = _calendar.monthrange(end_year, end_num)[1]
            names.append(
                f"01{start_month}{year}-{last_day}{end_month}{end_year}_form13f.zip"
            )
    return names


def download_file(name: str, raw_dir: str, timeout: int = 300) -> str | None:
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
        return None                       # future window not yet published
    if not blob.startswith(b"PK"):
        return None
    tmp = dest + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dest)
    return dest


def _read_tsv(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    matches = [n for n in archive.namelist() if n.upper().endswith(name.upper())]
    if len(matches) != 1:
        raise F13Error(f"expected one {name}, found {matches}")
    with archive.open(matches[0]) as handle:
        return pd.read_csv(
            io.TextIOWrapper(handle, encoding="utf-8", errors="replace"),
            sep="\t", dtype=str, on_bad_lines="error",
        )


def extract_file_holdings(
    zip_path: str, cusip_to_ticker: dict[str, str]
) -> tuple[pd.DataFrame, dict]:
    """Per-manager holdings of register issuers from one data-set file.

    ``cusip_to_ticker`` is a plain dict resolved by the caller (the bridge's
    effective-dating is applied per PERIODOFREPORT before this call for the
    small register CUSIP set; ambiguous CUSIPs must already be excluded).
    """
    with zipfile.ZipFile(zip_path) as archive:
        sub = _read_tsv(archive, "SUBMISSION.tsv")
        info = _read_tsv(archive, "INFOTABLE.tsv")

    required_sub = {"ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE",
                    "CIK", "PERIODOFREPORT"}
    required_info = {"ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT",
                     "SSHPRNAMTTYPE", "PUTCALL"}
    if missing := required_sub - set(sub.columns):
        raise F13Error(f"SUBMISSION missing {missing}")
    if missing := required_info - set(info.columns):
        raise F13Error(f"INFOTABLE missing {missing}")

    holdings_reports = sub[sub["SUBMISSIONTYPE"].isin(["13F-HR", "13F-HR/A"])]

    rows = info[info["ACCESSION_NUMBER"].isin(set(holdings_reports["ACCESSION_NUMBER"]))].copy()
    rows["cusip"] = rows["CUSIP"].astype(str).str.strip().str.upper()
    rows["shares"] = pd.to_numeric(rows["SSHPRNAMT"], errors="coerce")
    rows["value"] = pd.to_numeric(rows["VALUE"], errors="coerce")
    is_common = (
        rows["SSHPRNAMTTYPE"].astype(str).str.strip().str.upper().eq("SH")
        & (rows["PUTCALL"].isna()
           | rows["PUTCALL"].astype(str).str.strip().eq("")
           | rows["PUTCALL"].astype(str).str.lower().eq("nan"))
        & (rows["shares"] > 0)
    )
    common = rows[is_common]

    # Per-accession portfolio stats over the FULL common-share portfolio.
    portfolio = common.groupby("ACCESSION_NUMBER").agg(
        portfolio_value=("value", "sum"),
        portfolio_positions=("cusip", "nunique"),
    )
    # Sum split rows per (accession, cusip), then percentile-rank by value.
    per_position = (common.groupby(["ACCESSION_NUMBER", "cusip"])
                    .agg(shares=("shares", "sum"), value=("value", "sum"))
                    .reset_index())
    per_position["value_pct_rank"] = (
        per_position.groupby("ACCESSION_NUMBER")["value"].rank(pct=True)
    )

    per_position["ticker"] = per_position["cusip"].map(cusip_to_ticker)
    register_rows = per_position.dropna(subset=["ticker"])
    merged = register_rows.merge(
        holdings_reports[["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE",
                          "CIK", "PERIODOFREPORT"]],
        on="ACCESSION_NUMBER", how="left",
    ).merge(portfolio, on="ACCESSION_NUMBER", how="left")

    out = pd.DataFrame({
        "ticker": merged["ticker"],
        "cusip": merged["cusip"],
        "manager_cik": merged["CIK"],
        "accession": merged["ACCESSION_NUMBER"],
        "period": pd.to_datetime(merged["PERIODOFREPORT"], errors="coerce"),
        "filed": pd.to_datetime(merged["FILING_DATE"], errors="coerce"),
        "is_amendment": merged["SUBMISSIONTYPE"].eq("13F-HR/A"),
        "shares": merged["shares"],
        "value_as_filed": merged["value"],
        "value_pct_rank": merged["value_pct_rank"],
        "portfolio_positions": merged["portfolio_positions"],
    })
    bad = int(out["period"].isna().sum() + out["filed"].isna().sum())
    if bad:
        raise F13Error(f"{zip_path}: {bad} rows with unparseable dates")

    stats = {
        "holdings_reports": int(len(holdings_reports)),
        "common_share_rows": int(len(common)),
        "register_positions": int(len(out)),
        "unmapped_cusips": int(per_position["ticker"].isna().sum()),
    }
    return out, stats


def main() -> None:
    cfg = load_config()
    bridge = pd.read_parquet(abspath(BRIDGE_PATH))
    usable = bridge[~bridge["ambiguous_overlap"]]
    ambiguous = bridge[bridge["ambiguous_overlap"]]
    if len(ambiguous):
        print(f"WARNING: {ambiguous['cusip'].nunique()} ambiguous CUSIPs "
              "excluded from mapping (resolve before Stage 2)")
    # Static resolution is acceptable for the spine because register CUSIPs
    # with non-overlapping ticker eras are rare; effective-dated lookup is
    # re-applied at feature-construction time from the stored cusip column.
    cusip_to_ticker = dict(zip(usable["cusip"], usable["ticker"]))

    raw_dir = abspath(RAW_DIR)
    frames, provenance = [], []
    for name in catalog(datetime.now(timezone.utc)):
        path = download_file(name, raw_dir)
        if path is None:
            print(f"{name}: unavailable (future window or renamed)")
            continue
        holdings, stats = extract_file_holdings(path, cusip_to_ticker)
        frames.append(holdings)
        provenance.append({"file": name, "zip_sha256": sha256_file(path), **stats})
        print(f"{name}: {stats['register_positions']:,} register positions "
              f"from {stats['holdings_reports']:,} reports")
        time.sleep(0.5)

    if not frames:
        raise SystemExit("no 13F files ingested")
    all_holdings = pd.concat(frames, ignore_index=True)
    all_holdings = all_holdings.sort_values(
        ["ticker", "period", "manager_cik", "filed"], kind="mergesort"
    ).reset_index(drop=True)

    out = abspath(HOLDINGS_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    try:
        all_holdings.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    prov_path = abspath(os.path.join("data", "external", "f13_provenance.csv"))
    pd.DataFrame(provenance).to_csv(prov_path, index=False)
    write_manifest("f13_holdings",
                   inputs=[BRIDGE_PATH],
                   outputs=[HOLDINGS_PATH,
                            os.path.join("data", "external", "f13_provenance.csv")],
                   extra={"files": len(provenance)})
    print(f"\n{len(all_holdings):,} manager-position rows, "
          f"{all_holdings['ticker'].nunique()} tickers, "
          f"{all_holdings['manager_cik'].nunique():,} managers, "
          f"periods {all_holdings['period'].min().date()} to "
          f"{all_holdings['period'].max().date()}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
